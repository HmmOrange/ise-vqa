"""resources.csv: CPU, RAM and GPU use and model cost over time while the adapter workers run.

One row per sample, written as it is taken, so the file can be followed during a run.
`pipeline_*` columns cover the worker processes and everything they start; `machine_*`
and `gpu<n>_*` columns cover everything on the machine, including other programs. Inside
a container, `machine_*` is the container's own use and limits, not the host's.
`model_*` columns are totals of the whole run so far, from the adapters' cost logs.
Tracking never fails a run: if it breaks, it logs a warning and stops.
"""

from __future__ import annotations

import csv
import json
import logging
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

log = logging.getLogger("ise_vqa")

DEFAULT_INTERVAL_S = 2.0
GIB = 1024**3
CGROUP = Path("/sys/fs/cgroup")  # cgroup v2; these files are missing outside containers
GPU_FIELDS = {  # nvidia-smi field -> column suffix
    "utilization.gpu": "util_pct",
    "memory.used": "vram_gib",
    "memory.total": "vram_total_gib",
    "power.draw": "power_w",
    "temperature.gpu": "temp_c",
}
BASE_COLUMNS = [
    "time",
    "repeat",
    "elapsed_s",
    "model_calls",
    "model_cost_usd",
    "pipeline_processes",
    "pipeline_cpu_cores",
    "pipeline_ram_gib",
    "machine_cpu_cores",
    "machine_cpu_limit",
    "machine_ram_gib",
    "machine_ram_limit_gib",
]


class ResourceTracker:
    """Samples resource use in a background thread between start() and stop()."""

    def __init__(self, run_dir: Path, repeat: int, interval_s: float = DEFAULT_INTERVAL_S):
        self.run_dir = run_dir
        self.repeat = repeat
        self.interval_s = interval_s  # 0 turns tracking off
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, pids: list[int]) -> None:
        if self.interval_s <= 0:
            return
        self._thread = threading.Thread(target=self._run, args=(pids,), name="resources", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)

    def _run(self, pids: list[int]) -> None:
        try:
            self._sample_until_stopped(pids)
        except Exception:
            log.warning("resource tracking stopped; the run goes on without it", exc_info=True)

    def _sample_until_stopped(self, pids: list[int]) -> None:
        pipeline, machine = PipelineUsage(pids), MachineUsage()
        gpus = query_gpus()
        columns = [*BASE_COLUMNS, *gpus]
        path = _csv_path(self.run_dir, columns)
        is_new = not path.exists()
        started = time.monotonic()
        # utf-8-sig so Excel detects the encoding.
        with path.open("a", encoding="utf-8-sig" if is_new else "utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
            if is_new:
                writer.writeheader()
            stopping = False
            while True:
                sample_start = time.monotonic()
                writer.writerow({
                    "time": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "repeat": self.repeat,
                    "elapsed_s": round(sample_start - started, 1),
                    **model_costs(self.run_dir),
                    **pipeline.sample(),
                    **machine.sample(),
                    **(query_gpus() if gpus else {}),
                })
                handle.flush()
                if stopping:
                    return
                # One more sample after the workers stop, so the last row has the final cost.
                stopping = self._stop.wait(max(0.0, self.interval_s - (time.monotonic() - sample_start)))


def model_costs(run_dir: Path) -> dict[str, Any]:
    """Calls and cost of the run so far, from what the adapters logged with Job.record_cost().

    Empty cells if nothing was logged: the cost is unknown, not zero."""
    calls, cost = 0, 0.0
    for path in run_dir.glob("artifacts/repeat_*/model_costs_w*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                cost += json.loads(line)["cost_usd"]
            except (ValueError, KeyError):  # a line still being written
                continue
            calls += 1
    if not calls:
        return {"model_calls": None, "model_cost_usd": None}
    return {"model_calls": calls, "model_cost_usd": round(cost, 6)}


class PipelineUsage:
    """CPU and RAM of the worker processes and all their descendants."""

    def __init__(self, pids: list[int]):
        self._roots = []
        for pid in pids:
            try:
                self._roots.append(psutil.Process(pid))
            except psutil.NoSuchProcess:
                pass
        self._cpu_s: dict[psutil.Process, float] = {}
        self._last: float | None = None

    def sample(self) -> dict[str, Any]:
        cpu_s: dict[psutil.Process, float] = {}
        ram = 0
        now = time.monotonic()
        for process in self._processes():
            try:
                times = process.cpu_times()
                ram += _memory(process)
                cpu_s[process] = times.user + times.system
            except psutil.Error:
                continue  # it ended, or can't be read
        cores = None
        if self._last is not None and now > self._last:
            # A process not seen before started since the last sample, so all its CPU time counts.
            used = sum(seconds - self._cpu_s.get(process, 0.0) for process, seconds in cpu_s.items())
            cores = round(used / (now - self._last), 2)
        self._cpu_s, self._last = cpu_s, now
        return {
            "pipeline_processes": len(cpu_s),
            "pipeline_cpu_cores": cores,
            "pipeline_ram_gib": round(ram / GIB, 2),
        }

    def _processes(self) -> set[psutil.Process]:
        found = set()
        for root in self._roots:
            try:
                found.update([root, *root.children(recursive=True)])
            except psutil.Error:
                continue
        return found


def _memory(process: psutil.Process) -> int:
    """PSS on Linux, which splits shared pages between processes: RSS would count
    the memory that DataLoader workers share with their parent once per worker."""
    try:
        return process.memory_full_info().pss
    except (AttributeError, psutil.AccessDenied):
        return process.memory_info().rss


class MachineUsage:
    """CPU and RAM of the container if there is one, otherwise of the whole machine."""

    def __init__(self):
        self._last: tuple[float, float] | None = None
        self._cpu_limit = _cpu_limit()

    def sample(self) -> dict[str, Any]:
        now, cpu_s = time.monotonic(), _machine_cpu_s()
        cores = None
        if self._last is not None and now > self._last[0]:
            cores = round((cpu_s - self._last[1]) / (now - self._last[0]), 2)
        self._last = (now, cpu_s)
        ram, ram_limit = _machine_ram()
        return {
            "machine_cpu_cores": cores,
            "machine_cpu_limit": self._cpu_limit,
            "machine_ram_gib": round(ram / GIB, 2),
            "machine_ram_limit_gib": round(ram_limit / GIB, 2),
        }


def _cgroup(name: str) -> str | None:
    try:
        return (CGROUP / name).read_text(encoding="ascii")
    except OSError:
        return None


def _cgroup_stat(name: str, key: str) -> int | None:
    for line in (_cgroup(name) or "").splitlines():
        field, _, value = line.partition(" ")
        if field == key:
            return int(value)
    return None


def _cpu_limit() -> float:
    quota, _, period = (_cgroup("cpu.max") or "max").partition(" ")
    if quota.strip() != "max":
        return round(int(quota) / int(period), 2)
    return float(psutil.cpu_count() or 1)


def _machine_cpu_s() -> float:
    usage = _cgroup_stat("cpu.stat", "usage_usec")
    if usage is not None:
        return usage / 1e6
    times = psutil.cpu_times()
    # guest time is already part of user time
    return sum(getattr(times, f, 0.0) for f in ("user", "nice", "system", "irq", "softirq", "interrupt", "dpc"))


def _machine_ram() -> tuple[int, int]:
    """(used, limit) in bytes. Used leaves out file cache that can be freed."""
    host = psutil.virtual_memory()
    current = _cgroup("memory.current")
    if current is None:
        return host.total - host.available, host.total
    used = int(current) - (_cgroup_stat("memory.stat", "inactive_file") or 0)
    limit = (_cgroup("memory.max") or "max").strip()
    return max(0, used), host.total if limit == "max" else min(int(limit), host.total)


def query_gpus() -> dict[str, float | None]:
    """Columns for every NVIDIA GPU, or {} if nvidia-smi is missing or fails."""
    command = ["nvidia-smi", f"--query-gpu=index,{','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    usage: dict[str, float | None] = {}
    for line in output.splitlines():
        index, *values = [value.strip() for value in line.split(",")]
        for suffix, value in zip(GPU_FIELDS.values(), values):
            try:
                number = float(value)
            except ValueError:  # e.g. "[N/A]"
                usage[f"gpu{index}_{suffix}"] = None
                continue
            usage[f"gpu{index}_{suffix}"] = round(number / 1024, 2) if suffix.endswith("gib") else number
    return usage


def _csv_path(run_dir: Path, columns: list[str]) -> Path:
    """resources.csv, or resources_2.csv, … if a run is continued on a machine with other GPUs."""
    path, number = run_dir / "resources.csv", 2
    while path.exists():
        with path.open(encoding="utf-8-sig") as handle:
            if handle.readline().strip() == ",".join(columns):
                break
        path, number = run_dir / f"resources_{number}.csv", number + 1
    return path
