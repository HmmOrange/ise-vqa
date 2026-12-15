"""Resource tracking: resources.csv."""

import csv
import subprocess
import sys
import time

from conftest import only_run_dir, write_yaml

from ise_vqa import resources


def rows_of(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_run_records_resources_and_continue_appends(root, cli):
    assert cli("run", "--pipeline", "flaky", "--benchmark", "tiny", "--workers", "2") == 0
    path = only_run_dir(root, "flaky") / "resources.csv"
    first = rows_of(path)
    assert first and float(first[0]["machine_ram_limit_gib"]) > 0
    assert cli("run", "--continue") == 0
    after = rows_of(path)
    assert after[: len(first)] == first and len(after) > len(first)


def test_interval_zero_turns_it_off(root, cli):
    write_yaml(root / "configs" / "config.yaml", {"run": {"resource_interval_s": 0}})
    assert cli("run", "--pipeline", "dummy", "--benchmark", "tiny") == 0
    assert not (only_run_dir(root, "dummy") / "resources.csv").exists()


def test_broken_tracking_does_not_fail_the_run(root, cli, monkeypatch):
    def broken():
        raise RuntimeError("no counters")

    monkeypatch.setattr(resources, "_machine_ram", broken)
    assert cli("run", "--pipeline", "dummy", "--benchmark", "tiny") == 0
    assert "resource tracking stopped" in (only_run_dir(root, "dummy") / "logs" / "run.log").read_text(encoding="utf-8")


def test_counts_child_processes(tmp_path):
    child = "x = bytearray(200 * 1024 * 1024)\nwhile True: pass"
    parent = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}], timeout=4)"
    proc = subprocess.Popen([sys.executable, "-c", parent], stderr=subprocess.DEVNULL)
    tracker = resources.ResourceTracker(tmp_path, 1, interval_s=0.5)
    tracker.start([proc.pid])
    time.sleep(3)
    tracker.stop()
    proc.wait(timeout=10)
    rows = rows_of(tmp_path / "resources.csv")
    assert max(float(r["pipeline_ram_gib"]) for r in rows) > 0.19
    assert max(float(r["pipeline_cpu_cores"] or 0) for r in rows) > 0.5


def test_gpu_columns(monkeypatch):
    output = "0, 87, 2048, 24576, 250.5, 61\n1, 0, 1, 24576, [N/A], 40\n"
    monkeypatch.setattr(resources.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=output))
    gpus = resources.query_gpus()
    assert gpus["gpu0_util_pct"] == 87 and gpus["gpu0_vram_gib"] == 2 and gpus["gpu0_vram_total_gib"] == 24
    assert gpus["gpu1_power_w"] is None


def test_other_columns_go_to_a_new_file(tmp_path):
    (tmp_path / "resources.csv").write_text("a,b\n", encoding="utf-8-sig")
    assert resources._csv_path(tmp_path, ["a", "b"]).name == "resources.csv"
    assert resources._csv_path(tmp_path, ["a", "c"]).name == "resources_2.csv"


def test_model_cost_adds_up_over_workers_and_continue(root, cli):
    script = root / "adapters" / "dummy" / "adapter.py"
    text = script.read_text(encoding="utf-8")
    script.write_text(text.replace(
        '        qid = question["id"]\n        delay', '        qid = question["id"]\n        self.job.record_cost(0.01)\n        delay'
    ).replace("        self.params = job.params\n", "        self.params = job.params\n        self.job = job\n"), encoding="utf-8")
    assert cli("run", "--pipeline", "flaky", "--benchmark", "tiny", "--workers", "2") == 0
    path = only_run_dir(root, "flaky") / "resources.csv"
    last = rows_of(path)[-1]
    assert (last["model_calls"], float(last["model_cost_usd"])) == ("7", 0.07)  # failed questions included
    assert cli("run", "--continue") == 0  # reruns the one infra_error
    last = rows_of(path)[-1]
    assert (last["model_calls"], float(last["model_cost_usd"])) == ("8", 0.08)


def test_unknown_cost_is_empty_not_zero(root, cli):
    assert cli("run", "--pipeline", "dummy", "--benchmark", "tiny") == 0
    assert rows_of(only_run_dir(root, "dummy") / "resources.csv")[-1]["model_cost_usd"] == ""
