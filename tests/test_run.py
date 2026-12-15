"""End-to-end runs with the dummy adapter."""

from conftest import QUESTIONS, only_run_dir, read, write_yaml


def test_run_writes_everything(root, cli):
    assert cli("run", "--pipeline", "dummy", "--benchmark", "tiny") == 0
    run_dir = only_run_dir(root, "dummy")

    inputs = read(run_dir / "input.json")
    assert [q["id"] for q in inputs] == [q["id"] for q in QUESTIONS]
    assert all("answer" not in q for q in inputs), "adapters must not see answers"

    predictions = read(run_dir / "predictions_1.json")
    assert [p["id"] for p in predictions] == [q["id"] for q in QUESTIONS]
    assert all(p["status"] == "ok" for p in predictions)
    assert not list(run_dir.glob("*.part*.json"))

    metrics = read(run_dir / "metrics_1.json")
    assert set(metrics) == {"exact_match"}
    summary = read(run_dir / "summary.json")
    assert summary["status"] == "completed"
    assert summary["repeats"][0]["counts"]["ok"] == len(QUESTIONS)
    assert summary["average"]["exact_match"]["repeats"] == 1
    assert (run_dir / "logs" / "run.log").is_file() and (run_dir / "logs" / "adapter.log").is_file()


def test_selection_workers_and_repeats(root, cli):
    assert cli("run", "--pipeline", "dummy", "--benchmark", "tiny", "--ids", "0-2,5", "--workers", "2", "--repeats", "2") == 0
    run_dir = only_run_dir(root, "dummy")
    for repeat in (1, 2):
        assert [p["id"] for p in read(run_dir / f"predictions_{repeat}.json")] == [0, 1, 2, 5]
    assert (run_dir / "logs" / "adapter_w1.log").is_file()
    summary = read(run_dir / "summary.json")
    assert [entry["repeat"] for entry in summary["repeats"]] == [1, 2]
    assert summary["average"]["exact_match"]["repeats"] == 2


def test_scores_csv_has_a_row_per_repeat(root, cli):
    import csv

    assert cli("run", "--pipeline", "flaky", "--benchmark", "tiny", "--repeats", "2") == 0
    run_dir = only_run_dir(root, "flaky")
    with open(run_dir / "scores.csv", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["repeat"] for row in rows] == ["1", "2", "average"]
    assert rows[0]["pipeline_error"] == "1" and rows[0]["unparsed"] == "1"
    assert "exact_match.multiple_choice.score_all" in rows[0]
    metrics = read(run_dir / "metrics_1.json")["exact_match"]["summary"]
    assert float(rows[0]["exact_match.score_all"]) == round(metrics["score_all"], 4)


def test_failures_and_continue(root, cli):
    assert cli("run", "--pipeline", "flaky", "--benchmark", "tiny", "--run-name", "r1") == 0
    run_dir = root / "outputs" / "flaky" / "tiny" / "r1"
    statuses = {p["id"]: p["status"] for p in read(run_dir / "predictions_1.json")}
    assert statuses[1] == "infra_error"
    assert statuses[2] == "pipeline_error"
    assert statuses[3] == "unparsed"
    first_latency = {p["id"]: p["latency_s"] for p in read(run_dir / "predictions_1.json")}

    assert cli("run", "--continue", str(run_dir)) == 0
    after = {p["id"]: p for p in read(run_dir / "predictions_1.json")}
    assert after[1]["status"] == "ok", "infrastructure failures are rerun"
    assert after[2]["status"] == "pipeline_error", "pipeline failures are kept"
    assert after[3]["status"] == "unparsed", "unparsed answers are kept"
    assert after[0]["latency_s"] == first_latency[0], "finished questions are not rerun"
    summary = read(run_dir / "summary.json")
    assert len(summary["sessions"]) == 2
    assert summary["repeats"][0]["counts"]["infra_error"] == 0


def test_continue_refuses_changed_pipeline_config(root, cli):
    assert cli("run", "--pipeline", "flaky", "--benchmark", "tiny", "--run-name", "r1") == 0
    path = root / "configs" / "pipelines" / "flaky.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("first", "random"), encoding="utf-8")
    assert cli("run", "--continue", "flaky/tiny/r1") == 2


def test_continue_latest_and_rejects_new_selection(root, cli):
    assert cli("run", "--pipeline", "flaky", "--benchmark", "tiny") == 0
    assert cli("run", "--continue", "--ids", "1") == 2
    assert cli("run", "--continue") == 0


def test_crashing_adapter_leaves_run_incomplete(root, cli):
    (root / "adapters" / "broken").mkdir()
    (root / "adapters" / "broken" / "adapter.py").write_text("raise SystemExit(3)\n", encoding="utf-8")
    write_yaml(root / "configs" / "pipelines" / "broken.yaml", {"adapter": "broken", "environment": "runner"})
    assert cli("run", "--pipeline", "broken", "--benchmark", "tiny") == 1
    run_dir = only_run_dir(root, "broken")
    summary = read(run_dir / "summary.json")
    assert summary["status"] == "incomplete"
    assert summary["repeats"][0]["counts"]["missing"] == len(QUESTIONS)
    assert not (run_dir / "metrics_1.json").exists()


def test_secrets_are_redacted(root, cli):
    write_yaml(
        root / "configs" / "pipelines" / "withmodel.yaml",
        {"adapter": "dummy", "environment": "runner", "models": {"llm": "judge"}},
    )
    assert cli("run", "--pipeline", "withmodel", "--benchmark", "tiny", "--ids", "0") == 0
    run_dir = only_run_dir(root, "withmodel")
    for path in run_dir.rglob("*"):
        if path.is_file():
            assert "sk-secret-123" not in path.read_text(encoding="utf-8", errors="ignore"), path


def test_score_adds_evaluators(root, cli):
    assert cli("run", "--pipeline", "dummy", "--benchmark", "tiny") == 0
    run_dir = only_run_dir(root, "dummy")
    write_yaml(root / "configs" / "evaluators" / "strict.yaml", {"type": "exact_match", "params": {"normalize": False}})
    assert cli("score", str(run_dir), "--evaluator", "strict") == 0
    metrics = read(run_dir / "metrics_1.json")
    assert set(metrics) == {"exact_match", "strict"}
    # "dummy" matches "Dummy." only after normalization.
    assert metrics["exact_match"]["summary"]["by_type"]["open_ended"]["score_all"] == 0.5
    assert metrics["strict"]["summary"]["by_type"]["open_ended"]["score_all"] == 0.0


def test_unknown_names_fail_cleanly(root, cli):
    assert cli("run", "--pipeline", "nope", "--benchmark", "tiny") == 2
    assert cli("run", "--pipeline", "dummy", "--benchmark", "nope") == 2
    assert cli("run", "--pipeline", "dummy", "--benchmark", "tiny", "--evaluator", "llm_judge@missing") == 2
    assert cli("run", "--pipeline", "dummy", "--benchmark", "tiny", "--evaluator", "exact_match@judge") == 2
    assert not (root / "outputs").exists()
