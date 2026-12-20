"""The model-agnostic suite launcher preserves benchmark measurement order."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path


HELPER = Path(__file__).resolve().parents[1] / "playbook/runners/parallel_inference.py"

FAKE_PREDICT = r'''
import argparse
import csv
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
for option in ("model", "suite", "summary", "ticket-id"):
    parser.add_argument("--" + option, required=True)
args = parser.parse_args()
members = json.load(open(args.suite, encoding="utf-8"))["members"]
summaries = []
print("MASK=" + os.environ["CUDA_VISIBLE_DEVICES"], flush=True)
print("WORKER_HOME=" + os.environ["HOME"], flush=True)
print("FLASHINFER_CACHE=" + os.environ["FLASHINFER_CACHE_DIR"], flush=True)
if os.environ.get("FAKE_WORKER_BARRIER"):
    from pathlib import Path
    barrier = Path(os.environ["FAKE_WORKER_BARRIER"])
    (barrier / os.environ["CUDA_VISIBLE_DEVICES"]).touch()
    deadline = time.monotonic() + 10
    while not all((barrier / mask).exists() for mask in ("0", "1")):
        if time.monotonic() >= deadline:
            sys.exit(11)
        time.sleep(0.01)
if os.environ.get("FAKE_FAIL_MASK") == os.environ["CUDA_VISIBLE_DEVICES"]:
    if os.environ.get("FAKE_FAIL_AFTER_ARTIFACT"):
        deadline = time.monotonic() + 10
        while not os.path.exists(os.environ["FAKE_FAIL_AFTER_ARTIFACT"]):
            if time.monotonic() > deadline:
                sys.exit(10)
            time.sleep(0.01)
    else:
        time.sleep(0.2)
    sys.exit(5)
for index, member in enumerate(members, start=1):
    if member["name"] == "benchmark 1" and os.environ.get("FAKE_WAIT_FOR_FIRST_COMMIT") == "1":
        deadline = time.monotonic() + 5
        while not os.path.exists(os.environ["FAKE_FIRST_MERGED_OUTPUT"]):
            if time.monotonic() >= deadline:
                sys.exit(9)  # The runner waited for this worker to finish.
            time.sleep(0.01)
        print("FIRST_BENCHMARK_COMMITTED_BEFORE_WORKER_EXIT", flush=True)
    with open(member["questions"], newline="", encoding="utf-8") as handle:
        questions = list(csv.DictReader(handle))
    progress = {"step": len(questions), "total": len(questions),
                "benchmark_name": member["name"], "benchmark_index": index,
                "benchmark_total": len(members)}
    early_progress = member["name"] == "benchmark 0" and os.environ.get("FAKE_EARLY_PROGRESS") == "1"
    if early_progress:
        print("__PROGRESS__:" + args.ticket_id + ":" + json.dumps(progress), flush=True)
        time.sleep(0.2)
        if os.path.exists(os.environ["FAKE_FIRST_MERGED_OUTPUT"]):
            sys.exit(8)  # A final step is not proof that artifacts are written.
    with open(member["output"], "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "prediction"])
        writer.writeheader()
        for row in questions:
            writer.writerow({"id": row["id"], "prediction": "answer-" + row["id"]})
    turns = int(os.environ.get("FAKE_TURNS", "1"))
    records = [{"row_index": j, "request_index": j * turns + turn,
                "generated_tokens": 2, "finish_reason": "stop", "turn": turn + 1}
               for j in range(len(questions)) for turn in range(turns)]
    with open(member["diagnostics"], "w", encoding="utf-8") as handle:
        json.dump({"schema_version": 1, "records": records}, handle)
    if not early_progress:
        print("__PROGRESS__:" + args.ticket_id + ":" + json.dumps(progress), flush=True)
    summaries.append({"name": member["name"], "n_rows": len(questions),
                      "n_requests": len(records), "n_unparseable": 0})
    time.sleep(0.01)
with open(args.summary, "w", encoding="utf-8") as handle:
    json.dump({"members": summaries}, handle)
'''


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _suite(tmp_path: Path, row_counts: list[int]) -> Path:
    members = []
    for index, count in enumerate(row_counts):
        root = tmp_path / f"benchmark-{index}"
        root.mkdir()
        questions = root / "questions.csv"
        _write_csv(questions, ["id", "question"], [
            {"id": str(j), "question": f"question {j}"} for j in range(count)
        ])
        sample = root / "sample.csv"
        _write_csv(sample, ["id", "prediction"], [{"id": "0", "prediction": ""}])
        config = root / "inference_config.yaml"
        config.write_text(
            "implementation_config:\n  llm_kwargs:\n    tensor_parallel_size: 1\n",
            encoding="utf-8",
        )
        members.append({
            "name": f"benchmark {index}",
            "benchmark_id": f"validation:{index}", "config": str(config),
            "questions": str(questions), "sample_submission": str(sample),
            "output": str(root / "predictions.csv"),
            "diagnostics": str(root / "diagnostics.json"),
        })
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"members": members}), encoding="utf-8")
    return suite


def _run(tmp_path: Path, row_counts: list[int], turns: int = 1, scope: str = "measured",
         *, synchronize_workers: bool = False) -> tuple[str, list[dict]]:
    predict = tmp_path / "predict.py"
    predict.write_text(FAKE_PREDICT, encoding="utf-8")
    suite = _suite(tmp_path, row_counts)
    summary = tmp_path / "summary.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", TMPDIR="/tmp", FAKE_TURNS=str(turns))
    if synchronize_workers:
        barrier = tmp_path / "worker-barrier"
        barrier.mkdir()
        env["FAKE_WORKER_BARRIER"] = str(barrier)
    result = subprocess.run(
        [sys.executable, str(HELPER), "--predict", str(predict),
         "--model", "unused", "--suite", str(suite),
         "--summary", str(summary), "--ticket-id", "test-ticket",
         "--allocated-gpus", "2", "--gpus-per-worker", "1", "--progress-scope", scope],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # Dynamic work claiming permits one replica to finish every short task.
    masks = {line.split("MASK=", 1)[1] for line in result.stdout.splitlines() if "MASK=" in line}
    assert masks and masks <= {"0", "1"}
    summaries = json.loads(summary.read_text())["members"]
    assert [m["name"] for m in summaries] == [f"benchmark {i}" for i in range(len(row_counts))]
    assert [m["n_rows"] for m in summaries] == row_counts
    members = json.loads(suite.read_text())["members"]
    for member, count in zip(members, row_counts):
        with open(member["output"], newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert rows == [{"id": str(i), "prediction": f"answer-{i}"} for i in range(count)]
    return result.stdout, members


def test_sample_suite_marks_progress_as_calibration(tmp_path):
    output, members = _run(tmp_path, [64, 30], scope="calibration")
    markers = [json.loads(line.split(":", 2)[2]) for line in output.splitlines()
               if line.startswith("__PROGRESS__:")]
    assert markers and all(m.get("progress_scope") == "calibration" for m in markers)
    assert sum(m.get("benchmark_complete", False) for m in markers) == 2
    assert "__PHASE__:test-ticket:length_calibration@" in output
    assert all(Path(m["output"]).exists() for m in members)


def test_large_single_benchmark_is_sharded_and_merged_in_original_order(tmp_path: Path) -> None:
    output, members = _run(tmp_path, [2400])
    assert "2 independent replica(s)" in output
    with open(members[0]["output"], newline="", encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))
    assert [row["id"] for row in predictions] == [str(j) for j in range(2400)]
    records = json.loads(Path(members[0]["diagnostics"]).read_text())["records"]
    assert [row["row_index"] for row in records] == list(range(2400))
    assert [row["request_index"] for row in records] == list(range(2400))
    assert '"benchmark_name":"benchmark 0"' in output


def test_separate_benchmarks_share_one_job_but_use_distinct_gpus(tmp_path: Path) -> None:
    # Hold each worker's first task until both have claimed work, so isolation
    # coverage does not depend on OS scheduling or the speed of fake inference.
    output, members = _run(tmp_path, [1400, 1300], synchronize_workers=True)
    assert "2 independent replica(s)" in output
    assert "MASK=0" in output and "MASK=1" in output
    homes = [line.split("=", 1)[1] for line in output.splitlines()
             if "WORKER_HOME=" in line]
    flashinfer = [line.split("=", 1)[1] for line in output.splitlines()
                  if "FLASHINFER_CACHE=" in line]
    assert len(set(homes)) == 2
    assert len(set(flashinfer)) == 2
    for index, member in enumerate(members):
        with open(member["output"], newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == [1400, 1300][index]
        assert rows[-1]["prediction"] == f"answer-{len(rows) - 1}"


def test_shard_merge_keeps_multiple_real_requests_per_row(tmp_path: Path) -> None:
    _, members = _run(tmp_path, [2100], turns=2)
    records = json.loads(Path(members[0]["diagnostics"]).read_text())["records"]
    assert len(records) == 4200
    assert [row["request_index"] for row in records] == list(range(4200))
    assert [row["row_index"] for row in records] == [
        index for index in range(2100) for _ in range(2)
    ]


def test_completed_benchmark_survives_another_worker_failure(tmp_path: Path) -> None:
    predict = tmp_path / "predict.py"
    # Failure follows a benchmark, not a fixed GPU: replicas now steal work.
    predict.write_text(FAKE_PREDICT.replace(
        'if os.environ.get("FAKE_FAIL_MASK") == os.environ["CUDA_VISIBLE_DEVICES"]:',
        'if members[0]["name"] == "benchmark 1":'), encoding="utf-8")
    suite = _suite(tmp_path, [1300, 1400])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", TMPDIR="/tmp", FAKE_FAIL_MASK="1",
               FAKE_FAIL_AFTER_ARTIFACT=str(tmp_path / "benchmark-0/predictions.csv"))
    result = subprocess.run(
        [sys.executable, str(HELPER), "--predict", str(predict),
         "--model", "unused", "--suite", str(suite),
         "--summary", str(tmp_path / "summary.json"), "--ticket-id", "test-ticket",
         "--allocated-gpus", "2", "--gpus-per-worker", "1"],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 1
    members = json.loads(suite.read_text())["members"]
    assert Path(members[0]["output"]).is_file(), result.stdout + result.stderr
    assert Path(members[0]["diagnostics"]).is_file()
    assert not Path(members[1]["output"]).exists()


def test_benchmark_commits_before_its_worker_finishes_other_members(tmp_path: Path) -> None:
    predict = tmp_path / "predict.py"
    predict.write_text(FAKE_PREDICT, encoding="utf-8")
    suite = _suite(tmp_path, [3, 2])
    members = json.loads(suite.read_text())["members"]
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="0", TMPDIR="/tmp",
        FAKE_EARLY_PROGRESS="1", FAKE_WAIT_FOR_FIRST_COMMIT="1",
        FAKE_FIRST_MERGED_OUTPUT=members[0]["output"],
    )
    result = subprocess.run(
        [sys.executable, str(HELPER), "--predict", str(predict),
         "--model", "unused", "--suite", str(suite),
         "--summary", str(tmp_path / "summary.json"), "--ticket-id", "test-ticket",
         "--allocated-gpus", "1", "--gpus-per-worker", "1"],
        env=env, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FIRST_BENCHMARK_COMMITTED_BEFORE_WORKER_EXIT" in result.stdout
    completed = [
        json.loads(line.split(":", 2)[2])
        for line in result.stdout.splitlines()
        if line.startswith("__PROGRESS__:test-ticket:")
    ]
    assert [row["benchmark_name"] for row in completed
            if row.get("suite_rows_verified") is not None] == [
        "benchmark 0", "benchmark 1",
    ]
    assert [row["benchmark_id"] for row in completed
            if row.get("suite_rows_verified") is not None] == [
        "validation:0", "validation:1",
    ]


def test_replica_limit_is_resource_driven_and_not_capped_at_four(tmp_path: Path) -> None:
    for gpu_count, cap, expected in [(8, None, 8), (8, 3, 3)]:
        work = tmp_path / str(expected)
        work.mkdir()
        predict = work / "predict.py"
        predict.write_text(FAKE_PREDICT)
        suite = _suite(work, [16])
        command = [sys.executable, str(HELPER), "--predict", str(predict),
                   "--model", "unused", "--suite", str(suite),
                   "--summary", str(work / "summary.json"), "--ticket-id", "test-ticket",
                   "--allocated-gpus", str(gpu_count), "--gpus-per-worker", "1"]
        if cap is not None:
            command += ["--max-workers", str(cap)]
        result = subprocess.run(command, env=dict(os.environ, TMPDIR="/tmp",
                                CUDA_VISIBLE_DEVICES=",".join(map(str, range(gpu_count)))),
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert f"{expected} independent replica(s)" in result.stdout
        member = json.loads(suite.read_text())["members"][0]
        with open(member["output"]) as handle:
            assert [row["id"] for row in csv.DictReader(handle)] == list(map(str, range(16)))


def test_interrupted_batches_resume_without_duplicate_predictions(tmp_path):
    predict = tmp_path / 'predict.py'
    predict.write_text(FAKE_PREDICT.replace(
        '    progress = {',
        '''    with open(os.environ['CALL_LOG'], 'a') as trace:
        trace.write(questions[0]['id'] + '\\n')
    if os.environ.get('FAIL_BATCH') == questions[0]['id']:
        sys.exit(5)
    progress = {'''))
    suite = _suite(tmp_path, [300])
    trace = tmp_path / 'calls.txt'
    command = [sys.executable, str(HELPER), '--predict', str(predict), '--model', 'unused',
               '--suite', str(suite), '--summary', str(tmp_path / 'summary.json'),
               '--ticket-id', 'test-ticket', '--allocated-gpus', '1', '--gpus-per-worker', '1']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CALL_LOG=str(trace), TMPDIR='/tmp')
    first = subprocess.run(command, env={**env, 'FAIL_BATCH': '128'}, capture_output=True, text=True, timeout=30)
    assert first.returncode != 0
    member = json.loads(suite.read_text())['members'][0]
    assert not Path(member['output']).exists()
    # Retry may have a different replica count; committed batch identity is stable.
    command[command.index('--allocated-gpus') + 1] = '2'
    env['CUDA_VISIBLE_DEVICES'] = '0,1'
    second = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
    assert second.returncode == 0, second.stdout + second.stderr
    assert sorted(trace.read_text().splitlines(), key=int) == ['0', '128', '128', '256']
    with open(member['output']) as handle:
        assert [row['id'] for row in csv.DictReader(handle)] == list(map(str, range(300)))
    records = json.loads(Path(member['diagnostics']).read_text())['records']
    assert [r['row_index'] for r in records] == list(range(300))
    assert [r['request_index'] for r in records] == list(range(300))
    # Full output reuse also requires the configuration identity, not just its row count.
    Path(member['config']).write_text(Path(member['config']).read_text() + 'seed: 42\n')
    third = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
    assert third.returncode == 0, third.stdout + third.stderr
    assert sorted(trace.read_text().splitlines()[-3:], key=int) == ['0', '128', '256']
