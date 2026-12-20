"""Transport-independent dataset and schema contracts."""

import json

import numpy as np
import pytest

from medaugmentx.agent import run_request
from medaugmentx.agent_schema import DESCRIPTIONS, request_schema, response_schema

pytest.importorskip("jsonschema")
from jsonschema import Draft202012Validator  # noqa: E402

SAMPLES = [{"id": "one", "phantom": "mri"}, {"id": "two", "phantom": "mri"}]
POLICY = {"name": "GaussianNoise", "params": {"std": 0.01}}


def run(action, **kwargs):
    reply = run_request({"action": action, **kwargs})
    assert reply["ok"], reply
    return reply["result"]


def test_contracts():
    for action in DESCRIPTIONS:
        schemas = run("schema", target=action)
        for s in [schemas["request"], schemas["response"], request_schema(action, tool=True)]:
            Draft202012Validator.check_schema(s)
    for job in [
        *run("discover")["examples"],
        {"action": "batch", "samples": SAMPLES, "policy": POLICY},
    ]:
        Draft202012Validator(request_schema(job["action"])).validate(job)
        assert run("validate", request=job)["valid"]
        Draft202012Validator(response_schema()).validate(run_request(job))
    Draft202012Validator(response_schema()).validate(run_request({}))


@pytest.mark.parametrize(
    "job",
    [
        {"action": "batch", "samples": [], "preset": "ct"},
        {"action": "batch", "samples": SAMPLES * 2, "policy": POLICY},
        {"action": "batch", "samples": [{"id": "../bad", "phantom": "mri"}], "policy": POLICY},
        {"action": "batch", "samples": SAMPLES, "preset": "ct"},
        {"action": "workflow", "samples": SAMPLES, "draws": 0},
        {"action": "workflow", "samples": [{"id": "s", "image": "scan.npy"}]},
        {"action": "apply", "phantom": "ct", "image": "scan.npy", "preset": "ct"},
        {"action": "apply", "phantom": "ct", "preset": "ct", "options": {"normalize": True}},
        {"action": "policy", "policy": {"name": "GaussianBlur", "params": {"typo": False}}},
        {"action": "apply", "phantom": "ct", "preset": "ct", "epoch": False},
        {"action": "stress", "phantom": "ct", "preset": "ct", "draws": 501},
        {"action": "preview", "phantom": "ct", "preset": "ct", "mask_alpha": 1.1},
    ],
)
def test_preflight(job):
    assert not run_request({"action": "validate", "request": job})["ok"]


def test_batch(tmp_path):
    target = tmp_path / "job"
    source = [*SAMPLES, {"id": "missing", "image": str(tmp_path / "missing.npy")}]
    job = {"samples": source, "policy": POLICY, "seed": 12}
    assert run("validate", request={"action": "batch", **job, "output_dir": str(target)})["valid"]
    assert not target.exists()
    report = run("batch", **job, output_dir=str(target))
    assert report == json.loads((target / "manifest.json").read_text())
    assert report["passed"] == 2 and report["failed"] == 1 and not report["complete"]
    hashes = {i["id"]: i["output_sha256"] for i in report["items"] if i["status"] == "passed"}
    assert hashes["one"] != hashes["two"]
    reverse = run("batch", samples=SAMPLES[::-1], policy=POLICY, seed=12)
    assert hashes == {i["id"]: i["output_sha256"] for i in reverse["items"]}
    record = json.loads((target / "sample-one.json").read_text())
    assert run("replay", phantom="mri", record=record)["verified"]
    assert not run_request({"action": "batch", **job, "output_dir": str(target)})["ok"]
    with np.load(target / "sample-one.npz", allow_pickle=False) as saved:
        assert saved["image"].shape == saved["mask"].shape


def test_refinement(tmp_path):
    candidates = {
        "collapse": {"policy": {"name": "CenterCrop", "params": {"size": [1, 1]}}},
        "noise": {"policy": POLICY},
    }
    job = run("workflow", samples=SAMPLES, candidates=candidates, draws=2)
    assert job["selected"] == "noise" and job["complete"]
    assert len(job["rounds"]) == 2 and not job["rounds"][0]["eligible"]
    target = tmp_path / "outputs"
    failed = run(
        "workflow",
        samples=SAMPLES,
        candidates={"bad": candidates["collapse"]},
        draws=1,
        output_dir=str(target),
    )
    assert failed["reason"] == "no_eligible_policy" and not target.exists()
    failed = run("workflow", samples=SAMPLES, validator={"require_geometry": True})
    assert failed["reason"] == "input_validation_failed"
    rejected = run(
        "batch",
        samples=SAMPLES,
        policy=POLICY,
        validator={"require_geometry": True},
        output_dir=str(target),
    )
    assert rejected["rejected"] == 2 and not list(target.glob("*.npz"))


def test_paired_ranking(tmp_path):
    labels = np.eye(5, dtype=np.uint8)
    ref = str(tmp_path / "ref.npy")
    base = str(tmp_path / "base.npy")
    np.save(ref, labels)
    np.save(base, np.zeros_like(labels))
    perfect = {"a": ref, "b": ref}
    partial = {"a": ref, "b": base}
    evaluation = {
        "references": perfect,
        "train_patients": ["train"],
        "case_to_patient": {"a": "v1", "b": "v2"},
        "predictions": {
            "baseline": {"0": partial},
            "noise": {"0": partial},
            "blur": {"0": perfect},
        },
        "labels": [1],
        "bootstrap_replicates": 10,
    }
    job = {
        "action": "workflow",
        "samples": SAMPLES,
        "draws": 1,
        "evaluation": evaluation,
        "candidates": {"noise": {"policy": POLICY}, "blur": {"policy": {"name": "GaussianBlur"}}},
    }
    result = run_request(job)["result"]
    assert (
        result["selected"] == "blur"
        and result["evaluation"]["policies"]["blur"]["delta_vs_baseline"] == 0.5
    )
    assert run_request({**job, "min_gain": 0.6})["result"]["selected"] is None
    evaluation["train_patients"] = ["v1"]
    assert not run_request(job)["ok"]


def test_failed_write_does_not_publish_record(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("Write failed")

    monkeypatch.setattr("medaugmentx.agent_jobs._save", fail)
    target = tmp_path / "job"
    result = run("batch", samples=SAMPLES[:1], policy=POLICY, output_dir=str(target))
    assert result["failed"] == 1
    assert [p.name for p in target.iterdir()] == ["manifest.json"]
