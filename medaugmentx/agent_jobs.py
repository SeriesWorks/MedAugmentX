"""Sequential dataset jobs. Only one source and its draws need to fit in memory."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from medaugmentx import VolumeValidator, replay_augmentation, volume_summary
from medaugmentx.agent import _compare, _compile, _load, _save
from medaugmentx.reproducibility import environment_versions
from medaugmentx.serialization import policy_document
from medaugmentx.studio.session import StudioSession

Job = dict[str, Any]


def _modality(request: Job) -> str | None:
    modalities = {
        "dxr" if s["phantom"] == "xray" else s["phantom"]
        for s in request["samples"]
        if "phantom" in s
    }
    if "modality" in request:
        modalities.add(request["modality"])
    if "preset" in request:
        modalities.add(request["preset"])
    if len(modalities) > 1:
        raise ValueError(
            "Conflicting phantom and preset modalities. Split the manifest by modality."
        )
    return next(iter(modalities), None)


def check_manifest(request: Job) -> None:
    samples = request["samples"]
    if len({s["id"].casefold() for s in samples}) != len(samples):
        raise ValueError("Sample IDs must be unique, including on case-insensitive filesystems")
    if any(
        not s["id"].isascii() or not s["id"].replace("-", "a").replace("_", "a").isalnum()
        for s in samples
    ):
        raise ValueError("Use simple ASCII sample IDs")
    modality = _modality(request)
    if request["action"] == "workflow" and not request.get("candidates"):
        if not modality or ("modality" not in request and any("image" in s for s in samples)):
            raise ValueError("Specify modality or explicit policy candidates for file inputs")
    for spec in request.get("candidates", {}).values():
        if modality and spec.get("preset", modality) != modality:
            raise ValueError("Candidate preset does not match the manifest modality")
    if "evaluation" in request:
        evaluation = request["evaluation"]
        baseline = evaluation.get("baseline", "baseline")
        if set(evaluation["predictions"]) - {baseline} != set(request["candidates"]):
            raise ValueError("Candidate names must match all non-baseline prediction groups")


def _draw(request: Job, sample: Job) -> Job:
    return {"sample_id": sample["id"], **{k: request.get(k, 0) for k in ("seed", "epoch", "index")}}


def _batch(request: Job, document: Job, validator: VolumeValidator) -> Job:
    directory = Path(request["output_dir"]) if "output_dir" in request else None
    if directory is not None:
        directory.mkdir(mode=0o700, exist_ok=False)
    items = []
    for sample in request["samples"]:
        draw = _draw(request, sample)
        item: Job = {"id": sample["id"], "draw": draw}
        try:
            with closing(StudioSession()) as session:
                source = _load(session, sample)
                output, record = session.record_with_output({**draw, "policy": document})
                report = validator.validate(output, source)
                item["issues"] = [vars(issue) for issue in report.issues]
                if not report.ok:
                    item["status"] = "rejected"
                else:
                    replay_augmentation(record, source)
                    item.update(
                        status="passed", verified=True, output_sha256=record["output_sha256"]
                    )
                    if directory is not None:
                        stem = directory / ("sample-" + sample["id"])
                        archive = stem.with_suffix(".npz")
                        sidecar = stem.with_suffix(".json")
                        # Stage both artifacts before exposing either at its final name.
                        with TemporaryDirectory(dir=directory) as stage:
                            staged = Path(stage)
                            with (staged / sidecar.name).open("x", encoding="utf-8") as handle:
                                json.dump(record, handle, allow_nan=False)
                            _save(str(staged / archive.name), output)
                            (staged / sidecar.name).rename(sidecar)
                            (staged / archive.name).rename(archive)
                        item.update(output=str(archive), record_path=str(sidecar))
        except Exception as exc:
            item.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        items.append(item)
    counts = {
        name: sum(item["status"] == name for item in items)
        for name in ("passed", "rejected", "failed")
    }
    result = {
        "items": items,
        "requested": len(items),
        **counts,
        "policy": document,
        "environment": environment_versions(),
        "complete": counts["passed"] == len(items),
    }
    if directory is not None:
        with (directory / "manifest.json").open("x", encoding="utf-8") as handle:
            json.dump(result, handle, allow_nan=False, indent=2)
    return result


def _screen(request: Job, document: Job) -> Job:
    audits = []
    for sample in request["samples"]:
        with closing(StudioSession()) as session:
            _load(session, sample)
            audit = session.stress(
                {
                    **_draw(request, sample),
                    "draws": request.get("draws", 3),
                    "validator": request.get("validator", {}),
                    "policy": document,
                }
            )
            audits.append({"id": sample["id"], **audit})
    return {
        "policy_sha256": document["policy_sha256"],
        "audits": audits,
        "eligible": all(a["passed"] == a["requested"] for a in audits),
    }


def run_job(request: Job) -> Job:
    check_manifest(request)
    validator = VolumeValidator.from_dict(request.get("validator", {}))
    if request["action"] == "batch":
        with closing(StudioSession()) as session:
            document = policy_document(_compile(session, request))
        return _batch(request, document, validator)

    # Evaluate a bounded, explicit search space. Never tune on final test predictions.
    modality = _modality(request)
    candidates = request.get(
        "candidates",
        {
            "preset": {"preset": modality},
            "appearance_only": {"policy": {"name": "GaussianBlur", "params": {"sigma": 0.5}}},
        },
    )
    with closing(StudioSession()) as session:
        policies = {
            name: policy_document(_compile(session, spec)) for name, spec in candidates.items()
        }
    result: Job = {"inspection": [], "rounds": [], "selected": None, "complete": False}
    for sample in request["samples"]:
        with closing(StudioSession()) as session:
            volume = _load(session, sample)
            report = validator.validate(volume)
            result["inspection"].append(
                {
                    "id": sample["id"],
                    "summary": volume_summary(volume),
                    "passed": report.ok,
                    "issues": [vars(i) for i in report.issues],
                }
            )
    if not all(item["passed"] for item in result["inspection"]):
        return {**result, "reason": "input_validation_failed"}
    order = list(policies)
    if "evaluation" in request:
        comparison = _compare(request["evaluation"].copy())
        result["evaluation"] = comparison
        scores = comparison["policies"]
        order.sort(key=lambda name: -scores[name]["delta_vs_baseline"])
    for name in order:
        if "evaluation" in request:
            gain = scores[name]["delta_vs_baseline"]
            if gain <= 0 or gain < request.get("min_gain", 0):
                result["rounds"].append(
                    {"name": name, "eligible": False, "reason": "insufficient_validation_gain"}
                )
                continue
        review = _screen(request, policies[name])
        result["rounds"].append({"name": name, **review})
        if review["eligible"]:
            result["selected"] = name
            result["batch"] = _batch(request, policies[name], validator)
            result["complete"] = result["batch"]["complete"]
            return result
    return {**result, "reason": "no_eligible_policy"}
