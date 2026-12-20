"""One local JSON request per process, using the same policies and draws as Studio."""

from __future__ import annotations

import inspect
import json
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from medaugmentx import (
    MedVolume,
    Transform,
    VolumeValidator,
    __version__,
    compare_segmentation_policies,
    pipeline_summary,
    replay_augmentation,
    volume_summary,
)
from medaugmentx.serialization import REGISTRY, _make_serialisable, policy_document
from medaugmentx.studio.catalog import category_of, describe_transform
from medaugmentx.studio.session import PHANTOMS, PRESETS, PolicyError, StudioSession

_SKILL = Path(__file__).parent / "skills" / "medaugmentx"
_GUIDES = {
    "start": "SKILL.md",
    **{name: f"references/{name}.md" for name in ("requests", "data", "policies", "training")},
}
_SOURCE = {"image", "mask", "resample_mask", "channels", "phantom", "demo_targets"}
_POLICY = {"policy", "preset", "options"}
_DRAW = _SOURCE | _POLICY | {"seed", "epoch", "index", "sample_id"}
_VIEW = _DRAW | {"axis", "position", "mask_alpha", "channel", "window_mode", "window"}
_FIELDS = {
    "discover": set(),
    "guide": {"topic"},
    "describe": {"name"} | _SOURCE,
    "policy": _POLICY | {"format"},
    "inspect": _SOURCE | {"validator"},
    "apply": _DRAW | {"validator", "output"},
    "replay": _SOURCE | {"record", "validator", "output"},
    "preview": _VIEW,
    "gallery": _VIEW | {"count"},
    "stress": _DRAW | {"validator", "draws"},
    "compare": set(inspect.signature(compare_segmentation_policies).parameters),
}


def _discover() -> dict[str, Any]:
    groups: dict[str, list[str]] = {}
    for name, cls in REGISTRY.items():
        groups.setdefault(category_of(cls), []).append(name)
    return {
        "fields": {key: sorted(value) for key, value in _FIELDS.items()},
        "guides": list(_GUIDES),
        "transforms": groups,
        "phantoms": list(PHANTOMS),
        "presets": {
            name: {
                key: param.default
                for key, param in inspect.signature(factory).parameters.items()
                if param.kind == param.KEYWORD_ONLY
            }
            for name, factory in PRESETS.items()
        },
        "validator": VolumeValidator().to_dict(),
        "examples": [
            {"action": "guide", "topic": "requests"},
            {"action": "describe", "name": "RandomAffine"},
            {"action": "apply", "phantom": "mri", "preset": "mri", "seed": 42},
        ],
    }


def _load(session: StudioSession, request: dict[str, Any]) -> MedVolume:
    if ("image" in request) == ("phantom" in request):
        raise ValueError("Supply exactly one image or phantom")
    if "phantom" in request:
        if {"mask", "resample_mask", "channels"} & request.keys():
            raise ValueError("mask, resample_mask and channels require image")
        session.load_phantom(request["phantom"], demo_targets=request.get("demo_targets", True))
    else:
        if "demo_targets" in request:
            raise ValueError("demo_targets requires phantom")
        if "resample_mask" in request and not (
            request.get("mask") and request["image"].lower().endswith((".nii", ".nii.gz"))
        ):
            raise ValueError("resample_mask requires a NIfTI image and mask")
        session.load_path(
            request["image"], request.get("mask"), resample_mask=request.get("resample_mask", False)
        )
        for name, path in request.get("channels", {}).items():
            session.add_channel(name, path)
    assert session.volume is not None
    return session.volume


def _compare(request: dict[str, Any]) -> dict[str, Any]:
    def maps(paths: dict[str, str]) -> dict[str, np.ndarray]:
        return {key: np.load(path, allow_pickle=False) for key, path in paths.items()}

    predictions = {}
    for name, runs in request.pop("predictions").items():
        if any(
            not seed.isascii() or not seed.isdecimal() or str(int(seed)) != seed for seed in runs
        ):
            raise ValueError("Training seed keys must be canonical non-negative integers")
        predictions[name] = {int(seed): maps(paths) for seed, paths in runs.items()}
    return compare_segmentation_policies(maps(request.pop("references")), predictions, **request)


def _save(path: str, volume: MedVolume) -> None:
    if not path.endswith(".npz"):
        raise ValueError("output must end in .npz")
    fields = (
        "image",
        "mask",
        "spacing",
        "affine",
        "keypoints",
        "keypoint_labels",
        "bboxes",
        "bbox_labels",
    )
    arrays = {key: getattr(volume, key) for key in fields if getattr(volume, key) is not None}
    arrays.update({f"channel_{name}": value for name, value in volume.channels.items()})
    with open(path, "xb") as handle:
        np.savez_compressed(handle, **arrays)


def _execute(session: StudioSession, action: str, request: dict[str, Any]) -> dict[str, Any]:
    if action in {"inspect", "apply", "replay", "stress"}:
        config = request.get("validator", {})
        for key, default in VolumeValidator().to_dict().items():
            if isinstance(default, bool) and key in config and type(config[key]) is not bool:
                raise ValueError(f"validator.{key} must be a boolean")
        validator = VolumeValidator.from_dict(config)
    if action not in {"inspect", "replay"}:
        if ("preset" in request) == ("policy" in request):
            raise ValueError("Supply exactly one preset or policy")
        transform: Transform
        if "preset" in request:
            options = request.get("options", {})
            if "seed" in options or any(type(v) is not bool for v in options.values()):
                raise ValueError("Preset options must be booleans. Set seed on the draw.")
            transform = PRESETS[request["preset"]](**options)
        else:
            if "options" in request:
                raise ValueError("options requires preset")
            node = request["policy"]
            transform = session.compile(node)
        document = policy_document(transform)
        session.policy = document["pipeline"]
        if action == "policy":
            result: dict[str, Any] = {"policy": document, "summary": pipeline_summary(transform)}
            if "format" in request:
                result["export"] = session.export(session.policy, request["format"])
            return result

    volume = _load(session, request)
    if action in {"preview", "gallery", "stress"}:
        return getattr(session, action)({**request, "policy": session.policy})

    result = {}
    reference = None
    if action == "apply":
        draw = session._draw_options(request)
        reference = volume
        volume, result["record"] = session.record_with_output(draw)
        result["draw"] = draw
    elif action == "replay":
        reference = volume
        volume = replay_augmentation(request["record"], volume)
        result["verified"] = True
    report = validator.validate(volume, reference)
    result["summary"] = volume_summary(volume, reference)
    result["validation"] = {"passed": report.ok, "issues": [vars(issue) for issue in report.issues]}
    if "output" in request and report.ok:
        _save(request["output"], volume)
        result["output"] = request["output"]
    return result


def _dispatch(request: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise ValueError("Expected a JSON object")
    action = request.pop("action", None)
    if action not in _FIELDS:
        raise ValueError(f"Expected action in {list(_FIELDS)}")
    unknown = request.keys() - _FIELDS[action]
    if unknown:
        raise ValueError(f"Unexpected fields for {action}: {sorted(unknown)}")
    for key in ("image", "mask", "output"):
        if key in request and (not isinstance(request[key], str) or not request[key].strip()):
            raise ValueError(f"{key} must be a non-empty path")
    for key in ("channels", "validator", "options", "record", "policy"):
        if key in request and not isinstance(request[key], dict):
            raise ValueError(f"{key} must be an object")
    for key in ("demo_targets", "resample_mask"):
        if key in request and type(request[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if action == "discover":
        return _discover()
    if action == "guide":
        topic = request.get("topic", "start")
        return {"topic": topic, "text": (_SKILL / _GUIDES[topic]).read_text(encoding="utf-8")}
    if action == "describe":
        description = describe_transform(request["name"])
        if description["category"] != "Custom":
            with closing(StudioSession()) as session:
                if request.keys() & _SOURCE:
                    _load(session, request)
                description["template"] = session.new_step(request["name"])
        return description
    if action == "compare":
        return _compare(request)
    with closing(StudioSession()) as session:
        return _execute(session, action, request)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def run_cli(path: str | None) -> int:
    """Keep stdout machine-readable even when a backend rejects a request."""
    envelope = {"version": 1, "library_version": __version__}
    try:
        if path is None:
            request = {"action": "discover"}
        else:
            raw = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
            request = json.loads(raw, object_pairs_hook=_unique)
            json.dumps(request, allow_nan=False)
        result = _make_serialisable(_dispatch(request))
        response = json.dumps({**envelope, "ok": True, "result": result}, allow_nan=False)
    except Exception as exc:
        error: dict[str, Any] = {"type": type(exc).__name__, "message": str(exc)}
        if isinstance(exc, PolicyError):
            error["path"] = exc.path
        print(json.dumps({**envelope, "ok": False, "error": error}))
        return 1
    print(response)
    return 0
