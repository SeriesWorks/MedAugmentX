"""Exercise the JSON contract at the same entry point as installed clients."""

import io
import json
import sys

import numpy as np
import pytest

from medaugmentx.cli import main
from medaugmentx.serialization import REGISTRY, from_dict, from_json


@pytest.fixture
def call(monkeypatch, capsys):
    def invoke(request=None, *, fails=False):
        args = ["agent"]
        if request is not None:
            raw = request if isinstance(request, str) else json.dumps(request)
            monkeypatch.setattr(sys, "stdin", io.StringIO(raw))
            args.append("-")
        code = main(args)
        body = json.loads(capsys.readouterr().out)
        assert (body["version"], body["ok"], code) == (1, not fails, int(fails)), body.get("error")
        return body["error" if fails else "result"]

    return invoke


def test_discovery(call):
    info = call()
    names = {name for group in info["transforms"].values() for name in group}
    assert names == set(REGISTRY)
    for name in names:
        entry = call({"action": "describe", "name": name})
        assert entry["name"] == name
        if entry["category"] != "Custom":
            assert type(from_dict(entry["template"])) is REGISTRY[name]
    for topic in info["guides"]:
        assert call({"action": "guide", "topic": topic})["text"].strip()
    for example in info["examples"]:
        call(example)


@pytest.mark.parametrize(
    "phantom,preset", [("ct", "ct"), ("xray", "dxr"), ("mri", "mri"), ("dbt", "dbt")]
)
def test_preset_roundtrip(call, phantom, preset):
    policy = call({"action": "policy", "preset": preset, "format": "json"})
    assert type(from_dict(policy["policy"])) is type(from_json(policy["export"]["text"]))
    source = {"phantom": phantom}
    request = {
        "action": "apply",
        **source,
        "policy": policy["policy"],
        "seed": 8,
        "sample_id": "case",
        "epoch": 1,
        "index": 2,
    }
    output = call(request)
    record = output["record"]
    assert record["output_sha256"] == call(request)["record"]["output_sha256"]
    replay = {"action": "replay", **source, "record": record}
    assert call(replay)["summary"] == output["summary"]
    assert "fingerprint" in call({**replay, "demo_targets": False}, fails=True)["message"]
    policy["policy"]["policy_sha256"] = ""
    assert "hash" in call(request, fails=True)["message"]


def test_views_and_stress(call):
    request = {"phantom": "ct", "policy": {"name": "GaussianNoise", "params": {"std": 0.1}}}
    preview = call({"action": "preview", **request})
    assert preview["output"] and not preview["error"]
    gallery = call({"action": "gallery", "count": 2, **request})
    assert len(gallery["items"]) == 2
    report = call({"action": "stress", "draws": 3, **request})
    assert report["passed"] == report["requested"] == 3


def test_local_data(call, tmp_path):
    image = np.arange(16).reshape(4, 4)
    path = str(tmp_path / "image.npy")
    np.save(path, image)
    mask = str(tmp_path / "mask.npy")
    np.save(mask, image > 8)
    source = {"image": path, "mask": mask, "channels": {"aux": path}}
    assert call({"action": "inspect", **source})["summary"]["channels"]["aux"]
    dest = tmp_path / "result.npz"
    request = {"action": "apply", **source, "policy": {"name": "Compose"}, "output": str(dest)}
    rejected = call({**request, "validator": {"intensity_bounds": [0, 1], "strict_bounds": True}})
    assert not rejected["validation"]["passed"] and not dest.exists()
    assert call(request)["output"] == str(dest)
    assert call(request, fails=True)["type"] == "FileExistsError"
    with np.load(dest, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["channel_aux"], image)
        np.testing.assert_array_equal(saved["mask"], image > 8)


def test_comparison(call, tmp_path):
    path = str(tmp_path / "labels.npy")
    np.save(path, np.eye(4, dtype=bool))
    maps = {"a": path, "b": path}
    request = {
        "action": "compare",
        "references": maps,
        "predictions": {"baseline": {"0": maps}, "candidate": {"0": maps}},
        "case_to_patient": {"a": "one", "b": "two"},
        "train_patients": ["three"],
        "labels": [1],
    }
    assert call(request)["policies"]["candidate"]["mean_dice"] == 1
    call({**request, "train_patients": ["one"]}, fails=True)


@pytest.mark.parametrize(
    "bad",
    [
        "{",
        "[]",
        '{"action":"discover","action":"guide"}',
        {},
        {"action": "inspect", "image": "missing", "phantom": "ct"},
        {"action": "apply", "phantom": "ct"},
        {"action": "apply", "preset": "ct", "options": {"allow_flip": "false"}},
        {"action": "guide", "topic": "../private"},
        {"action": "stress", "draw": 1},
        {"action": "inspect", "phantom": "ct", "demo_targets": "false"},
    ],
)
def test_invalid(call, bad):
    assert call(bad, fails=True)["message"]


def test_nested_error(tmp_path, capsys):
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps(
            {
                "action": "policy",
                "policy": {"name": "Compose", "params": {"transforms": [{"name": "Unknown"}]}},
            }
        )
    )
    assert main(["agent", str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["path"] == [0]


def test_volume_template(call):
    entry = call({"action": "describe", "name": "CenterCrop", "phantom": "dbt"})
    assert len(entry["template"]["params"]["size"]) == 3
    result = call({"action": "apply", "phantom": "dbt", "policy": entry["template"]})
    assert result["summary"]["shape"] == entry["template"]["params"]["size"]


@pytest.mark.parametrize(
    "fields",
    [
        {"image": ""},
        {"mask": False},
        {"channels": []},
        {"validator": {"require_geometry": "false"}},
    ],
)
def test_request_types(call, fields):
    assert call({"action": "inspect", **fields}, fails=True)["type"] == "ValueError"
