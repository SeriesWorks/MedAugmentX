"""Draft 2020-12 contracts shared by command-line and MCP clients."""

from __future__ import annotations

import inspect
from typing import Any

from medaugmentx import VolumeValidator
from medaugmentx.serialization import REGISTRY
from medaugmentx.studio.session import MAX_GALLERY, MAX_STRESS_DRAWS, PHANTOMS, PRESETS

Schema = dict[str, Any]
DRAFT = "https://json-schema.org/draft/2020-12/schema"
TOPICS = ["start", "requests", "data", "policies", "training", "automation"]
DESCRIPTIONS = {
    "discover": "List supported actions, presets, transform categories and examples.",
    "guide": "Read a packaged workflow guide. Start with automation for dataset jobs.",
    "schema": "Get JSON Schemas for one CLI action and the response envelope.",
    "validate": "Check a complete CLI request and compile its policies without reading scans or writing outputs.",
    "describe": "Get a transform's parameters, model card and editable node template.",
    "policy": "Compile and optionally export a preset or registered policy.",
    "inspect": "Summarize one image or phantom and check structural constraints.",
    "apply": "Run one reproducible draw and return its replay record. Output NPZ is optional.",
    "replay": "Verify a replay record against its original source and environment.",
    "preview": "Render one draw including image pixels, overlays and trace.",
    "gallery": "Render consecutive draws including image pixels.",
    "stress": "Audit multiple draws for failures, branch coverage and timing.",
    "compare": "Compare paired segmentation predictions from local NPY files.",
    "batch": "Apply a policy to a manifest of samples. Optionally write verified NPZs and records.",
    "screen": "Compare all qualifying candidates on matched draws and return the selected policy without running a batch or writing files.",
    "workflow": "Inspect samples, evaluate and refine candidate policies, then verify the selected draws.",
}
TEXT = {"type": "string", "pattern": r"\S"}
BOOL = {"type": "boolean"}
NAT = {"type": "integer", "minimum": 0}
UNIT = {"type": "number", "minimum": 0, "maximum": 1}


def obj(fields: Schema, *required: str) -> Schema:
    return {
        "type": "object",
        "properties": fields,
        "additionalProperties": False,
        "required": list(required),
    }


def mapping(value: Schema) -> Schema:
    return {
        "type": "object",
        "propertyNames": TEXT,
        "minProperties": 1,
        "additionalProperties": value,
    }


def array(item: Schema, minimum: int = 1) -> Schema:
    return {"type": "array", "items": item, "minItems": minimum}


def _validator() -> Schema:
    params = {k: BOOL for k, v in VolumeValidator().to_dict().items() if isinstance(v, bool)}
    return obj(
        {
            **params,
            "foreground_measure": {"enum": ["physical", "voxels"]},
            "intensity_bounds": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
            },
            "min_foreground_fraction": {**UNIT, "type": ["number", "null"]},
            "max_foreground_loss": {**UNIT, "type": ["number", "null"]},
            "max_intensity_shift": {"type": ["number", "null"], "minimum": 0},
        }
    )


def _source(optional: bool = False) -> Schema:
    choices: list[Schema] = [{"required": ["image"]}, {"required": ["phantom"]}]
    fields = {
        "image": TEXT,
        "mask": TEXT,
        "resample_mask": BOOL,
        "channels": mapping(TEXT),
        "phantom": {"enum": list(PHANTOMS)},
        "demo_targets": BOOL,
    }
    if optional:
        choices.append({"not": {"anyOf": [{"required": [key]} for key in fields]}})
    return {
        **obj(fields),
        "oneOf": choices,
        "dependentRequired": {
            "mask": ["image"],
            "channels": ["image"],
            "resample_mask": ["image", "mask"],
            "demo_targets": ["phantom"],
        },
    }


def _policy() -> Schema:
    node = obj({"name": {"enum": sorted(REGISTRY)}, "params": {"type": "object"}}, "name")
    document = obj(
        {
            "schema_version": {"const": 1},
            "library_version": TEXT,
            "pipeline": node,
            "policy_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        },
        "schema_version",
        "library_version",
        "pipeline",
        "policy_sha256",
    )
    presets = []
    for name, factory in PRESETS.items():
        flags = {
            k: BOOL
            for k, p in inspect.signature(factory).parameters.items()
            if p.kind == p.KEYWORD_ONLY
        }
        presets.append(
            {
                "required": ["preset"],
                "properties": {"preset": {"const": name}, "options": obj(flags)},
            }
        )
    return {
        **obj(
            {
                "preset": {"enum": list(PRESETS)},
                "options": {"type": "object"},
                "policy": {"oneOf": [node, document]},
            }
        ),
        "oneOf": [*presets, {"required": ["policy"]}],
        "dependentRequired": {"options": ["preset"]},
    }


def request_schema(action: str, *, tool: bool = False) -> Schema:
    """Produce a self-contained schema, omitting the action discriminator for MCP."""
    parts: list[Schema] = []
    if action in ("describe", "inspect", "apply", "replay", "preview", "gallery", "stress"):
        parts.append(_source(action == "describe"))
    if action in ("apply", "preview", "gallery", "stress", "policy", "batch"):
        parts.append(_policy())
    if action in ("apply", "preview", "gallery", "stress", "screen", "workflow", "batch"):
        parts.append(obj({"seed": NAT, "epoch": NAT, "index": NAT}))
        if action not in ("batch", "screen", "workflow"):
            parts.append(obj({"sample_id": {"oneOf": [TEXT, {"type": "integer"}]}}))
    if action in ("inspect", "apply", "replay", "stress", "batch", "screen", "workflow"):
        parts.append(obj({"validator": _validator()}))
    if action in ("apply", "replay"):
        parts.append(obj({"output": {"type": "string", "pattern": r"\.npz$"}}))
    if action in ("preview", "gallery"):
        parts.append(
            obj(
                {
                    "axis": {"enum": ["x", "y", "z"]},
                    "position": UNIT,
                    "mask_alpha": UNIT,
                    "window_mode": {"enum": ["input", "auto", "manual"]},
                    "window": {**array({"type": "number"}, 2), "maxItems": 2},
                    "channel": TEXT,
                }
            )
        )
    if action in ("batch", "screen", "workflow"):
        sample = _source()
        sample["properties"]["id"] = {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,80}$"}
        sample["required"] = ["id"]
        parts.append(obj({"samples": array(sample)}, "samples"))
        if action != "screen":
            parts.append(obj({"output_dir": TEXT}))
    compare = obj(
        {
            "references": mapping(TEXT),
            "predictions": mapping(
                {**mapping(mapping(TEXT)), "propertyNames": {"pattern": "^(0|[1-9][0-9]*)$"}}
            ),
            "case_to_patient": mapping(TEXT),
            "train_patients": array(TEXT),
            "validation_patients": array(TEXT, 0),
            "labels": {**array({"type": "integer", "not": {"const": 0}}), "uniqueItems": True},
            "bootstrap_replicates": NAT,
            "seed": NAT,
            "baseline": TEXT,
        },
        "references",
        "predictions",
        "case_to_patient",
        "train_patients",
        "labels",
    )
    extra = {
        "guide": obj({"topic": {"enum": TOPICS}}),
        "schema": obj({"target": {"enum": list(DESCRIPTIONS)}}, "target"),
        "validate": obj({"request": {"type": "object", "required": ["action"]}}, "request"),
        "describe": obj({"name": {"enum": sorted(REGISTRY)}}, "name"),
        "policy": obj({"format": {"enum": ["json", "yaml", "python"]}}),
        "replay": obj(
            {
                "record": {
                    "type": "object",
                    "required": [
                        "record_version",
                        "policy",
                        "environment",
                        "rng_states",
                        "rng_bindings",
                        "input_sha256",
                        "output_sha256",
                    ],
                }
            },
            "record",
        ),
        "gallery": obj({"count": {"type": "integer", "minimum": 1, "maximum": MAX_GALLERY}}),
        "stress": obj({"draws": {"type": "integer", "minimum": 1, "maximum": MAX_STRESS_DRAWS}}),
        "compare": compare,
        "workflow": obj(
            {
                "modality": {"enum": list(PRESETS)},
                "candidates": {**mapping(_policy()), "maxProperties": 16},
                "draws": {"type": "integer", "minimum": 1, "maximum": MAX_STRESS_DRAWS},
                "candidate_order": {**array(TEXT), "uniqueItems": True},
                "evaluation": compare,
                "min_gain": UNIT,
            }
        ),
    }
    parts.append(extra.get("workflow" if action == "screen" else action, obj({})))
    schema = obj({}) if tool else obj({"action": {"const": action}}, "action")
    schema.update({"$schema": DRAFT, "description": DESCRIPTIONS[action], "allOf": []})
    for part in parts:
        schema["properties"].update(part["properties"])
        schema["required"].extend(part["required"])
        if "oneOf" in part:
            schema["allOf"].append({"oneOf": part["oneOf"]})
            schema.setdefault("dependentRequired", {}).update(part["dependentRequired"])
    if action in ("gallery", "preview"):
        schema["allOf"].append(
            {
                "if": {
                    "required": ["window_mode"],
                    "properties": {"window_mode": {"const": "manual"}},
                },
                "then": {"required": ["window"]},
            }
        )
    if not schema["allOf"]:
        del schema["allOf"]
    if action in ("screen", "workflow"):
        schema["dependentRequired"] = {
            "candidate_order": ["candidates"],
            "evaluation": ["candidates"],
            "min_gain": ["evaluation"],
        }
    return schema


def response_schema() -> Schema:
    envelope = {"version": {"const": 1}, "library_version": TEXT}
    return {
        "$schema": DRAFT,
        "oneOf": [
            obj(
                {**envelope, "ok": {"const": True}, "result": {"type": "object"}},
                "version",
                "library_version",
                "ok",
                "result",
            ),
            obj(
                {
                    **envelope,
                    "ok": {"const": False},
                    "error": obj(
                        {"type": TEXT, "message": {"type": "string"}, "path": {"type": "array"}},
                        "type",
                        "message",
                    ),
                },
                "version",
                "library_version",
                "ok",
                "error",
            ),
        ],
    }


def validate(request: Schema) -> None:
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise ImportError(
            "Install medaugmentx[agent] for schema validation and dataset jobs"
        ) from exc
    action = request.get("action")
    if not isinstance(action, str) or action not in DESCRIPTIONS:
        raise ValueError("Unknown or missing action")
    error = next(Draft202012Validator(request_schema(action)).iter_errors(request), None)
    if error:
        raise ValueError(f"{error.json_path}: {error.message}")
