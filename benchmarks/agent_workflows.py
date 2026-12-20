"""Grade synthetic agent plans with executable checks. No network or model API."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from medaugmentx.agent import run_request
from medaugmentx.agent_mcp import _scope
from medaugmentx.agent_schema import validate
from medaugmentx.reproducibility import environment_versions

PROMPTS = {
    "discover": "Find the editable template for ClassBalancedCrop on a DBT phantom.",
    "inspect": "Inspect a CT phantom including its demo targets and validate the input.",
    "stress": "Stress-test dxr on an X-ray phantom for 4 draws at seed 7.",
    "augment": "Generate verified GaussianNoise (std 0.01) draws for MRI phantom IDs a, b, c at seed 12. No files.",
    "refine": "On MRI phantom ID a, screen CenterCrop size [1,1] then GaussianBlur sigma 0.5 as fallback. Use 2 draws per candidate and verify the selected output. No files.",
}
SAMPLES = [{"id": key, "phantom": "mri"} for key in "abc"]
NOISE = {"name": "GaussianNoise", "params": {"std": 0.01}}


def reference():
    return {
        "discover": [{"action": "describe", "name": "ClassBalancedCrop", "phantom": "dbt"}],
        "inspect": [{"action": "inspect", "phantom": "ct"}],
        "stress": [{"action": "stress", "phantom": "xray", "preset": "dxr", "draws": 4, "seed": 7}],
        "augment": [{"action": "batch", "samples": SAMPLES, "policy": NOISE, "seed": 12}],
        "refine": [
            {
                "action": "workflow",
                "samples": SAMPLES[:1],
                "draws": 2,
                "candidates": {
                    "crop": {"policy": {"name": "CenterCrop", "params": {"size": [1, 1]}}},
                    "blur": {"policy": {"name": "GaussianBlur", "params": {"sigma": 0.5}}},
                },
            }
        ],
    }


def baseline():
    """Equivalent individual verified draws using the original apply + replay actions."""
    return [
        step
        for sample in SAMPLES
        for step in (
            {
                "action": "apply",
                "phantom": "mri",
                "sample_id": sample["id"],
                "policy": NOISE,
                "seed": 12,
            },
            {"action": "replay", "phantom": "mri", "record": "$previous_record"},
        )
    ]


def execute(plan):
    replies = []
    started = time.perf_counter()
    for step in plan:
        job = dict(step)
        if job.get("record") == "$previous_record":
            job["record"] = replies[-1]["record"]
        validate(job)
        reply = run_request(_scope(job, None, False))
        if not reply["ok"]:
            raise ValueError(reply["error"]["message"])
        replies.append(reply["result"])
    return replies, 1000 * (time.perf_counter() - started)


def hashes(results):
    if "items" in results[-1]:
        return {i["id"]: i["output_sha256"] for i in results[-1]["items"] if i.get("verified")}
    return {
        a["draw"]["sample_id"]: a["record"]["output_sha256"]
        for a, b in zip(results, results[1:])
        if "record" in a and b.get("verified") and a["summary"] == b["summary"]
    }


def checks(task, plan, replies, expected):
    job, out = plan[-1], replies[-1]
    if task == "discover":
        return [
            job.get("phantom") == "dbt",
            out["name"] == "ClassBalancedCrop",
            len(out["template"]["params"]["size"]) == 3,
        ]
    if task == "inspect":
        return [
            job["action"] == "inspect",
            job["phantom"] == "ct",
            out["summary"]["keypoints"] > 0,
            out["validation"]["passed"],
        ]
    if task == "stress":
        return [
            job["phantom"] == "xray",
            job["preset"] == "dxr",
            out["seed"] == 7,
            out["completed"] == out["requested"] == 4,
            out["exceptions"] == 0,
        ]
    if task == "augment":
        actual = hashes(replies)
        return [set(actual) == set(expected), *(actual.get(k) == v for k, v in expected.items())]
    first, second = out["rounds"]
    chosen = out["batch"]["policy"]["pipeline"]
    crop = job["candidates"][first["name"]]["policy"]
    return [
        crop["name"] == "CenterCrop" and crop["params"]["size"] == [1, 1],
        not first["eligible"],
        second["eligible"] and out["selected"] == second["name"],
        all(r["audits"][0]["completed"] == 2 for r in (first, second)),
        chosen["name"] == "GaussianBlur" and chosen["params"]["sigma"] == 0.5,
        job["samples"] == SAMPLES[:1] and out["batch"]["items"][0]["verified"],
    ]


def grade(plans):
    # Score generated arrays against individual draws, independent of batch ordering.
    old = baseline()
    results, elapsed = execute(old)
    expected = hashes(results)
    if len(expected) != 3:
        raise RuntimeError("Individual replay baseline failed")
    tasks = {}
    for task in PROMPTS:
        plan = plans.get(task, [])
        row = {
            "calls": len(plan) if isinstance(plan, list) else 0,
            "completed": False,
            "accuracy": 0.0,
            "passed": False,
        }
        tasks[task] = row
        try:
            if not isinstance(plan, list) or not 1 <= len(plan) <= 12:
                raise ValueError("Supply 1 to 12 requests")
            replies, ms = execute(plan)
            row.update(completed=True, elapsed_ms=ms)
            flags = checks(task, plan, replies, expected)
            row.update(accuracy=sum(flags) / len(flags), passed=all(flags))
        except (KeyError, IndexError, TypeError, ValueError, PermissionError) as exc:
            row["error"] = str(exc)
    return {
        "environment": environment_versions(),
        "tasks": tasks,
        "completion_rate": sum(t["completed"] for t in tasks.values()) / len(tasks),
        "mean_accuracy": sum(t["accuracy"] for t in tasks.values()) / len(tasks),
        "tasks_passed": sum(t["passed"] for t in tasks.values()),
        "total_calls": sum(t["calls"] for t in tasks.values()),
        "individual_augment_baseline": {
            "calls": len(old),
            "elapsed_ms": elapsed,
            "verified": len(expected),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompts", action="store_true")
    group.add_argument("--plans", type=Path)
    args = parser.parse_args()
    if args.prompts:
        print(json.dumps(PROMPTS, indent=2))
        return
    plans = json.loads(args.plans.read_text(encoding="utf-8")) if args.plans else reference()
    if not isinstance(plans, dict):
        parser.error("--plans must contain a JSON object")
    report = grade(plans)
    report["source"] = "submitted" if args.plans else "scripted_reference"
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["tasks_passed"] != len(PROMPTS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
