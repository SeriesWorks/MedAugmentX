"""Screen two synthetic MRI policies and verify the selected draw in memory."""

import json

from medaugmentx.agent import run_request


def run(action, **fields):
    reply = run_request({"action": action, **fields})
    if not reply["ok"]:
        raise RuntimeError(reply["error"])
    return reply["result"]


def main():
    if "screen" not in run("discover")["actions"]:
        raise RuntimeError("Install this checkout with the agent extra")
    settings = {"samples": [{"id": "a", "phantom": "mri"}], "seed": 7}
    job = {
        **settings,
        "draws": 2,
        "candidate_order": ["crop", "blur"],
        "candidates": {
            "crop": {"policy": {"name": "CenterCrop", "params": {"size": [1, 1]}}},
            "blur": {"policy": {"name": "GaussianBlur", "params": {"sigma": 0.5}}},
        },
    }
    plan = run("validate", request={"action": "screen", **job})["plan"]
    review = run("screen", **job)
    if not review["complete"]:
        raise RuntimeError((review["reason"], review["inspection"], review["rounds"]))
    rounds = [
        {"name": row["name"], **row["totals"], "issues": row["audits"][0]["issues"]}
        for row in review["rounds"]
    ]
    batch = run("batch", **settings, policy=review["selected_policy"])
    item = batch["items"][0]
    if not batch["complete"] or not item.get("verified"):
        raise RuntimeError(item)
    return {
        "plan": plan,
        "rounds": rounds,
        "selected": review["selected"],
        "policy_sha256": batch["policy"]["policy_sha256"],
        "draw": item["draw"],
        "verified": item["verified"],
        "output_sha256": item["output_sha256"],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
