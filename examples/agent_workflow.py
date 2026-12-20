"""Train synthetic models, select on validation patients, then score fresh patients."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compare_segmentation_policies import features, phantoms, train_model

from medaugmentx import Compose, PerChannel
from medaugmentx.agent import run_request
from medaugmentx.serialization import policy_document
from medaugmentx.transforms import BrightnessContrast, GaussianNoise


def execute(action, **args):
    response = run_request({"action": action, **args})
    if not response["ok"]:
        raise RuntimeError(response["error"])
    return response["result"]


def experiment(folder):
    def save(name, value):
        path = folder / (name + ".npy")
        np.save(path, value, allow_pickle=False)
        return str(path)

    train = phantoms(107, 20)
    # The candidates only perturb intensities. NPY carries no patient geometry.
    samples = [
        {
            "id": f"train-{i}",
            "image": save(f"primary-{i}", v.image),
            "mask": save(f"mask-{i}", v.mask),
            "channels": {"flair": save(f"extra-{i}", v.channels["flair"])},
        }
        for i, v in enumerate(train)
    ]
    policies = {
        "baseline": Compose([]),
        "noise": PerChannel(GaussianNoise(std=0.03)),
        "contrast": PerChannel(BrightnessContrast(brightness=0.08, contrast=(0.85, 1.15))),
    }
    models = {
        name: {str(seed): train_model(train, policy, seed) for seed in range(3)}
        for name, policy in policies.items()
    }

    def predictions(split, seed, names):
        cases = {f"{split}-{i}": v for i, v in enumerate(phantoms(seed, 12, held_out=True))}
        return {
            "references": {key: save(key, v.mask) for key, v in cases.items()},
            "case_to_patient": {key: key for key in cases},
            "train_patients": [s["id"] for s in samples],
            "labels": [1],
            "predictions": {
                name: {
                    run: {
                        key: save(
                            f"{name}-{run}-{key}", ((features(v) @ weights) >= 0.5).reshape(v.shape)
                        )
                        for key, v in cases.items()
                    }
                    for run, weights in models[name].items()
                }
                for name in names
            },
        }

    validation = predictions("validation", 803, models)
    search = execute(
        "workflow",
        samples=samples,
        draws=2,
        seed=42,
        candidates={
            name: {"policy": policy_document(policy)}
            for name, policy in policies.items()
            if name != "baseline"
        },
        evaluation=validation,
        output_dir=str(folder / "verified"),
    )
    if not search["complete"] and search.get("reason") != "no_eligible_policy":
        raise RuntimeError("Dataset checks failed")
    selected = search["selected"] or "baseline"
    batch = search.get("batch")
    if selected == "baseline":
        batch = execute(
            "batch",
            samples=samples,
            policy=policy_document(policies["baseline"]),
            output_dir=str(folder / "verified"),
        )
    if not batch["complete"]:
        raise RuntimeError("Output verification failed")
    # Freeze selection before generating the final test set. Never retry based on this score.
    report = {
        "scope": "synthetic two-channel ellipses",
        "selected": selected,
        "selection": search["evaluation"]["policies"],
        "verified": batch["passed"],
    }
    test = predictions("test", 1945, models)
    report["final_test"] = execute(
        "compare", **test, validation_patients=list(validation["case_to_patient"].values())
    )
    return report


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(experiment(Path(folder)), allow_nan=False, indent=2))
