---
name: medaugmentx
description: Build, inspect, stress-test and replay MedAugmentX augmentation policies for MRI, CT, radiographs and tomosynthesis. Use for registered images and annotations, medical imaging data loaders, training adapters, custom transforms and segmentation policy comparisons.
---

# MedAugmentX

Run `python -m medaugmentx.cli agent` for the installed version, actions, fields,
presets and transform names. If unavailable, install the project in the target
Python environment. From a checkout use `python -m pip install -e .`.

Choose the relevant workflow. Each reference also ships as a JSON `guide` topic.

- [Automation](references/automation.md) for MCP, schemas, dataset batches, validation ranking and policy refinement.
- [Requests](references/requests.md) for the local JSON protocol, output files, errors and full replay loop.
- [Data](references/data.md) for DICOM, NIfTI, NumPy, labels, boxes, landmarks, physical grids and registered channels.
- [Policies](references/policies.md) for modality selection, transforms, validation, Studio, visual QA, export and extensions.
- [Training](references/training.md) for reproducibility across workers, PyTorch, MONAI, TorchIO and patient-level comparisons.

Start with a matching phantom if no data was supplied. For example,

```sh
echo '{"action":"stress","phantom":"xray","preset":"dxr","seed":7,"draws":4}' | python -m medaugmentx.cli agent -
```

For dataset jobs, use `validate` to check the planned draw count. Use `screen`
to review candidates before passing `selected_policy` to `batch`. Use
`workflow` when the first eligible candidate should run automatically.

Confirm the array order, modality, target types, intensity units and whether
laterality matters before adapting a policy. Inspect the real input separately
when authorized. Check validation issues and the applied branches. Verify a
recorded draw by replaying it on the same input. Preserve the policy document,
environment, draw settings and relevant counts or hashes in the handoff.

Keep processing local. Treat scans, paths, rendered pixels, histogram references,
error text and records as sensitive. Use opaque sample IDs. Structural checks
and synthetic examples cannot establish clinical suitability or training benefit.
Separate training augmentation from deterministic holdout preprocessing.
