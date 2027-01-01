# MedAugmentX

**Design, inspect, and reproduce medical image augmentation policies for AI training.**

[![PyPI](https://img.shields.io/pypi/v/medaugmentx)](https://pypi.org/project/medaugmentx/)
[![Docs](https://img.shields.io/badge/docs-medaugmentx-087e8b.svg)](https://seriesworks.github.io/MedAugmentX/)
[![Python](https://img.shields.io/badge/python-3.9%20%E2%80%93%203.14-blue.svg)](https://pypi.org/project/medaugmentx/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/SeriesWorks/MedAugmentX/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20191189.svg)](https://doi.org/10.5281/zenodo.20191189)

MedAugmentX helps medical imaging researchers and developers design and
stress-test augmentation policies for MRI, CT, X-ray, and digital breast
tomosynthesis. Inspect how a policy affects 2D images, 3D volumes, and
annotations before using it in training. Use it alongside existing PyTorch,
MONAI, or TorchIO workflows rather than replacing your training framework.

Spatial transforms apply the same sampled geometry to images and masks and use
nearest-neighbor interpolation for label maps. Resampling can use voxel spacing
in millimeters.

## Try Policy Studio

Install and launch the local browser-based Studio with a built-in synthetic
MRI phantom. No patient data or optional framework dependencies are needed.

```bash
python -m pip install medaugmentx
medaugmentx studio --phantom mri
```

Open the local address printed in your terminal if the browser does not open.
Press Ctrl+C in the terminal to stop Studio. Enable **Demo labels & targets**
in the Data tab to explore annotations. Preview image and mask overlays,
stress-test randomized draws, and export a reusable policy for training.

![Policy Studio showing synthetic MRI input and augmented slices side by side, with segmentation overlays and transform settings.](https://raw.githubusercontent.com/SeriesWorks/MedAugmentX/main/docs/assets/articles/studio-preview.png)

**55-second MRI demo:** a tight crop drops a segmentation label in 15 of 100
draws. Widening the crop preserves both labels in all 100 tested draws on this
synthetic phantom. This demonstrates structural validation, not clinical
realism or improved model accuracy.

- [Watch or download the demo (MP4)](https://raw.githubusercontent.com/SeriesWorks/MedAugmentX/main/docs/assets/demos/MedAugmentX-Policy-Studio-Demo.mp4)
- [Download the adjusted policy (JSON)](https://raw.githubusercontent.com/SeriesWorks/MedAugmentX/main/docs/assets/demos/mri-crop-demo-policy.json) and open it with **Import** in Studio
- [Read the Policy Studio guide](https://seriesworks.github.io/MedAugmentX/docs/STUDIO.html) for loading your own scans, replaying draws, and exporting policies

## Install options

The core package needs only NumPy and SciPy. For DICOM and NIfTI, install
`medaugmentx[io]`. Install the `torch`, `monai`, or `torchio` extra for
the corresponding framework. Policy Studio ships with the core package.

## Agent workflows

[Try the five-minute tutorial](docs/AGENT_QUICKSTART.md) with Codex, Claude Code
or Cursor. Compare two MRI policies and verify a draw using synthetic data.
The [agent benchmark](benchmarks/README.md#agent-workflows) scores submitted
plans for task completion, error recovery and tool use.

Run `medaugmentx agent` to discover transforms, parameters, presets and
workflow topics. Send a JSON request on stdin to run locally without a browser.

```sh
echo '{"action":"stress","phantom":"ct","preset":"ct","draws":5,"seed":7}' | medaugmentx agent -
```

Install the `agent` extra for JSON Schema validation, reproducible batches
and policy selection. The `mcp` extra adds `medaugmentx mcp` for stdio clients
on Python 3.10+. The server starts with file access disabled.

```sh
python -m pip install "medaugmentx[agent]==1.2.0"
# For an MCP client, install the mcp extra instead. It includes the agent tools.
python -m pip install "medaugmentx[mcp]==1.2.0"
```

From this checkout, install `python -m pip install -e '.[agent]'` to try
`screen`. It compares candidates without writing files. Review the results
before passing the selected policy to `batch`.

The [agent guide](https://seriesworks.github.io/MedAugmentX/docs/AGENT_WORKFLOWS.html) covers policy design, data loading,
validation, replay, framework integration and evaluation. A portable
`medaugmentx` skill ships with the package.

## Quick start

Apply a 3D spatial transform and MRI-style noise to a synthetic image with a
segmentation mask. The affine moves the image and mask together. The noise
changes only the image.

```python
import numpy as np

from medaugmentx import Compose, MedVolume
from medaugmentx.transforms import RandomAffine, RicianNoise

mask = np.zeros((16, 64, 64), dtype=np.uint8)
mask[4:12, 18:44, 14:36] = 1
image = 0.1 + 0.8 * mask.astype(np.float32)

volume = MedVolume(image=image, mask=mask, spacing=(2.0, 0.8, 0.8))
pipeline = Compose(
    [RandomAffine(rotation=7, p=1.0), RicianNoise(std=0.02)],
    seed=42,
)
augmented = pipeline(volume)

print(augmented.image.shape, np.unique(augmented.mask).tolist())
# (16, 64, 64) [0, 1]
```

Spacing is in millimeters in array order `(z, y, x)`. Fresh, equivalent
pipelines with the same integer seed reproduce the same draw sequence in the
same software environment. Save the policy as JSON or YAML to reuse its
configuration. See the [reproducibility guide](https://seriesworks.github.io/MedAugmentX/docs/RESEARCH_GUIDE.html).

## See the transforms

Explore [before-and-after examples](https://github.com/SeriesWorks/MedAugmentX/blob/main/docs/assets/modality-gallery.png) for MRI, CT,
X-ray, and digital breast tomosynthesis. The gallery uses synthetic phantoms with
effects emphasized for visibility. The [transform catalog](https://seriesworks.github.io/MedAugmentX/docs/sphinx/catalog.html)
describes the available effects and annotation handling.

## Documentation

| If you want to | Start here |
| --- | --- |
| Load DICOM or NIfTI, use PyTorch, MONAI, or TorchIO, or validate outputs | [API recipes](https://seriesworks.github.io/MedAugmentX/docs/API_EXAMPLES.html) |
| Resample voxel spacing, extract class-balanced patches, or augment registered channels | [Runnable examples](https://seriesworks.github.io/MedAugmentX/examples/README.html) |
| Work through an MRI, CT, or tomosynthesis workflow | [Tutorial notebooks](https://seriesworks.github.io/MedAugmentX/notebooks/README.html) |
| Look up a class or function | [API reference](https://seriesworks.github.io/MedAugmentX/docs/sphinx/api/index.html) |
| Understand transform assumptions and limits | [Model cards](https://seriesworks.github.io/MedAugmentX/docs/MODEL_CARDS.html) |
| Upgrade an older pipeline or check what changed | [Version 1 migration guide](https://seriesworks.github.io/MedAugmentX/docs/MIGRATION_V1.html) · [Changelog](https://github.com/SeriesWorks/MedAugmentX/blob/main/CHANGELOG.md) |

## Intended use

MedAugmentX is intended for research and training-data augmentation. Validate
your augmentation policies on representative data for your workflow. See [commercial adoption](https://seriesworks.github.io/MedAugmentX/docs/COMMERCIAL_ADOPTION.html)
and [release evidence](https://seriesworks.github.io/MedAugmentX/docs/RELEASE_READINESS.html).

## Citation

If you use MedAugmentX in research, cite the software and record the version or
commit you used. See [CITATION.cff](https://github.com/SeriesWorks/MedAugmentX/blob/main/CITATION.cff)
and confirm that the [archived DOI](https://doi.org/10.5281/zenodo.20191189)
matches the release you used.

## Contributing

See the [contribution guide](https://github.com/SeriesWorks/MedAugmentX/blob/main/CONTRIBUTING.md)
for development setup, or the [roadmap](https://seriesworks.github.io/MedAugmentX/docs/MILESTONES.html)
for project plans. Report security issues through the [security policy](https://github.com/SeriesWorks/MedAugmentX/blob/main/SECURITY.md).

## License

[MIT](https://github.com/SeriesWorks/MedAugmentX/blob/main/LICENSE)
