# Design, audit and extend policies

Use `discover` to select a category, then `describe` to read required
parameters, ranges in the descriptions, defaults, nesting key and model card.
In Python use `medaugmentx.list_model_cards()` and `model_card(name)` when
available. Import transforms from `medaugmentx.transforms` and containers
from `medaugmentx`.

| Phantom / preset | Python factory in medaugmentx.presets | Review before applying |
| --- | --- | --- |
| mri / mri | mri_pipeline | Check intensity scale for Rician noise and bias. Inspect motion, ghosting and k-space effects against the intended acquisition. |
| ct / ct | ct_pipeline | Confirm modality values before windowing, beam hardening or metal streaks. Use normalize_output for final normalization. |
| xray / dxr | dxr_pipeline | Keep projection inputs 2D. Check scatter, grid direction and contrast. |
| dbt / dbt | dbt_pipeline | Preserve depth and anisotropic spacing. Review slab shifts, compression, dropout, streaks, elastic deformation and limited-angle blur across slices. |

The other three presets accept normalize. Keep allow_flip false until orientation
and task semantics support it. For laterality-specific RandomFlip, configure
label_axis and the corresponding involutive mask, keypoint and box label maps.
Test a forced flip twice for recovery. Check physical versus voxel units for
affine and elastic steps. When matching histograms, use a training-only
reference and protect the serialized values.

## Build and inspect

```json
{"action":"policy","format":"python","policy":{"name":"Compose","params":{"transforms":[{"name":"RandomAffine","params":{"rotation":5}},{"name":"OneOf","params":{"p":0.4,"transforms":[{"name":"GaussianBlur"},{"name":"GaussianNoise","params":{"std":0.01}}]}}]}}}
```

Compose runs a sequence. OneOf can take weights. SomeOf selects n without
replacement. Selected children run regardless of their own p in both selectors.
Guard and PerChannel take a single params.transform. Verify the built tree
with `iter_pipeline` or `pipeline_summary`. Edit a node then regenerate its
document. Keep existing document hashes intact when loading.

```python
from medaugmentx import (
    Guard,
    VolumeValidator,
    iter_pipeline,
    record_augmentation,
    replay_augmentation,
)
from medaugmentx.phantoms import ct_phantom
from medaugmentx.presets import ct_pipeline
from medaugmentx.serialization import from_json, to_json

volume = ct_phantom()
validator = VolumeValidator(require_finite=True)
policy = Guard(ct_pipeline(seed=7), validator=validator, on_fail="raise", seed=7)
loaded = from_json(to_json(policy))
assert list(iter_pipeline(loaded))
output, record = record_augmentation(loaded, volume)
assert validator.validate(output, volume).ok
replay_augmentation(record, volume)
```

Run stress on the underlying policy before adding a fallback. Examine both
warnings and errors. Choose bounds in output units and foreground-loss limits
suited to the crop. Guard supports raise (ValidationError), warn (keep output),
revert (return input), or retry (bounded total attempts then revert). Check
traces for skipped branches and reversions. Record any unresolved findings.

Use `preview` then `gallery` with matching draw settings. Inspect annotation
overlays and differences. For a saved montage use
`medaugmentx.preview_augmentation(policy, volume, new_png_path, samples=4, seed=7)`
with the viz extra. This uses a sequence of draws. For human editing run
`medaugmentx studio --phantom ct --policy policy.json` locally using the
exported JSON text. In notebooks use `medaugmentx.studio.launch(policy, volume, block=False)`,
retrieve `studio.current_policy()` after editing and call `studio.stop()`
in a finally block. Recheck edited policies before training.

## Custom transforms and serialization

Use Python for custom code. Import the registration module in every process
that loads the policy. The standalone CLI only knows its installed registry.

```python
from medaugmentx import Transform
from medaugmentx.serialization import register_transform, to_json, from_json
from medaugmentx.phantoms import mri_phantom
import numpy as np


@register_transform
class DemoOffset(Transform):
    def apply(self, volume):
        return volume.replace(image=volume.image + self.rng.uniform(-0.01, 0.01))

    def to_dict(self):
        return {"name": type(self).__name__, "params": {"p": self.p, "seed": self._seed}}


v = mri_phantom()
step = DemoOffset(seed=8)
copy = from_json(to_json(step))
np.testing.assert_array_equal(step(v).image, copy(v).image)
```

Serialize every constructor option. For geometry use MedVolume.warp with
matching point and image mappings and explicit label interpolation. Test
identity, p=0, determinism, mask IDs and transformed targets. Use
`from_dict` on versioned documents, `to_yaml` / `from_yaml` with the yaml
extra, and `policy_document` for a fresh configuration fingerprint.
