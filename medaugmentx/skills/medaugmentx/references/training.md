# Training and evaluation

Split by patient before fitting any preprocessing or choosing reference
histograms. Persist the policy document and environment. Derive a draw from
a stable case ID, epoch and augmentation index to reproduce it independently
of worker scheduling. An integer constructor seed reproduces a sequence in
the same environment. A policy file alone cannot resume the sequence.

```python
from medaugmentx import apply_for_sample, seed_for_sample
from medaugmentx.phantoms import mri_phantom
from medaugmentx.presets import mri_pipeline
from medaugmentx.interop import TorchTransform
import numpy as np

v = mri_phantom()
settings = dict(seed=72, sample_id="case-5", epoch=3, augmentation_index=1)
expected = apply_for_sample(mri_pipeline(), v, **settings)
policy = mri_pipeline()
policy.reseed(seed_for_sample(**settings))
adapter = TorchTransform(policy, channel_dim=0, require_mask=True)
out = adapter({"image": v.image[None], "mask": (v.image > 0.5)[None], "spacing": v.spacing})
np.testing.assert_allclose(out["image"][0], expected.image)
assert out["mask"].dtype == np.bool_
```

Use a worker-local policy when reseeding in place. For exact replay store
the record from apply or record_augmentation. On mismatch check the source,
annotations, environment and policy. Keep the original fingerprints intact.

| Adapter in medaugmentx.interop | Input contract |
| --- | --- |
| SampleTransform / TorchTransform | One spatial array or mapping with image and optional mask. Array order defaults to HW or DHW. Set channel_dim=None for purely spatial arrays. |
| MonaiMapTransform | Mapping with image and label, native XY/XYZ by default. Set label_key=None for image-only inference or spatial_order="array" for reversed axes. |
| TorchIOTransform | Subject with one intensity image and optional label, CXYZ. Set image_key and label_key explicitly when ambiguous. |

Install the matching torch, monai or torchio extra for real framework objects.
A specified channel axis must be singleton. Use MedVolume.channels for
multimodal data. Tensor computation runs on CPU. Verify restored shape,
label dtype, device, affine, spacing and synchronized targets on a known sample.

## Compare held-out predictions

Run each candidate and baseline on identical held-out cases for every
training seed. Use hard 2D/3D integer or Boolean maps on the reference grid.
Supply all training and validation patient IDs for leakage checks. In Python,
pass arrays and integer seed keys to `medaugmentx.compare_segmentation_policies`.
For JSON use .npy paths and canonical decimal seed strings.

```json
{"action":"compare","references":{"a":"a.npy","b":"b.npy"},"predictions":{"baseline":{"0":{"a":"base-a.npy","b":"base-b.npy"}},"candidate":{"0":{"a":"aug-a.npy","b":"aug-b.npy"}}},"case_to_patient":{"a":"p1","b":"p2"},"train_patients":["p3"],"validation_patients":["p4"],"labels":[1],"bootstrap_replicates":1000,"seed":1}
```

Report patient counts, class support, per-seed and per-label Dice, paired
delta and patient bootstrap interval. Two empty masks score 1. Intervals
need at least two patients and describe holdout variation conditional on
the trained runs. Keep synthetic comparisons clearly labeled.
