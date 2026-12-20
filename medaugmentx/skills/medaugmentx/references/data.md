# Load and align data

For files, use `medaugmentx[io]` or the individual `dicom` and `nifti` extras.
Inspect locally with a request such as

```json
{"action":"inspect","image":"t1.nii.gz","mask":"seg.nii.gz","channels":{"flair":"flair.nii.gz"},"validator":{"require_geometry":true}}
```

Check finite fraction, intensity range, label counts, spacing and geometry.
NIfTI loading reverses file axes and preserves orientation. Confirm registration
before enabling nearest-neighbour mask resampling. For already registered
images on different known grids, use `ResampleToGrid(primary.shape, primary.affine)`
on the secondary image before `primary.with_channels({"flair": secondary})`.
Check world alignment. Shape alone cannot establish registration.

Use `medaugmentx.io.load_dicom_series(path)` for a classic monochrome file or
one regular series. Inspect strict failures before proceeding. Enhanced and
multiframe inputs are unsupported. PatientID is excluded by default but burned-in
pixels can still identify people. For NIfTI export use
`save_nifti(volume, new_path, mask_path=new_mask_path, allow_assumed_geometry=False)`
from `medaugmentx.io` on a known grid. Choose unused destinations and reload
with `load_nifti(new_path, mask_path=new_mask_path)` to check grid and label IDs.
Export secondary images separately using `volume.select_channel(name)`.

NumPy requests use .npy files with optional same-shaped labels and registered
channels. Supply spacing or an affine via Python when available. Use a 2D HW
or 3D DHW image. Spacing in mm, point coordinates and corners follow array
axis order. Boxes concatenate minima then maxima. A 4×4 affine maps voxel
centres to RAS mm. Never infer patient orientation from an axis name.

## Prepare a grid and draw a training patch

```python
import numpy as np
from medaugmentx import MedVolume, apply_for_sample
from medaugmentx.transforms import ResampleToSpacing, ResampleToGrid, ClassBalancedCrop

mask = np.zeros((8, 24, 32), dtype=np.uint8)
mask[2:6, 6:18, 8:24] = 3
v = MedVolume(
    mask.astype("float32"),
    mask=mask,
    affine=np.diag([2.0, 1.0, 1.0, 1.0]),
    keypoints=np.array([[3.0, 9.0, 12.0]]),
    keypoint_labels=np.array([3]),
    bboxes=np.array([[2.0, 6.0, 8.0, 5.0, 17.0, 23.0]]),
    bbox_labels=np.array([3]),
)
world = v.index_to_world(v.keypoints)
prepared = ResampleToSpacing(1.0, max_voxels=1000000)(v)
np.testing.assert_allclose(prepared.world_to_index(world), prepared.keypoints)
crop = ClassBalancedCrop((8, 16, 16), labels=(3,), foreground_prob=1.0)
patch = apply_for_sample(crop, prepared, seed=42, sample_id="demo")
patch = patch.remove_out_of_bounds_targets(min_visibility=0.25)
assert patch.shape == (8, 16, 16) and 3 in patch.mask
restored = ResampleToGrid(v.shape, v.affine)(prepared)
np.testing.assert_allclose(restored.affine, v.affine)
```

Choose a voxel budget before upsampling. For fixed shape use Pad followed
by CenterCrop, or Resize if changing resolution is intended. Restoring a grid
cannot recover cropped content. Check mask dtype, retained classes and target
visibility after spatial steps. For registered images, sample geometry once
on the whole volume. Intensity steps affect the primary image by default.
Wrap them in PerChannel for independent draws, or use shared=True for the
same draw. Use `volume.stack_channels("flair")` for primary-first model input.
