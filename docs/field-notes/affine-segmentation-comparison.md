# When a random affine lowered segmentation Dice

A rotation of a few degrees sounds like a reasonable default for training. How would you tell if it actually helped? In a small MedAugmentX experiment, a pixel classifier trained with random affine augmentation scored lower on the same held-out images than the baseline did.

| Training policy | Mean foreground Dice | Difference from baseline |
| --- | ---: | ---: |
| No spatial augmentation | 0.9864 | Reference |
| Joint random affine | 0.9735 | −0.0128 |

## What was held constant

The example generates 20 two-channel training images and 12 held-out images. Each image contains one ellipse. One channel shows a blurred ellipse against noise and the other makes the same shape easier to distinguish. The holdout generator changes the channel intensities. A small linear classifier sees only the two values at each pixel. It has no view of the outline or neighboring pixels.

Both training runs draw the same number of samples and use the same three training seeds. The affine policy rotates by up to 12 degrees, scales between 0.9 and 1.1, and translates by up to 8% of the image extent. It applies the spatial change jointly to the channels and mask. Both models are evaluated on the original held-out cases. Dice measures overlap between the predicted and reference foreground masks, with 1 representing perfect overlap.

## What the comparison buys you

The affine policy scored lower for each of the three seeds. Resampling the 12 paired holdout cases gave a 95% bootstrap interval of −0.0222 to −0.0037 for the difference in Dice. That interval describes variation across these synthetic cases. The experiment says little about a 3D network learning from real anatomy.

There is a specific follow-up worth trying. This classifier uses intensity alone, so changing the position of an ellipse gives it little new information. Interpolating image intensities near the boundary could still change which pixels it learns to call foreground. You can test that explanation by scoring boundary and interior pixels separately, or by introducing a holdout shift in geometry. The current result leaves that question open.

## Reproduce the run

From a checkout of MedAugmentX, run the following in a Python environment:

```bash
python -m pip install -e .
python examples/compare_segmentation_policies.py
```

The script prints the per-seed results, paired interval, environment versions, and serialized policies as JSON. The run above used MedAugmentX 1.1.0, Python 3.11.14, NumPy 2.4.4, and SciPy 1.17.1. [Read the exact example used for this run](https://github.com/SeriesWorks/MedAugmentX/blob/cf1fb2e82ccebfd692ca832d4eefa6b2865e6bdd/examples/compare_segmentation_policies.py).

If you try a different shift or a model with spatial context, which change first makes the affine policy help? A minimal synthetic example and the two per-seed scores you compared would make the result easy to discuss in [MedAugmentX Discussions](https://github.com/SeriesWorks/MedAugmentX/discussions).
