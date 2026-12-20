# Working with MedAugmentX

For augmentation tasks, start with the [MedAugmentX skill](medaugmentx/skills/medaugmentx/SKILL.md).
Run `python -m medaugmentx.cli agent` from this checkout to discover the current
registry and supported JSON requests. Use `python -m medaugmentx.cli agent -`
for one request on stdin. Keep real scans, identifiers, previews, output
archives and replay records out of the repository.

For feature changes, check discovery and the relevant skill reference alongside
the Python API. Exercise `python -m pytest tests/test_agent.py` plus the tests
for the affected module. The full suite uses `python -m pip install -e '.[dev]'`
and `python -m pytest`.

## Source checkout workflows

- For measured timing, run `python benchmarks/benchmark.py --shape 32 128 128 --repeats 10 --threads 1 --names RandomAffine GaussianNoise --json timing.json`
  with an unused destination. Compare median, p95 and memory on matching
  hardware, versions, thread counts and shapes. See [benchmark limitations](benchmarks/README.md).
- For a synthetic training comparison, run `python examples/compare_segmentation_policies.py`
  and inspect paired deltas and class support. For the CPU CNN experiment,
  install the torch extra and run `python benchmarks/segmentation_experiment.py --json experiment.json --epochs 12 --seeds 0 1 2`
  with a fresh report path.
- For the MRI, CT and DBT tutorials, install the notebooks extra and run
  `python notebooks/run_notebooks.py`. Keep committed notebooks output-free.
  For the four-modality gallery, install the viz extra and run
  `python examples/generate_readme_gallery.py --output-dir preview-output`
  in a checkout with an unused preview directory. Check both the PNG and JSON manifest.
