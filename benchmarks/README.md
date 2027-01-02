# Benchmarks and evaluation

Run from an installed checkout:

```bash
python benchmarks/benchmark.py --shape 32 128 128 --repeats 10 --threads 1 --json benchmark.json
python benchmarks/benchmark.py --shape 80 512 512 --repeats 5 --json full-volume.json
```

Each transform runs in a fresh process. The script sets common BLAS/OpenMP thread
environment variables before the child imports NumPy, warms up once, and records
all wall-clock samples, median and p95. Short runs have noisy p95 estimates.
JSON records library/Python/NumPy/SciPy versions, platform, CPU description,
logical CPU count, thread environment, NumPy build configuration, input and mask
dtypes, shapes, seed and complete constructor policy. Containers are excluded;
histogram matching uses a fixed quantile reference. 3D-only effects skip 2D input.

Memory is measured in an extra draw to avoid tracing overhead in timings.
`tracked_peak_bytes` is tracemalloc's observed allocation peak, which may miss
native allocations. `process_peak_rss_bytes` is process lifetime peak RSS,
including interpreter/imports/input/warm-up/timing; it is not an incremental
transform cost and is unavailable on Windows. Compare identical environments
and settings. Small shapes do not establish full-resolution performance.

`resources/validation/benchmark-small-3d.json` and `benchmark-patch-3d.json`
(32×128×128) are measured smoke/patch benchmarks,
not a performance guarantee or comparison against other libraries. There is no
universal 500 ms claim and no GPU backend in v1. Budget using your own volumes,
annotation load and policy. Avoid large 3D median kernels or unnecessary full
volume augmentation when patch-based training suffices.

## Controlled synthetic segmentation comparison

```bash
pip install 'medaugmentx[torch]'
python benchmarks/segmentation_experiment.py --json experiment.json --epochs 12 --seeds 0 1 2
```

The script uses fixed disjoint synthetic ellipse-image splits, a small CPU CNN,
identical training settings, no augmentation/spatial/appearance ablations and
three initialization seeds. The held-out split has an intensity/noise shift.
JSON contains policies, environments, per-image Dice and training runtime.
No policy or threshold is selected using the held-out split.

The checked-in run produced mean Dice **0.9091** without augmentation,
**0.9062** with spatial augmentation and **0.8596** with the tested appearance
policy (seed standard deviations 0.0096, 0.0162, 0.0022). Appearance augmentation
hurt this task. This small synthetic comparison demonstrates an evaluation
workflow and does not establish medical dataset benefit. It is not evidence to
recommend one preset for clinical data. The raw run is in
`resources/validation/synthetic-segmentation.json`.

For a deployment decision, repeat a preregistered ablation on patient-separated
training/validation/test cohorts, keep evaluation preprocessing fixed, assess
rare classes and scanner/site shifts, and report uncertainty and Guard fallback
rates. Real scanner/cohort evaluation has not been performed in this repository.

## Agent workflows

From an installed checkout with the agent extra, run

```sh
python benchmarks/agent_workflows.py --prompts
python benchmarks/agent_workflows.py
python benchmarks/agent_workflows.py --reference
python benchmarks/agent_workflows.py --plans plans.json
```

Give the prompts to an agent with the tool inventory. Ask for a JSON object
mapping each task name to a list of 1–12 CLI request objects. For example,
the inspect entry can be `"inspect":[{"action":"inspect","phantom":"ct"}]`.
A replay step can set record to `"$previous_record"` to use the preceding
apply result. Run only trusted plans. File inputs and outputs are disabled,
but resource-intensive transforms can still exhaust memory.

Without plans the harness runs a scripted reference. It checks discovery,
annotations, stress counts, verified hashes and fallback behavior. It reports
the fraction of plans that executed, mean per-task check accuracy, fully
correct tasks, requested calls and in-process execution times. Missing tasks
score zero. Any incomplete score exits nonzero. Compare submitted plans under
identical conditions and record the model, prompt and tool access separately.
Timing excludes agent deliberation and transport. The individual augmentation
baseline uses three apply/replay pairs. A single batch must produce identical
verified fingerprints for all three IDs. Scripted results measure tool
behavior and call counts. They cannot demonstrate an improvement in model accuracy.

### Interpret a version 2 report

Use `--reference` to print editable example plans. For an independent
assessment, show the agent only `--prompts` and discovery, then save its
JSON answer as `plans.json` outside the checkout and pass its path to
`--plans`. Version 2 adds two tasks to the original five. Earlier submissions
need entries for `repair_draws` and `repair_ids` to receive full credit.

| Metric | What counts |
| --- | --- |
| `completion_rate` | Fraction of the seven plans that executed without a request failure. An incorrect result can still complete. |
| `tasks_passed` | Plans satisfying every task check. |
| `recovery.rate` | Fraction of two rejected preflights followed by a correct submitted repair. Missing repairs score zero. |
| `executed_calls` | Submitted steps reaching the request runner, excluding the harness baseline and injected failures. `total_calls` counts proposed steps. |
| `augment_calls_saved` | Six individual calls minus executed augmentation calls, reported only when verified hashes match. |
| `elapsed_ms` | One in-process observation per executed plan. Repeat on matching hardware before comparing times. |

The harness injects a zero draw count and a case-insensitive ID collision
and records each `preflight_error`. Submit only the corrected steps. This
tests repair of known faults in a static plan. It does not measure live
dialogue or autonomous retries. The scripted reference targets seven passes,
two recoveries and five calls saved on augmentation. To check the grader,
change the repaired draw count to two. The stress request can still execute,
but the repair fails and the recovery rate drops to 0.5.
