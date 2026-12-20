# Dataset automation

Install `medaugmentx[agent]` for validation and dataset jobs. Use the `mcp`
extra for stdio on Python 3.10+. Only process trusted requests and policy
parameters. Review allocation sizes before processing large scans.

## Choose a transport

Run `medaugmentx mcp` for synthetic data. With `--root /trusted/dataset`,
supply relative paths within that directory. Add `--allow-write` to allow
new output archives and batch directories. Keep the root private and stable
while jobs run. A connected client can read pixels from that directory,
including through previews. Only connect clients permitted to receive those
data. The CLI uses working-directory paths and has no root restriction.

Call `medaugmentx_discover` for tools. Each MCP name is `medaugmentx_` plus
the action, with the action field omitted from its arguments. Read the
structured response's ok flag and any validation or job status. Use the
JSON text with an integer-preserving parser for replay data.

## Validate before execution

Send the following as individual CLI requests with `medaugmentx agent -`.

```json
{"action":"schema","target":"batch"}
```

```json
{"action":"validate","request":{"action":"batch","samples":[{"id":"a","phantom":"mri"}],"preset":"mri"}}
```

The first returns Draft 2020-12 schemas for the request and response envelope.
The second checks the structure, compiles policies and checks manifest IDs
without file I/O on scans. Transform-specific parameter checks happen in
the constructors. Preflight cannot verify file contents, output permissions,
registration or data-dependent compatibility.

## Process a dataset

```json
{"action":"batch","samples":[{"id":"a","image":"a.nii.gz","mask":"a_seg.nii.gz"},{"id":"b","image":"b.nii.gz","mask":"b_seg.nii.gz"}],"preset":"mri","seed":12,"epoch":0,"index":0,"output_dir":"run-001"}
```

Use a unique opaque id per sample (1–80 ASCII letters, digits, hyphens or
underscores, case-insensitive uniqueness). Supply a single modality per job.
Order does not affect draws. For another replica, increment index. Keep the
original source mapping for replay. Optional validator settings apply to
all draws. Without output_dir the job returns checks and hashes only.

Choose an unused directory under an existing parent. Each passing draw is
replayed before writing sample-ID.npz and sample-ID.json (replay record).
Read manifest.json and require complete=true before using a whole run.
Inspect failed and rejected rows separately. A partial job can return
ok=true. Retry failed cases in a fresh directory with unchanged IDs, seed,
epoch and index. Use the manifest to identify completed pairs after a failure.

## Select and refine a policy

```json
{"action":"workflow","samples":[{"id":"a","phantom":"mri"}],"draws":3,"seed":7,"candidates":{"crop":{"policy":{"name":"CenterCrop","params":{"size":[1,1]}}},"blur":{"policy":{"name":"GaussianBlur","params":{"sigma":0.5}}}}}
```

This deliberately tests a collapsing crop to demonstrate fallback. For
file inputs supply modality (mri, ct, dxr, dbt) or explicit candidates.
Without candidates, try the modality preset followed by a fixed Gaussian
blur if the preset fails. Review whether either is appropriate. The default
search is structural. Provide ordered candidates to constrain the alternatives.
Each candidate is a policy or preset specification, with up to 16 candidates.
Use a client that preserves key order. The workflow checks the inputs, then
tries candidates in order until every requested draw passes on every sample.
Review warnings, branch rates, exceptions and truncation in rounds. Inspect
selected and batch.complete. No eligible candidate means no output directory.

For task-based ranking, add evaluation using the compare request fields
from the training topic, omitting action. Use predictions on a dedicated
selection split, never the final test set. In this nested comparison,
case_to_patient identifies the selection cases and validation_patients
identifies any separate upstream tuning patients that must be excluded.
Supply predictions from previously trained runs for baseline and every
named candidate. Check that the policy and prediction names correspond.
The tool cannot verify training provenance. It ranks by paired mean Dice
gain, skips nonpositive gains and gains below min_gain (default 0), then
applies the same structural checks. Review uncertainty before interpreting
a result. Keep the final test split untouched until the policy is frozen.
