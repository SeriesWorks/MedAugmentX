# Local JSON requests

Use `medaugmentx agent request.json` or pipe one UTF-8 object to
`medaugmentx agent -`. Paths resolve from the working directory. No argument
returns discovery. Stdout contains one object with `version` (1),
`library_version`, `ok` and either `result` (exit 0) or `error` (exit 1).
Keep stderr separate for backend warnings. On failure read `error.type`,
`message` and any nested policy `path` (zero-based child indices or wrapper keys).
Fix the offending field or install the missing extra before retrying.
Use trusted requests only. They can read local paths and allocate large arrays.

## Assemble a request

- `{"action":"discover"}` lists accepted field names per action, validator
  defaults, preset flags and groups. Reject unknown fields. Fetch one topic
  with `{"action":"guide","topic":"data"}` or one constructor with
  `{"action":"describe","name":"RandomAffine"}`. Built-ins include a
  compilable `template` to edit and submit as `policy`. Include a source on
  describe to adapt suggested shapes to the data. Without a source the default
  grid is synthetic 64×64. Replace placeholder geometry and empty child
  policies before use. Compilation does not guarantee input compatibility.
- Source means exactly one of `phantom` (mri, ct, xray, dbt, synthetic targets
  by default, disable with `demo_targets:false`) or `image` (path). Optional
  file inputs are `mask`, `resample_mask` for registered NIfTI grids and
  `channels` mapping names to paths. Use `inspect` with a source first.
- Policy means exactly one of `preset` with optional boolean `options`, or
  `policy` containing a node or the complete versioned document. Action
  `policy` compiles without a source and returns a summary and document.
  Optional `format` of json, yaml or python adds `export.text`.
- Draw means source plus policy and optional nonnegative `seed`, `epoch`,
  `index` (all default 0) and `sample_id` (default "studio"). The draw
  reseeds the policy. String and integer IDs differ. Preserve large JSON
  integers exactly with Python when handling replay records.
- `preview` takes a draw and returns PNG data URLs, trace, issues and an
  optional difference image. Check `error`. `gallery` adds `count` (1–24)
  and returns consecutive indices. Inspect each item's error and error count.
  Both accept `axis` (z/y/x for 3D, y/x for 2D), `position` and `mask_alpha`
  in [0,1], `channel`, and `window_mode` (input, auto, or manual with
  `window:[low,high]`). Keep these potentially large responses local.
- `stress` takes a draw and `draws` (1–500, default 50). Check `truncated`,
  `completed`, `exceptions`, `rejected`, `issues`, branch rates and timing.
  A time limit can stop the run early. A zero exception count alone is insufficient.
- `apply` takes a draw. `replay` takes the original source and `record` from
  apply. Check `verified` on replay. Both accept a new `output` path ending
  in .npz. Only passing draws create it. Read with `np.load(path, allow_pickle=False)`.
  Keys include image, spacing and, when present, mask, affine, keypoints,
  keypoint_labels, bboxes, bbox_labels and channel_NAME. Metadata is omitted.
- `inspect`, `apply`, `replay` and `stress` accept a `validator` object.
  Check `validation.passed` and `validation.issues` for individual results
  even on exit 0. The summary uses its own standard checks.
- `compare` consumes paths to held-out label arrays. See the training topic.

## Compile, run and verify

```python
import json
import subprocess
import sys


def request(action, **fields):
    process = subprocess.run(
        [sys.executable, "-m", "medaugmentx.cli", "agent", "-"],
        input=json.dumps(dict(action=action, **fields)),
        text=True,
        capture_output=True,
    )
    reply = json.loads(process.stdout)
    if not reply["ok"]:
        raise ValueError(reply["error"])
    return reply["result"]


source = {"phantom": "mri"}
document = request("policy", preset="mri")["policy"]
draw = dict(source, policy=document, seed=12, sample_id="sample-3")
audit = request("stress", **draw, draws=3)
assert audit["passed"] == audit["requested"], audit["issues"]
run = request("apply", **draw)
assert run["validation"]["passed"], run["validation"]
check = request("replay", **source, record=run["record"])
assert check["verified"] and check["summary"] == run["summary"]
print(document["policy_sha256"], run["record"]["output_sha256"])
```
