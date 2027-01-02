# Agent workflows

New to the tools? [Connect Codex, Claude Code or Cursor](AGENT_QUICKSTART.md)
and verify your first MRI phantom draw in five minutes.

Install with `python -m pip install medaugmentx` or use `python -m pip install -e .`
from a checkout. Run `medaugmentx agent` for the live inventory. Any agent
with a shell can use this interface. No service, model credentials or browser
are required. Use `python -m medaugmentx.cli` in place of `medaugmentx` to
select a specific Python environment.

## First run

```sh
medaugmentx agent
echo '{"action":"describe","name":"RandomAffine"}' | medaugmentx agent -
echo '{"action":"inspect","phantom":"mri"}' | medaugmentx agent -
echo '{"action":"stress","phantom":"mri","preset":"mri","seed":12,"draws":3}' | medaugmentx agent -
echo '{"action":"apply","phantom":"mri","preset":"mri","seed":12}' | medaugmentx agent -
```

Save a request object in a file to run `medaugmentx agent request.json`.
The process returns one JSON response on stdout. Protocol version 1 uses
`ok: true` and `result` for execution success (exit 0), or `ok: false` and
`error` for failures (exit 1). Check `result.validation.passed` on individual
draws. For stress tests compare `passed` to `requested`, review issues and
check that the intended branches ran. Preview and gallery report draw errors
inside the result.

For exact replay send a new request with `action` set to `replay`, the same
source and `record` set to the complete `result.record` from apply. To save
arrays, include a fresh local `output` path ending in .npz on apply or replay.
Existing files are protected. Use Python for NIfTI export.

## Choose a workflow

Retrieve the complete runnable replay example and field reference with

```sh
echo '{"action":"guide","topic":"requests"}' | medaugmentx agent -
```

Replace the topic to fetch just the guidance needed for a task.

| Topic | Use it for | Related guide |
| --- | --- | --- |
| automation | Connect MCP, preflight a request, run batches and refine policies | [Research guide](RESEARCH_GUIDE.md) |
| start | Route a task and check assumptions | [Examples](../examples/README.md) |
| requests | Build JSON requests, interpret failures and verify records | [Research guide](RESEARCH_GUIDE.md) |
| data | Load files, preserve patient grids, transform targets and channels | [API recipes](API_EXAMPLES.md) |
| policies | Choose transforms, inspect cards, test guards, preview, export and extend | [Policy Studio](STUDIO.md) |
| training | Seed workers, integrate frameworks and compare holdout predictions | [Benchmarks](../benchmarks/README.md) |

Use the Python recipes for in-memory datasets, model training, framework
objects and custom code. JSON policies resolve registered constructors.
Treat request files as trusted local jobs. Paths, error messages, rendered
pixels, histogram parameters, records and archives may be sensitive.
Run real-data jobs inside the approved data environment.

## Review candidates before generating outputs

With the agent extra installed from this checkout, use `screen` to inspect all
qualifying candidates. Use `workflow` to run the first eligible one immediately.
Both accept `candidate_order` to set priority and break ties in validation gain.

```python
from medaugmentx.agent import run_request

def run(job):
    reply = run_request(job)
    if not reply["ok"]:
        raise ValueError(reply["error"])
    return reply["result"]

settings = {"samples": [{"id": "a", "phantom": "mri"}], "seed": 7}
job = {
    "action": "screen", **settings, "draws": 2,
    "candidates": {
        "noise": {"policy": {"name": "GaussianNoise", "params": {"std": 0.01}}},
        "blur": {"policy": {"name": "GaussianBlur", "params": {"sigma": 0.5}}},
    },
    "candidate_order": ["blur", "noise"],
}
print(run({"action": "validate", "request": job})["plan"])
review = run(job)
for row in review["rounds"]:
    print(row["name"], row["eligible"], row.get("totals", row.get("reason")))
if review["complete"]:
    batch = run({"action": "batch", **settings, "policy": review["selected_policy"]})
    print(review["selected"], batch["complete"])
else:
    print(review["reason"])
```

Screening reads inputs and runs stress tests. It rejects `output_dir` and
does no replay. The separate batch above verifies one draw per sample in
memory. Add an unused `output_dir` to that batch to persist verified draws.

## MCP, validation and dataset jobs

Install from a checkout with `python -m pip install -e '.[mcp]'` on Python
3.10+ for all tools, or use the lighter `.[agent]` extra for dataset jobs
without MCP. Keep the original minimal install for individual CLI actions.
For an MCP client supporting an mcpServers configuration, use

```json
{"mcpServers":{"medaugmentx":{"command":"/absolute/path/to/medaugmentx","args":["mcp"]}}}
```

Use the executable in the installed environment. The server communicates on
stdio. With no flags, file access is disabled. To opt in, append `--root` and
a trusted directory to args. Tools use paths relative to that root. Append
`--allow-write` only for jobs that should create files. Keep other files out
of the root and connect only clients authorized to receive the images.

```sh
echo '{"action":"schema","target":"workflow"}' | medaugmentx agent -
echo '{"action":"validate","request":{"action":"apply","preset":"ct","phantom":"ct"}}' | medaugmentx agent -
echo '{"action":"batch","samples":[{"id":"a","phantom":"mri"},{"id":"b","phantom":"mri"}],"preset":"mri","seed":12}' | medaugmentx agent -
echo '{"action":"workflow","samples":[{"id":"c","phantom":"ct"}],"draws":3,"seed":7}' | medaugmentx agent -
echo '{"action":"guide","topic":"automation"}' | medaugmentx agent -
```

For MCP, use the corresponding tool such as `medaugmentx_batch` and omit
the outer action. In Python, `medaugmentx.agent.run_request(request)` returns
the same response envelope. Validate nested policies with the validate action
before a large job. Success of a dataset job requires `result.complete`.
Use a fresh output_dir for verified archives, replay records and a manifest.
The automation guide covers retries, failed screening, and optional paired
evaluation using supplied validation predictions. The [agent benchmark](../benchmarks/README.md)
grades submitted plans on synthetic inputs.

Run `python examples/agent_workflow.py` from an installed checkout for a
complete synthetic experiment. It trains a baseline and two augmentation
policies, ranks their predictions on validation patients, verifies the selected
batch, and scores all frozen models on separate test patients. If neither
candidate improves validation Dice, the example keeps the unaugmented baseline.

## Portable skill

The checkout stores the skill at `medaugmentx/skills/medaugmentx/SKILL.md`.
To locate the same directory in an installed wheel, run

```sh
python -c "import medaugmentx, pathlib; print(pathlib.Path(medaugmentx.__file__).parent / 'skills' / 'medaugmentx')"
```

Point a skill-aware client at that directory or copy the entire directory
into its skills folder. Keep the references with the entry point. A client
without skill support can fetch the same instructions with the guide action.
