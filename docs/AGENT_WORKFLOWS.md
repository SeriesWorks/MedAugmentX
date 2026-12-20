# Agent workflows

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

## Portable skill

The checkout stores the skill at `medaugmentx/skills/medaugmentx/SKILL.md`.
To locate the same directory in an installed wheel, run

```sh
python -c "import medaugmentx, pathlib; print(pathlib.Path(medaugmentx.__file__).parent / 'skills' / 'medaugmentx')"
```

Point a skill-aware client at that directory or copy the entire directory
into its skills folder. Keep the references with the entry point. A client
without skill support can fetch the same instructions with the guide action.
