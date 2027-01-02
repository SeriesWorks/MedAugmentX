# Five minutes with a MedAugmentX agent

Start with an MRI phantom and finish with a reproducible, replay-verified
draw. This exercise uses no patient data and writes no scans or records.
The Python example runs the same steps locally without an AI subscription.

## 1. Install from this checkout

Use Python 3.10+ for MCP. From the repository root, activate a virtual
environment and install the checkout so the new `screen` action is available.

```sh
python -m pip install -e '.[mcp]'
python -m medaugmentx.cli agent
```

Look for `screen` in `result.actions`. For the Python example alone, the
smaller `.[agent]` extra works too. If discovery lacks `screen`, check
`python -c "import medaugmentx; print(medaugmentx.__file__)"` against this checkout.

## 2. Connect one client

Run the command for your client in that same environment. The helper prints
a snippet containing the absolute Python executable, including the virtual
environment path. Merge it into the indicated file in your target project.
Keep existing servers and keep machine-specific paths local.

| Client | Print the snippet | Project file |
| --- | --- | --- |
| [Codex](https://developers.openai.com/codex/mcp/) | `python examples/agent_config.py codex` | Add the TOML table to `.codex/config.toml` in a trusted project. |
| [Claude Code](https://code.claude.com/docs/en/mcp) | `python examples/agent_config.py claude` | Add the server under `mcpServers` in `.mcp.json`. |
| [Cursor](https://cursor.com/guides/coding-agent-mcp) | `python examples/agent_config.py cursor` | Add the server under `mcpServers` in `.cursor/mcp.json`. |

Start a new client session and review any server approval prompt. Ask the
agent to call `medaugmentx_discover` and confirm it lists `screen`. If the
server is missing, check the project scope, interpreter path and installation
of the MCP extra. Regenerate the snippet if you move your environment.
These configurations leave MCP file access disabled. Other tools available
to a client, such as its shell, have their own permissions.

## 3. Give your agent a goal

> Use only the MedAugmentX MCP tools. On MRI phantom a, test a 1×1 center
> crop first and Gaussian blur with sigma 0.5 second. Use seed 7 and two
> draws per candidate. Preflight the screen and report its draw budget.
> Screen both candidates, explain any rejection and use the selected policy
> unchanged in a one-sample batch with the same seed and ID. Stop if neither
> qualifies. Report the selected name, replay verification and output SHA-256.
> Keep everything in memory.

MCP tools omit the outer `action`. For `medaugmentx_validate`, the nested
`request` still needs `"action": "screen"`. The batch takes the returned
`selected_policy` as `policy`, with the original samples and seed.

## 4. Check the result

Run the [Python walkthrough](../examples/agent_quickstart.py) in the same
environment to check the agent's answer.

```sh
python examples/agent_quickstart.py
```

| Check | Expected observation |
| --- | --- |
| Preflight | Four screening draws, zero batch draws and zero replays at this stage. |
| Crop | Both draws rejected. The tiny crop loses labels and produces a constant image. |
| Blur | Both draws pass. The selected name is `blur`. |
| Batch | One verified output with sample ID `a`, seed 7, epoch 0 and index 0. |

Compare `output_sha256` with the agent's result. If it differs, compare
the policy hash, environment and draw settings. A successful request can
still contain rejected draws. Check `complete` and the item's `verified`
flag before using a batch. This is a structural demonstration. Training
benefit needs a separate evaluation.

## 5. Try a different objective

Change the seed in both runs and compare the draw settings. Gaussian blur
with fixed sigma can give identical outputs across seeds. To see a stochastic
draw, replace the blur with `GaussianNoise` using `std=0.01` in both runs.

Continue with the [agent workflow guide](AGENT_WORKFLOWS.md) for real data
permissions and paired comparisons, or [grade a plan](../benchmarks/README.md#agent-workflows)
against the synthetic tasks.
