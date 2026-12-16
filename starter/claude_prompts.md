# Claude Prompts Step by Step

Short copy-paste prompts to run the full Distil rollout workflow in Claude Desktop (or Claude Code) using the `distil-cli` skill.

**Claude session:** [`slides/claude-session.html`](../slides/claude-session.html)

## Step 0 — Check and update `distil-cli` skill and CLI

```text
is distil cli skill latest installed?
```

If an update is available:

```text
Yes, update both
```

## Step 1 — Pull the real backend and agent spec into a clean folder

Open Claude in a fresh empty folder, then paste:

```text
clone the starter folder from https://github.com/distil-labs/hello-world-voice here
```

> `starter/` holds the canonical `backend/` (`api_server.py`, `db.py`, `client_tools.py`) and `agent_spec.json`.

## Step 2 — Port the real backend into isolated mock `tools.py`

```text
see the backend folder and agent_spec.json. i want you to create tools.py using distil-cli skill that i can use in distil platform
```

> **Human gate:** Review the 4 Port Plan choices (`errors`, `lenient inputs`, dropped `audit_log` / SMS / auth side effects, and `current_date`) plus the parity test table, then click **Approve both**.

## Step 3 — Create the Dataset on the Distil platform and generate the test set

```text
Great. Now use the distil-cli skill to create the Dataset on the distil platform from agent_spec.json and this tools.py, and generate a small test set of 20 rollout scenarios. Show me the --dry-run price before submitting.
```

Optional add-on to import customer-authored evals too:

```text
Also import the customer scenarios from starter/customer_evals.json.
```

> **Human gate:** Approve the `--dry-run` price and inspect sample generated scenarios before submitting.

## Step 4 — Run baseline evaluations (teacher and base 4B student)

```text
Run rollout baseline evaluations on this test set for the teacher model and base Qwen3.5-4B so we have our target and starting score. Show me the --dry-run prices before submitting.
```

> **Human gate:** Approve the `--dry-run` evaluation cost preview.

## Step 5 — Generate synthetic training rollouts and train SFT

```text
Generate synthetic training rollouts on this Dataset and train Qwen3.5-4B with SFT. Start small and show me the --dry-run price for each job before submitting.
```

> **Human gate:** Approve the rollout generation and SFT training `--dry-run` cost previews.

## Step 6 — Evaluate the trained 4B student and compare before/after

```text
Run a rollout student evaluation on the trained Qwen3.5-4B model on the same test set, compare scores against base Qwen3.5-4B and the teacher, and show concrete before/after conversation examples.
```

## Step 7 — Deploy and test live in the receptionist app

```text
Show me the --dry-run price to deploy the trained Qwen3.5-4B model and attach an inference endpoint so I can test it live in the receptionist UI.
```

> **Human gate:** Approve deployment and endpoint creation, then add the endpoint details to `.demo.env` and run `./start_demo.sh` (or `python3 web_app.py`). For voice post-training follow-up runs, use the configs in `configs/` (`sft_voice_50usd.yaml`, `sft_voice.yaml`, `sft_train.yaml`, and `rl_voice48.yaml`).
