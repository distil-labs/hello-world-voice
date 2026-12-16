# Setup and evaluation rehearsal

This directory pairs the production-style SQLite + HTTP REST backend ([`starter/backend/`](backend/)) with [`starter/agent_spec.json`](agent_spec.json) so you can demonstrate converting a real stateful service into Distil's isolated rollout format and inspect the human effort involved ([`HUMAN_EFFORT.md`](HUMAN_EFFORT.md)).

To rehearse the conversion in an empty scratch directory:

```sh
REPO_ROOT="$PWD"
scripts/replay_setup.sh /absolute/path/to/private/receptionist-setup
cd /absolute/path/to/private/receptionist-setup
codex exec --skip-git-repo-check "$(cat PROMPT.md)"
cd "$REPO_ROOT"
python3 scripts/verify_backend_parity.py --tools /absolute/path/to/private/receptionist-setup/agent/tools.py
scripts/replay_setup.sh --capture /absolute/path/to/private/receptionist-setup
scripts/replay_setup.sh --walkthrough /absolute/path/to/private/receptionist-setup
```

After reviewing the generated artifacts, run `scripts/verify_backend_parity.py --tools ...` to test parity and state isolation against the live HTTP + SQLite backend, then run `--capture` to record `conversion.diff`. To show a previously captured conversion, run `scripts/replay_setup.sh --walkthrough /absolute/path/to/recorded-rehearsal` from the repository root. This labels the output as recorded and displays the starter files, prompt, generated files, and conversion diff.

The prompt invokes the installed `distil-cli` skill and asks for draft tools (`init_state` + `_state`, omitting SQLite, HTTP, Bearer auth, `audit_log`, and `notification_outbox` SMS side effects), job description, config, and example rollout specs. Review them before using them; see [`HUMAN_EFFORT.md`](HUMAN_EFFORT.md) for measured timings and review checkpoints from a clean conversion.

For customer-authored cases, edit `customer_evals.json`: `user_goal` describes the simulated guest, `initial_state` provides actual tool data, `criteria` contains scenario-specific checks, and `rubric` is the shared judge instruction. Convert into a new empty directory:

```sh
python3 scripts/import_customer_evals.py starter/customer_evals.json agent/job_description.json /absolute/path/to/private/customer-evals
```

Review the resulting `test_rollout_specs.jsonl` and `job_description.json` together. The rubric replaces the existing judge instructions in the output copy, so merge any existing requirements into the customer rubric before importing. Confirm each initial state works with `init_state` and that the scenario and criteria faithfully represent the customer before uploading. The import itself makes no platform calls.

For the generated rehearsal, validate platform acceptance with a free dataset upload and a pricing preview (using the returned dataset ID):

```sh
distil dataset create --data /absolute/path/to/private/receptionist-setup/agent
distil teacher-evaluation create-from-dataset "$SETUP_DS" --evaluation-type rollouts --dry-run
```

The dry run previews a price; it does not play or grade the draft scenarios. Do not start a paid evaluation or training job as part of this setup walkthrough.

To validate the customer import instead, assemble a complete scratch agent from the matching tools/config and the reviewed customer files, then upload that directory:

```sh
cp -R agent /absolute/path/to/private/customer-agent
cp /absolute/path/to/private/customer-evals/job_description.json /absolute/path/to/private/customer-agent/
cp /absolute/path/to/private/customer-evals/test_rollout_specs.jsonl /absolute/path/to/private/customer-agent/
distil dataset create --data /absolute/path/to/private/customer-agent
```

This upload includes the customer scenarios and rubric. The rehearsal upload above is a separate dataset.
