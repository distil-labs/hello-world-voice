# Automated Conversion vs. Human Effort

This note records an actual clean-room offline rehearsal converting Bistro Verbena's production-style SQLite + HTTP backend into a Distil rollout simulation package, so customer engineering teams can see what the `distil-cli` skill automates and where a human engineer still reviews or decides.

## Inputs and Outputs Measured

- **Starter inputs (`1,771` lines):**
  - [`backend/db.py`](../backend/db.py) (`1,074` lines) — SQLite WAL persistence (`settings`, `guests`, `reservations`, `audit_log`, `notification_outbox` tables), transactional locking, capacity checks, phone normalization/masking, and audit/SMS side effects.
  - [`backend/api_server.py`](../backend/api_server.py) (`263` lines) — `ThreadingHTTPServer` REST API (`GET /health`, `GET /v1/availability`, `GET /v1/reservations`, `POST /v1/reservations`, `PATCH /v1/reservations/<id>`, `GET /v1/audit`) with Bearer auth (`hmac.compare_digest`) and `X-Request-ID`.
  - [`backend/client_tools.py`](../backend/client_tools.py) (`246` lines) — synchronous `urllib.request` client wrappers mapping HTTP domain errors back to tool JSON and raising `BackendAPIError` on network/auth failures.
  - [`backend/__init__.py`](../backend/__init__.py) (`27` lines) — package exports.
  - [`starter/agent_spec.json`](agent_spec.json) (`161` lines) — agent instructions, 4 tool JSON schemas, and strict 0/1 judge rubric.
- **Generated simulation outputs (`928` lines in `181s` / ~3 min wall clock):**
  - `agent/tools.py` (`730` lines) — standalone standard-library module with `init_state(initial_state)` and synchronous `_state`-first tool functions, zero network or `sqlite3` imports.
  - `agent/job_description.json` (`161` lines) — `task_description`, tool schemas omitting `_state`, and `llm_as_a_judge_instructions`.
  - `agent/config.yaml` (`31` lines) — rollout evaluation, synthetic generation, judge, and SFT training config.
  - `agent/test_rollout_specs.jsonl` (`6` scenarios) — normal booking with allergy, hesitation before confirming, closed Monday + Tuesday recovery, 10-guest party split refusal, modification with forgotten ID + phone verification, and ambiguous lookup + `update_notes`.

## Verification Results on the Clean-Room First Pass

- **Independent parity & isolation audit (`scripts/verify_backend_parity.py`):** During the rehearsal audit, **41 / 41 checks passed** on the first generated `agent/tools.py` (since expanded to **69 checks**, adding empty-book lifecycle and live capacity checks, order-independent schema signature checks, plain-JSON `init_state` type and container validation, 8-hex confirmation ID checks, integral-float and oversized-string capacity checks, non-string guest-name/phone/notes and lone-surrogate rejection, wrong 10-digit phone mismatch verification, Unicode ambiguous-lookup checks, shared-seed isolation on both populated and empty books, and phone-extension parity cases alongside the extension regressions in `tests/test_demo_setup.py`), verifying:
  - Isolated offline execution inside `python3 -I` with `backend`, `sqlite3`, sockets, HTTP clients, and `BISTRO_*` credentials blocked (`ReservationAPIClient` raises `BackendAPIError` once the server stops while `agent/tools.py` succeeds) and zero SHA-256 change to the SQLite database files.
  - Per-conversation state isolation (`init_state` books never leak between parallel conversations).
  - Exact response parity across happy paths, policy errors (closed Monday, past date, outside hours, 9+ guests, invalid/bool/float party sizes), alternate date/time formats (`20260516`, `2026/05/16`, `7:30 p.m.`), phone masking/verification (`phone_unverifiable`, `phone_required`, `phone_mismatch`, 7-vs-10-digit guard, `+1` country-code matching), `ambiguous_lookup`, `duplicate_reservation` privacy, `slot_full` alternatives, and `init_state` validation errors.
- **Agent self-checks during the rehearsal:** AST/stdlib import check, JSON schema + `_state` signature check, `check_state` / `check_result` / `snapshot_globals` checks across all 6 generated scenarios, 49 side-by-side calls against `ReservationDatabase`, and `scripts/replay_setup.sh --capture` diff generation (`PyYAML` was absent from local `python3`, so YAML parsing was checked with `ruby -ryaml`).

## Division of Labor: Automated vs. Human Review

| Step | Handled by `distil-cli` Coding Agent | Reviewed / Decided by Human Engineer |
| --- | --- | --- |
| **Backend → Mock translation** | Reads `backend/*.py` and `agent_spec.json`; extracts business logic into pure-Python `init_state` + `_state` tools in ~3 min. | Reviews subtle edge-case alignment (e.g., asymmetric 7-vs-10-digit check on modify vs. lookup and `ext.` suffix handling) via `scripts/verify_backend_parity.py`. |
| **Side-effect scoping** | Drops `sqlite3`, HTTP transport, Bearer auth, `audit_log` inserts, and `notification_outbox` SMS rows from `tools.py`. | Confirms those side effects are non-essential for conversational policy training and checks that privacy guards (`phone_masked`) stay intact. |
| **Rollout config & budget** | Writes a valid `agent/config.yaml` (`Qwen3.5-4B`, `zai.glm-5.3-low-thinking`, `train_generation_target: 32`, `max_total_turns: 24`). | Tunes cost and teacher choices before running `--dry-run` (for example, keeping `train_generation_target: 8` + verified `agent/train.jsonl` seeds for the ~$40 SFT pass). |
| **Evaluation scenarios** | Drafts 6 starter scenarios with `###STOP###` instructions and per-scenario `criteria`. | Supplies domain edge-case coverage (`20` held-out scenarios in the committed `agent/` or customer cases via `customer_evals.json`), and signs off on `llm_as_a_judge_instructions`. |
| **Platform submission** | Stages offline files only (`distil dataset create` / `--dry-run` never auto-submitted). | Inspects `--dry-run` pricing preview and approves dataset upload, teacher selection, training, and deployment. |

## Reproduce Locally

```bash
# 1. Watch the real SQLite + HTTP REST backend vs. the offline mock
python3 scripts/demo_real_backend.py

# 2. Check behavioral parity & state isolation across 69 cases
python3 scripts/verify_backend_parity.py --tools agent/tools.py

# 3. Stage a clean starter copy (agent_spec.json + backend/ + PROMPT.md)
scripts/replay_setup.sh /tmp/receptionist-setup-demo
cd /tmp/receptionist-setup-demo
```
