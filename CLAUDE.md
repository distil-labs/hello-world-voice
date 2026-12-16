# CLAUDE.md · Hello World Voice (Bistro Verbena)

Quick orientation for running the walkthrough slides, local chat UIs, real-backend conversion tools, and live voice agent.

## Top-level structure

1. **`starter/`** — Production starting point (clean input to `distil-cli`, zero Distil files):
   - `starter/backend/` — Authenticated HTTP REST + 5-table SQLite WAL backend (`db.py`, `api_server.py`, `client_tools.py`). Root `backend` is a symlink here.
   - `starter/agent_spec.json` — Agent system prompt, 4 tool schemas, strict 0/1 judge rubric.
   - `starter/claude_prompts.md` — Copy-paste step-by-step prompts to run the workflow live with `distil-cli`.
   - `starter/customer_evals.json`, `starter/PROMPT.md`, `starter/HUMAN_EFFORT.md`, `starter/demo.env.example`.
2. **`slides/`** — Complete 7-slide standalone HTML walkthrough (zero build tools required):
   - Start at `slides/index.html` (or `slides/slide-01-real-agent-big-db.html`), then step with `←` / `→` (`1` Real agent → `2` Mock tools → `3` Evals → `4` Generate & train → `5` Results → `6` Live compare → `7` Live voice). Click any screenshot to zoom (`Esc` closes).
   - `slides/claude-session.html` — Full self-contained replay of the recorded Claude Code session.
   - `slides/report.html` — Detailed strict-pass snapshot and trace summaries.
3. **Live UIs & voice runner (repo root + `web/`)** — All sharing `agent/tools.py`:
   - `voice_ui.py` (`http://127.0.0.1:8767/`, serves `web/voice.html`) — Single-page 3-way live voice compare UI (talk via browser mic to **Qwen3.5-4B Base**, **GPT-6 Luna**, and **Trained Qwen3.5-4B** with LLM TTFT, E2E latency, TTS TTFB, model names, and live voice transcripts).
   - `heavy_db_app.py` (`http://127.0.0.1:8768/`, serves `web/heavy_db.html`) — GPT-6 Luna talking over Bearer HTTP to the 5-table SQLite WAL DB (`reservations`, `audit_log`, `notification_outbox`, `guests`, `settings`).
   - `web_app.py` (`http://127.0.0.1:8766/` and `/compare`, serves `web/index.html` and `web/compare.html`) — Classic single-model chat (`/`) and 3-way side-by-side comparison (`/compare`: **Trained Qwen3.5 4B**, **Luna**, **Qwen3.5 4B Base**) with independent reservation books and per-answer latency.
   - `livekit_agent.py` — LiveKit Agents runner (`RECEPTIONIST_VOICE=1 python3 livekit_agent.py dev` / `console` with Gradium EU STT/TTS + `ai-coustics` `QUAIL_VF_S`, or `python3 livekit_agent.py console --text`).
4. **`configs/`** — Free vs. Full Distil training tracks:
   - Free (`< $50` Distil signup credit): `configs/sft_voice_50usd.yaml` (`target=10`) + `configs/sft_train.yaml` + `configs/rl_voice48.yaml`.
   - Full verified (`~$69`, verified `8/10` / `16/20` pooled Voice-ASR parity): `configs/sft_voice.yaml` (`target=16`) + `configs/sft_train.yaml` + `configs/rl_voice48.yaml`.
5. **`agent/`**, **`scripts/`**, **`tests/`**:
   - `agent/` — `tools.py`, `job_description.json`, `config.yaml`, `train.jsonl` (12 dialogues), `test_rollout_specs.jsonl` (30 specs: 20 text + 10 voice-ASR), `train_rollout_specs.jsonl` (76 specs).
   - `scripts/` — `demo_real_backend.py`, `verify_backend_parity.py`, `build_voice_specs.py`, `build_rl_voice48.py`, `prep_demo.sh`, `probe_demo.py`, `import_customer_evals.py`, `replay_setup.sh`.
   - `tests/` — Unittest suite covering tools, backend parity, heavy-DB UI, web/compare UIs, voice agent, and spec builders.

## Launch the demo

1. Create `.venv` and install dependencies (`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`; add `-r requirements-voice.txt` for live voice) and configure `.demo.env` (from `starter/demo.env.example`).
2. Optional preflight check against Distil endpoints:
   ```bash
   bash scripts/prep_demo.sh
   ```
3. Launch both UI servers and open the slides + browser tabs (`--no-open` skips opening browser tabs; `--stop` stops background servers):
   ```bash
   ./start_demo.sh
   ```
4. For live 3-way voice compare in your browser (with `.demo.env` and `~/.config/voice-demo.env` loaded):
   ```bash
   python3 voice_ui.py
   # or single-agent LiveKit Playground worker: RECEPTIONIST_VOICE=1 python3 livekit_agent.py dev
   ```

## Tests & parity checks

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/verify_backend_parity.py
.venv/bin/python scripts/demo_real_backend.py
```

## Guardrails

- **Never submit paid Distil jobs (`dataset rollout-simulation-*`, `slm create-from-dataset`, evals, deployments) during a live demo unless explicitly asked.**
- **Never commit or print secrets** from `.demo.env` or `.demo-secrets/`.
