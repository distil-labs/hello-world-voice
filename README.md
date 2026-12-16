# Train a Custom 4B Voice Receptionist with Distil Labs + LiveKit

Voice teams usually trade quality against latency: large cloud models add response latency that degrades user experience and causes interruption issues, while small base models break down when conversations go off script, miss tool workflows, or stumble on live speech-to-text transcripts (such as spoken-word phone numbers and misheard names).

Voice post-training (SFT + Rollout RL) with the [**Distil CLI skill**](https://github.com/distil-labs/distil-cli-skill) takes **Qwen3.5-4B** from **30% to 80%** on held-out voice-ASR calls — matching **GPT-6 Luna (80%)** — while keeping P95 time-to-first-token **under 600ms** up to **~75 concurrent voice calls** on a single RTX PRO 6000 GPU.

It runs end-to-end on **Gradium EU STT/TTS**, **ai-coustics** (`QUAIL_VF_S`) noise cancellation, and **LiveKit Cloud** — built for **Voice Mitte 2.0** (Berlin, Dec 16, 2026; co-hosted by Distil Labs, Parloa, and ai-coustics). Starting from an authenticated SQLite WAL + HTTP REST backend ([`starter/backend/`](starter/backend/db.py)) with an audit log and SMS outbox, the agent's tools are ported into standalone pure-Python `_state` functions in [`agent/tools.py`](agent/tools.py) shared verbatim by Distil's rollout simulator, [LiveKit voice](livekit_agent.py), and the local web UIs ([`web_app.py`](web_app.py), [`voice_ui.py`](voice_ui.py)).

![Side-by-side live voice comparison: GPT-6 Luna vs Qwen3.5-4B Voice SFT+RL](assets/voice-compare.jpg)
*Side-by-side live voice UI (Gradium EU STT/TTS + ai-coustics + LiveKit): trained Qwen3.5-4B Voice SFT+RL vs. GPT-6 Luna with live tool calls and booking confirmation.*

---

## Results

### Accuracy

| Model | Overall | Text (20 / 40) | Voice-ASR (10 / 20) |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B — base | 60.0% (18/30) | 75.0% (15/20) | 30.0% (3/10) |
| Qwen3.5-4B — text-only SFT | 63.3% (19/30) | 65.0% (13/20) | 60.0% (6/10) |
| Qwen3.5-4B — Voice SFT (2× pooled) | 78.3% (47/60) | 82.5% (33/40) | 70.0% (14/20) |
| **Qwen3.5-4B — Voice SFT + 48-spec RL (2× pooled)** | **81.7% (49/60)** | **82.5% (33/40)** | **80.0% (16/20)** |
| GPT-6 Luna (cloud reference) | 83.3% (25/30) | 85.0% (17/20) | 80.0% (8/10) |

**Pass rate:** percentage of 30 held-out multi-turn scenarios ([`agent/test_rollout_specs.jsonl`](agent/test_rollout_specs.jsonl): 20 text + 10 voice-ASR; 2× pooled for Voice SFT and RL) where every tool call, spoken-digit/name repair, confirmation readback, and policy rule held (strict 0/1 pass/fail graded by `zai.glm-5.3-low-thinking`).

### Latency

| Model | RPS | ≈ Voice Calls | TTFT (P95) | T10 (P95) | Full Reply (P95) |
| --- | ---: | :---: | ---: | ---: | ---: |
| **Qwen3.5-4B — Distil 4B** | **5** | **~25** | **450ms** | **670ms** | **1,600ms** |
| **Qwen3.5-4B — Distil 4B** | **15** | **~75** | **550ms** | **970ms** | **2,400ms** |
| GPT-6 Luna | 1 | — | 1,070ms | 1,220ms | 1,390ms |

Single-call streaming P95 on 1 dedicated RTX PRO 6000 GPU on the same 4-tool Bistro Verbena prompt (`90` streaming requests at `1 RPS` for GPT-6 Luna, `reasoning_effort="none"`, `95.7%` prompt cache hit), paired with `164–185ms` Gradium EU TTS TTFB.

---

## Choose Your Track & Quickstart

You can run the live voice harness immediately with local Ollama ($0), or train and deploy your own voice-adapted `Qwen3.5-4B` using either track:

| Track | Config | Distil Credit | Target |
| --- | --- | ---: | --- |
| **Free track (< $50, $0 out of pocket, no card)** | [`configs/sft_voice_50usd.yaml`](configs/sft_voice_50usd.yaml) | ~$47 incl. deploy (~$42 train+eval) | Fits inside Distil's **$50 free signup credit** (30 days, no card; 10 synthetic voice dialogues) |
| **Full verified track** | [`configs/sft_voice.yaml`](configs/sft_voice.yaml) | ~$69 incl. deploy (~$64 train+eval) | Reproduces our verified 80% (16/20 pooled) Voice-ASR parity run (16 synthetic voice dialogues) |

1. **Install the Distil CLI, sign up (no card, $50 free credit), and install the coding-agent skill:**

   ```bash
   curl -fsSL https://cli-assets.distillabs.ai/install.sh | sh
   distil signup      # or: distil auth
   distil skill install
   ```

2. **Open Claude Code, Codex, or Cursor in this repo and paste:**

   ```text
   Load the distil-cli skill and walk me through this repo end to end: verify agent/tools.py parity against starter/backend/, run voice SFT + 48-spec RL (use configs/sft_voice_50usd.yaml for the <$50 free-credit track or configs/sft_voice.yaml for the full 16-dialogue run), evaluate on the 30-case benchmark, deploy, and test the live endpoint in livekit_agent.py and voice_ui.py.
   ```

---

## Walkthrough, Slides & Tool Conversion

- **7-slide HTML walkthrough ([`slides/index.html`](slides/index.html)):** Open directly in any browser and step with `←` / `→`:
  1. [`Slide 1 · Real agent + heavy DB`](slides/slide-01-real-agent-big-db.html) (live SQLite/HTTP chat on `:8768/`)
  2. [`Slide 2 · Port backend → mock tools`](slides/slide-02-mock-tools.html) ([Claude session](slides/claude-session.html#turn-1))
  3. [`Slide 3 · Evals`](slides/slide-03-evals.html) ([Claude session](slides/claude-session.html#turn-3))
  4. [`Slide 4 · Generate & train`](slides/slide-04-generate-and-train.html) ([Claude session](slides/claude-session.html#turn-4))
  5. [`Slide 5 · Results`](slides/slide-05-evals-and-headroom.html) ([full report](slides/report.html))
  6. [`Slide 6 · 3-way & classic live chat`](slides/slide-06-live-compare.html) (`:8766/compare` and `:8766/`)
  7. [`Slide 7 · Live voice post-training`](slides/slide-07-voice-post-training.html) (Gradium EU + ai-coustics + LiveKit)
- **Converting real backend tools → offline mocks:** [`starter/backend/`](starter/backend/db.py) implements a 5-table SQLite WAL + Bearer HTTP REST API (`reservations`, `guests`, `settings`, `audit_log`, `notification_outbox` SMS queue) that gets ported into standalone pure-Python [`agent/tools.py`](agent/tools.py). Verify isolation and behavioral parity offline with `python3 scripts/demo_real_backend.py` and `python3 scripts/verify_backend_parity.py`. See the recorded Claude build log ([`slides/claude-session.html`](slides/claude-session.html)), copy-paste prompts ([`starter/claude_prompts.md`](starter/claude_prompts.md)), and [`starter/HUMAN_EFFORT.md`](starter/HUMAN_EFFORT.md).
- **Launch all local text UIs + slides (`./start_demo.sh`):** Opens the slides + production Heavy-DB chat (`http://127.0.0.1:8768/`, real SQLite/HTTP backend flow) + 3-way side-by-side compare chat (`http://127.0.0.1:8766/compare`) alongside the classic single-model chat (`http://127.0.0.1:8766/`). Stop background servers with `./start_demo.sh --stop`.

---

## What You Need (Accounts & API Keys — All Have Free Tiers)

| Component | Free tier (no credit card) | Where to sign up | Credentials / setup |
| --- | --- | --- | --- |
| Python 3.11+ | Free | — | Local virtual environment (`python3 -m venv .venv`) |
| LiveKit Cloud | Build plan ($0, no card): 1,000 agent session min/mo + 5,000 WebRTC min/mo | [cloud.livekit.io](https://cloud.livekit.io) | Create a project and copy `LIVEKIT_URL` (`wss://<project>.livekit.cloud`), `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` |
| Gradium | Free tier ($0, no card): monthly free credits in Gradium Studio | [gradium.ai](https://gradium.ai) ([docs](https://docs.gradium.ai)) | Sign in and create `GRADIUM_API_KEY` |
| ai-coustics | Included via LiveKit Cloud ($0, no extra signup) | [ai-coustics.com](https://ai-coustics.com) | No API key needed on LiveKit Cloud (`livekit-plugins-ai-coustics` authenticates via LiveKit Cloud; set `AI_COUSTICS_API_KEY` only if self-hosting, or `RECEPTIONIST_NOISE_CANCELLATION=0` to disable) |
| Distil Labs | $50 free signup credits (no card, 30 days) — covers the Free track (~$47) | [app.distillabs.ai](https://app.distillabs.ai) | Run `distil signup` (or `distil auth`) and `distil api-keys create <name>`. Optional if testing locally with Ollama or vLLM. |

---

## Run the Live Voice Demo

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-voice.txt
```

*(Text-only console and local web UIs only need `pip install -r requirements.txt`.)*

### 2. Configure credentials outside git

Save your keys in a private file outside the repo (for example `~/.config/voice-demo.env`, `chmod 600`):

```bash
# Voice stack (LiveKit Cloud + Gradium — free tiers work out of the box)
LIVEKIT_URL=wss://<your-project>.livekit.cloud
LIVEKIT_API_KEY=<your-livekit-api-key>
LIVEKIT_API_SECRET=<your-livekit-api-secret>
GRADIUM_API_KEY=<your-gradium-api-key>

# Option 1 — Local Ollama ($0, test base Qwen3.5-4B before training)
RECEPTIONIST_BASE_URL=http://127.0.0.1:11434/v1
RECEPTIONIST_API_KEY=ollama
RECEPTIONIST_MODEL=qwen3.5:4b
RECEPTIONIST_MODEL_ROLE=student

# Option 2 — Deployed Distil endpoint (after training; swap in your endpoint + key)
# RECEPTIONIST_BASE_URL=https://inference.distillabs.ai/v1
# RECEPTIONIST_API_KEY=<your-distil-api-key>
# RECEPTIONIST_MODEL=<your-unique-endpoint-name>
# RECEPTIONIST_MODEL_ROLE=student
```

### 3. Start the voice agent or side-by-side voice UI

```bash
set -a && source ~/.config/voice-demo.env && set +a

# Option A — LiveKit Cloud + Agents Playground (recommended)
RECEPTIONIST_VOICE=1 python3 livekit_agent.py dev
# Open https://cloud.livekit.io -> Agents Playground and talk.

# Option B — Side-by-side 3-lane browser voice comparison UI
python3 voice_ui.py

# Option C — Local laptop microphone
RECEPTIONIST_VOICE=1 python3 livekit_agent.py console

# Option D — Text-only terminal (no LiveKit or Gradium keys needed)
python3 livekit_agent.py console --text
```

See [VOICE_DEMO.md](VOICE_DEMO.md) for Gradium VAD/voice settings (`GRADIUM_VAD_BUCKET`, `GRADIUM_VAD_THRESHOLD`, `GRADIUM_VOICE_ID`), `ai-coustics` model choices (`QUAIL_VF_S`, `QUAIL_VF_L`, `QUAIL_L`), tool fillers (`RECEPTIONIST_VOICE_FILLERS`), and side-by-side preset switching (`RECEPTIONIST_PRESET=small|baseline`).

---

## Why Voice Post-Training Matters

Plugging a text-trained `Qwen3.5-4B` SFT checkpoint (`85%` on typed text) directly into live Gradium STT exposed a sharp **text-SFT → voice-ASR distribution shift** even on happy-path bookings:

- Gradium transcribes phone numbers as lowercase spoken English words (`"one two three four five six seven"`, `"one to three four five six seven"`).
- The text-only 4B model parsed `"seven"` as **party size = 7**, leaked `"***-0142"`, and hallucinated US-formatted numbers (`1-345-6789`, `1-312-345-6789`) even after two explicit caller corrections.
- ASR proper-noun errors (`"Lev"` → `"Leaf"` / `"I left"`) triggered hallucinated fallback names (`"Alex"`).

Voice-ASR SFT (with clean-text replay anchors) plus 48-spec Rollout RL with a strict 4-tier anti-leniency rubric lifts `Qwen3.5-4B` from `30%` (base) / `60%` (text-only SFT) to **`80%` (16/20 pooled)** on held-out voice-ASR calls.

### Follow-on Real Gradium STT Sweep & Voice-Artifact SFT

Testing directly against **Gradium EU STT** (`12` isolated STT streams + `5` LiveKit `AgentSession` traces, `792` Gradium credits, `0` TTS) surfaced additional live STT/VAD failure modes beyond synthetic text typos:

- **VAD mid-number splits:** a `1.8 s` caller pause splits a 7-digit phone number (`"six seven eight | oh two six four"`) across separate turns or triggers mid-utterance barge-ins.
- **Spelled-out name drops:** explicit letter-by-letter spelling (`"Z-I-N-N-I-A"`) read back with a missing letter (`"Zinia"`).
- **ASR homophones & mishearings:** `"three"` → `"free"`, `"Book"` → `"look"`, `"sesame allergy"` → `"serious familiar"`.

Follow-on training on real + simulated voice-artifact trajectories improved held-out accuracy further, while highlighting the need to evaluate both multi-turn benchmarks and live harness stress suites together:

- **Voice-Artifact SFT (`50` voice-artifact dialogues + `12` clean-text anchors):** lifted held-out 2× pooled accuracy to **`90.0%` (`54/60`: `37/40` Text, `17/20` Voice-ASR)** and scored **`9/10`** on a 10-case LiveKit text-mode stress suite (`7/7` original interruption/micro-turn cases + `2/3` new Gradium STT quirk cases).
- **Clarification-Weighted Voice-Artifact SFT (`5×` post-phone clarification weighting):** reached **`93.3%` (`56/60`: `37/40` Text, `19/20` = `95.0%` Voice-ASR, `0` deterministic safety flags)** on the held-out benchmark, but regressed on the 3 new LiveKit STT stress cases (`7/10` overall).

### Eliminating Dead Air on Tool Calls (Prompting Ceiling vs. Fine-Tuning)

1. **Why pre-tool spoken preambles matter:** Every turn that invokes a tool should also emit a short **2–5 word spoken line** in `content` alongside `tool_calls` (e.g., `"Let me check availability."`, `"Let me book that now."`) so TTS begins speaking immediately on LLM time-to-first-token while the tool executes, instead of leaving dead air on the phone. Under a strict voice check (`score = 0/1`), any silent tool call (`content: ""` alongside `tool_calls`) fails the conversation (`<score>0</score>`).
2. **The prompting ceiling on GPT-6 Luna:** Even when explicitly required by the system prompt, frontier models obey inconsistently:
   - In `voice_05_homophone_party_and_time`, **GPT-6 Luna** spoke before its first tool call (`"Let me check availability."` + `check_availability`), then forgot two turns later and invoked `create_reservation` silently — leaving dead air on the line.
   - Across the 30-scenario eval, **GPT-6 Luna went silent on `9/59` (`15.3%`) tool turns** across **`8/24` (`33.3%`) tool conversations**, and **`7` of those failed `<score>0</score>`**.
3. **Why post-training fixes it:** SFT-training `Qwen3.5-4B` directly on tool turns that pair a 2–5 word spoken phrase with `tool_calls` bakes the behavior into model weights instead of relying on prompt compliance — hitting **`100%` pre-tool preamble compliance (`108/108` tool turns across 2× 30-scenario evals)** vs. GPT-6 Luna's `84.7%` (`50/59`), **`88.3%` (`53/60`: `90.0%` Text, `85.0%` Voice-ASR)** overall accuracy, and **`0` critical privacy/policy violations**, with `0` unwanted preambles on non-tool turns and no hardcoded filler strings in application code.

#### Measured 3-Way Acoustic WAV Latency (24 kHz, `RECEPTIONIST_VOICE_FILLERS=0`)

Caller speech offset to rendered agent audio on the same 4-turn Bistro Verbena booking call:

| Turn | GPT-6 Luna (no filler) | 4B Voice SFT+RL (no filler) | 4B Pre-Tool Preamble SFT (TTFA) | 4B Pre-Tool Preamble SFT (Real Answer) |
| --- | ---: | ---: | ---: | ---: |
| Turn 1 (Closed Monday, no tool) | 7,588 ms | 3,120 ms | **3,197 ms** | 3,197 ms |
| Turn 2 (`check_availability`) | 11,105 ms | 3,119 ms | **2,511 ms** (`-608 ms` vs 4B) | 5,363 ms |
| Turn 3 (`check_availability`) | 7,461 ms | 2,518 ms | **2,427 ms** (`-91 ms` vs 4B) | 7,000 ms |
| Turn 4 (`create_reservation`) | 4,470 ms | 3,866 ms | **2,702 ms** (`-1,164 ms` vs 4B) | 5,318 ms |

Trained pre-tool preambles cut **time-to-first-audio (TTFA)** by **`91–1,164 ms`** vs. 4B without fillers (and **`1.8–8.6 s`** vs. GPT-6 Luna), though stock LiveKit + Gradium TTS pipelines hold back EOS until tool JSON completes and default `text_transforms` buffer trailing punctuation — requiring disabling default text transforms and flushing each pre-tool sentence on its own synth stream. With per-sentence flushing, the `~1 s` preamble plus flush silence currently adds `1.45–4.48 s` to the **substantive answer** compared to 4B without fillers, making pre-tool preambles most valuable when real backend tool calls take hundreds of milliseconds or seconds rather than sub-millisecond mocks.

---

## What the Receptionist Does

**Bistro Verbena** is a dinner receptionist built with [4 Python tools](agent/tools.py) and [clear rules](agent/job_description.json):

- **4 Tools:** `check_availability`, `create_reservation`, `lookup_reservation`, and `modify_reservation` (reschedule, update notes, or cancel).
- **Rules:**
  - Open **Tue–Sun 17:00–22:00** with last seating at `21:00`, **closed Mondays**, and no past dates before **Tuesday, `2026-05-12`**.
  - Max **8 guests** per booking — refer **9+** guests to `events@bistroverbena.example` and never split across two tables.
  - Always check availability first, read back exact booking details (including spoken phone digits without zero-padding), and get an explicit **"yes"** before calling `create_reservation` or `modify_reservation`.
  - Verify the guest's full phone number before changes or cancellations (never pass or read `phone_masked` aloud), preserve prior notes when updating, mention the shared kitchen for allergies, and never guess unstated venue details or accept payment cards.

## Adapt This Repo to Your Own LiveKit Agent

1. **Swap the tools:** replace [`agent/tools.py`](agent/tools.py) with self-contained pure-Python functions taking `_state` as their first parameter plus `init_state(initial_state)` (in-memory state, no live API calls so Distil executes them cleanly inside its rollout sandbox). The `distil-cli` skill ports existing backend/LiveKit tools into this format automatically (see [`starter/`](starter/)).
2. **Update the prompt and config:** edit `task_description`, `tools`, and `llm_as_a_judge_instructions` in [`agent/job_description.json`](agent/job_description.json) and your voice/RL YAML configs in `configs/`.
3. **Replace the test scenarios:** put your held-out cases in [`agent/test_rollout_specs.jsonl`](agent/test_rollout_specs.jsonl) and run the workflow below without modifying `livekit_agent.py`, `voice_ui.py`, or `web_app.py`.

---

## Manual CLI Reference & Cost Breakdown

<details>
<summary>Expand exact Distil CLI commands (Free &lt;$50 and Full verified tracks) + cost breakdown</summary>

Preview any paid job first with `--dry-run`. Pick your track in line 2 below:

```bash
# Choose your track:
SFT_CONFIG=configs/sft_voice_50usd.yaml   # Free track (~$47.06 incl. deploy -> fits in $50 free signup credit)
# SFT_CONFIG=configs/sft_voice.yaml       # Full verified track (~$69.00 incl. deploy -> verified 80% Voice-ASR parity)

# 1. Upload the root benchmark + seed dataset -> <D0_ID>
distil dataset create --data agent

# 2. Generate voice-ASR SFT conversations with Kimi K3.1 Pro -> <D_SFT_ID>
distil dataset rollout-simulation-train --config "$SFT_CONFIG" <D0_ID>

# 3. Train Qwen3.5-4B SFT -> <SLM_SFT_ID>
distil slm create-from-dataset --training-type sft --config configs/sft_train.yaml <D_SFT_ID>

# 4. Build and upload the 48-spec voice-weighted RL dataset -> <D_RL48_ID>
#    (includes `agent/train.jsonl` so token-length pricing stays at ~$3.44 instead of ~$8.05)
python3 scripts/build_rl_voice48.py --out work/rl-voice48
distil dataset create --data work/rl-voice48

# 5. Continue into Rollout RL -> <SLM_RL_ID>
distil slm create-from-dataset --training-type rollout-rl --continue-from <SLM_SFT_ID> --config configs/rl_voice48.yaml <D_RL48_ID>

# 6. Run 2x held-out rollouts eval on the 30-case benchmark
distil student-evaluation create-from-dataset --slm <SLM_RL_ID> --evaluation-type rollouts <D0_ID>
distil student-evaluation create-from-dataset --slm <SLM_RL_ID> --evaluation-type rollouts <D0_ID>

# 7. Deploy, expose an inference endpoint, and link an API key (saves key JSON locally)
distil deployment create-from-slm <SLM_RL_ID>
distil inference-endpoint create-from-deployment --name my-voice-4b <DEPLOYMENT_ID>
distil api-keys create my-voice-key
distil inference-endpoint link-api-key <UNIQUE_ENDPOINT_NAME> my-voice-key
```

| Track | SynthGen | SFT | RL (`train.jsonl` incl.) | 2× Evals | Deploy | Total (excl. / incl. deploy) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Free (`configs/sft_voice_50usd.yaml`, 10 dialogues)** | ~$36.60 | ~$0.20 | ~$3.44 | $1.82 | $5.00 | **~$42.06 / ~$47.06** |
| **Full (`configs/sft_voice.yaml`, 16 dialogues)** | ~$58.50 | $0.23 | ~$3.44 | $1.82 | $5.00 | **~$64.00 / ~$69.00** |

</details>

---

## Repo Layout & Local Tests ($0)

- [`livekit_agent.py`](livekit_agent.py), [`voice_ui.py`](voice_ui.py), [`VOICE_DEMO.md`](VOICE_DEMO.md), [`requirements-voice.txt`](requirements-voice.txt) — LiveKit Agents voice/text harness and 3-way side-by-side live voice UI (Gradium EU STT/TTS, `ai-coustics` `QUAIL_VF_S`, deduplicated per-turn tool fillers).
- [`starter/`](starter/), `backend` — clean production starting point (`starter/backend/` SQLite WAL + HTTP REST server, `agent_spec.json`, `claude_prompts.md`, `HUMAN_EFFORT.md`, `customer_evals.json`).
- [`slides/`](slides/) — 7-slide HTML walkthrough ([`slides/index.html`](slides/index.html)), recorded Claude Code build log ([`slides/claude-session.html`](slides/claude-session.html)), and evaluation snapshot ([`slides/report.html`](slides/report.html)).
- [`heavy_db_app.py`](heavy_db_app.py), [`web_app.py`](web_app.py), [`start_demo.sh`](start_demo.sh), [`CLAUDE.md`](CLAUDE.md) — Heavy-DB live UI (`:8768/`), classic/3-way text UI (`:8766/` & `/compare`), and one-command launcher.
- [`agent/`](agent/) — Bistro Verbena mock backend (`tools.py`), system/judge contract (`job_description.json`), 12 clean-text SFT dialogues (`train.jsonl`), 30 held-out test specs (`test_rollout_specs.jsonl` = 20 text + 10 voice-ASR), and 76 RL training specs (`train_rollout_specs.jsonl` = 56 text + 20 voice-ASR).
- [`configs/`](configs/) — reproducible `distil` CLI configs (`sft_voice_50usd.yaml`, `sft_voice.yaml`, `sft_train.yaml`, `rl_voice48.yaml`).
- [`scripts/`](scripts/) — voice-ASR spec builder (`build_voice_specs.py`), 48-spec RL builder (`build_rl_voice48.py`), real-backend demo (`demo_real_backend.py`), and behavioral parity verifier (`verify_backend_parity.py`).
- [`tests/`](tests/) — unit test suite (`100+` tests covering tools, backend parity, voice plugins, specs, and web/voice UIs).

Run local spec verification, backend parity checks, and unit tests:

```bash
python3 scripts/build_voice_specs.py
python3 scripts/verify_backend_parity.py
python3 -m unittest discover -s tests -v
```
