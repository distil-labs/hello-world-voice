#!/usr/bin/env bash
# Launch both live demo UIs and open the walkthrough slides + browser tabs together.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

HEAVY_PORT="${HEAVY_DB_PORT:-8768}"
WEB_PORT="${RECEPTIONIST_WEB_PORT:-8766}"
HEAVY_PID="/tmp/hello-world-voice-${HEAVY_PORT}.pid"
WEB_PID="/tmp/hello-world-voice-${WEB_PORT}.pid"

OPEN_TABS=1
FORCE_RESTART=0
for arg in "$@"; do
  case "$arg" in
    --no-open) OPEN_TABS=0 ;;
    --restart) FORCE_RESTART=1 ;;
    --stop)
      for pid_file in "$HEAVY_PID" "$WEB_PID"; do
        if [[ -f "$pid_file" ]]; then
          pid="$(cat "$pid_file")"
          if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" && echo "Stopped PID $pid"
          fi
          rm -f "$pid_file"
        fi
      done
      exit 0
      ;;
    -h|--help)
      echo "Usage: ./start_demo.sh [--no-open | --restart | --stop]"
      exit 0
      ;;
    *)
      echo "Unknown flag: $arg" >&2
      echo "Usage: ./start_demo.sh [--no-open | --restart | --stop]" >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$ROOT/.demo.env" ]]; then
  echo "Missing $ROOT/.demo.env." >&2
  echo "Copy starter/demo.env.example -> .demo.env, fill in your endpoints and key path, then re-run ./start_demo.sh." >&2
  exit 2
fi

if [[ -n "${DEMO_PYTHON:-}" ]]; then
  PYTHON="$DEMO_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="python3"
fi

is_up() {
  curl -sf --max-time 2 "$1" >/dev/null 2>&1
}

listener_pids() {
  command -v lsof >/dev/null 2>&1 || return 0
  lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null || true
}

start_or_reuse_ui() {
  local label="$1" port="$2" probe_url="$3" script_name="$4" pid_file="$5"
  local script_path="$ROOT/$script_name"
  local pids need_restart="$FORCE_RESTART" pid cmd
  pids="$(listener_pids "$port")"
  if [[ -n "$pids" ]]; then
    for pid in $pids; do
      cmd="$(ps -p "$pid" -ww -o command= 2>/dev/null || true)"
      if [[ "$cmd" != *"$script_path"* ]] || [[ ! -f "$pid_file" ]] || [[ "$(cat "$pid_file" 2>/dev/null || true)" != "$pid" ]] || [[ "$ROOT/.demo.env" -nt "$pid_file" ]]; then
        need_restart=1
      fi
    done
    if [[ "$need_restart" == "1" ]]; then
      for pid in $pids; do
        if kill "$pid" 2>/dev/null; then
          echo "Stopped stale ${label} listener (PID $pid) on :${port}"
        fi
      done
      rm -f "$pid_file"
      for _ in $(seq 1 20); do
        [[ -z "$(listener_pids "$port")" ]] && break
        sleep 0.2
      done
    fi
  fi

  if is_up "$probe_url"; then
    echo "${label} already running on ${probe_url}"
  else
    nohup "$PYTHON" "$script_path" --port "$port" \
      >"/tmp/hello-world-voice-${port}.log" 2>&1 &
    echo $! > "$pid_file"
    echo "Started ${label} (PID $(cat "$pid_file")) on :${port}"
  fi
}

set -a
# shellcheck disable=SC1091
source "$ROOT/.demo.env"
set +a

start_or_reuse_ui "Heavy-DB UI" "$HEAVY_PORT" "http://127.0.0.1:${HEAVY_PORT}/" "heavy_db_app.py" "$HEAVY_PID"
start_or_reuse_ui "Web chat UI" "$WEB_PORT" "http://127.0.0.1:${WEB_PORT}/compare" "web_app.py" "$WEB_PID"

for _ in $(seq 1 20); do
  if is_up "http://127.0.0.1:${HEAVY_PORT}/" && is_up "http://127.0.0.1:${WEB_PORT}/compare"; then
    break
  fi
  sleep 0.5
done

if ! is_up "http://127.0.0.1:${HEAVY_PORT}/"; then
  echo "Heavy-DB UI failed to start. Log:" >&2
  cat "/tmp/hello-world-voice-${HEAVY_PORT}.log" >&2 || true
  exit 1
fi
if ! is_up "http://127.0.0.1:${WEB_PORT}/compare"; then
  echo "Web chat UI failed to start. Log:" >&2
  cat "/tmp/hello-world-voice-${WEB_PORT}.log" >&2 || true
  exit 1
fi

echo "Demo ready:"
echo "  Slide deck:          $ROOT/slides/slide-00-blind-voice-test.html"
echo "  Heavy-DB + Luna:     http://127.0.0.1:${HEAVY_PORT}/"
echo "  Classic single chat: http://127.0.0.1:${WEB_PORT}/"
echo "  3-way compare chat:  http://127.0.0.1:${WEB_PORT}/compare"

if [[ "$OPEN_TABS" == "1" ]]; then
  if command -v open >/dev/null 2>&1; then
    open \
      "$ROOT/slides/slide-00-blind-voice-test.html" \
      "http://127.0.0.1:${HEAVY_PORT}/" \
      "http://127.0.0.1:${WEB_PORT}/compare"
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$ROOT/slides/slide-00-blind-voice-test.html"
    xdg-open "http://127.0.0.1:${HEAVY_PORT}/"
    xdg-open "http://127.0.0.1:${WEB_PORT}/compare"
  fi
fi
