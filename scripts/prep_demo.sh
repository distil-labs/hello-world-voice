#!/usr/bin/env bash
# Source a private demo configuration, check links/status, and perform real tool-call probes.
set -euo pipefail
if [[ $# -gt 1 ]]; then
  echo 'Usage: scripts/prep_demo.sh [path/to/private-demo.env]' >&2
  exit 2
fi
ENV_PATH=${1:-./.demo.env}
if [[ ! -f $ENV_PATH ]]; then
  echo "Demo configuration not found: $ENV_PATH" >&2
  echo 'Usage: scripts/prep_demo.sh [path/to/private-demo.env]' >&2
  exit 2
fi
DEMO_ENV=$(cd "$(dirname "$ENV_PATH")" && pwd)/$(basename "$ENV_PATH")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
# Source from the same directory used by every emitted launch command.
# The configuration is trusted shell code and must be kept private.
set -a
source "$DEMO_ENV"
set +a
: "${RECEPTIONIST_BASELINE_MODEL:?}" "${RECEPTIONIST_SMALL_MODEL:?}" "${RECEPTIONIST_DEMO_KEY_NAME:?}" "${RECEPTIONIST_SMALL_DEPLOYMENT_ID:?}" "${SFT_SLM:?}"
if [[ -n ${DEMO_PYTHON:-} ]]; then
  PYTHON=$DEMO_PYTHON
elif [[ -x $ROOT/.venv/bin/python ]]; then
  PYTHON=$ROOT/.venv/bin/python
else
  PYTHON=python3
fi
cd "$ROOT"
CHECK_DIR=$(mktemp -d "$(dirname "$DEMO_ENV")/.prep-check.XXXXXXXX")
trap 'rm -rf "$CHECK_DIR"' EXIT
# Both lookups and all identity checks must succeed before any key association changes.
distil inference-endpoint show --output json "$RECEPTIONIST_BASELINE_MODEL" > "$CHECK_DIR/baseline.json"
distil inference-endpoint show --output json "$RECEPTIONIST_SMALL_MODEL" > "$CHECK_DIR/small.json"
distil deployment show --output json "$RECEPTIONIST_SMALL_DEPLOYMENT_ID" > "$CHECK_DIR/deployment.json"
# Hosted reference endpoints may have no deployment; inspect lineage when present.
baseline_deployment=$("$PYTHON" - "$CHECK_DIR/baseline.json" <<'PYCODE'
import json, sys
value = json.load(open(sys.argv[1])).get('deployment_id')
if value is not None and (not isinstance(value, str) or not value.strip()):
    raise SystemExit('Invalid baseline deployment ID')
print(value or '')
PYCODE
)
if [[ -n $baseline_deployment ]]; then
  distil deployment show --output json "$baseline_deployment" > "$CHECK_DIR/baseline-deployment.json"
fi
"$PYTHON" - "$CHECK_DIR" > "$CHECK_DIR/links" <<'PYCODE'
import argparse, json, os, pathlib, sys
from web_app import load_api_key, preset_configs
p = pathlib.Path(sys.argv[1])
deployment = json.loads((p / 'deployment.json').read_text())
if deployment.get('id') != os.environ['RECEPTIONIST_SMALL_DEPLOYMENT_ID'] or deployment.get('slm_id') != os.environ['SFT_SLM']:
    raise SystemExit('Deployment does not match the intended model')
# Resolve the same backend as the emitted web launch. Direct probes do not
# exercise OpenAI model_client adapters; LiveKit does not load them.
configs = preset_configs(argparse.Namespace(backend=None))
for config in configs.values():
    if config['backend'] == 'openai' and config.get('model_client'):
        raise SystemExit('Distil preparation does not support OpenAI model-client overrides')
b, s = configs['baseline'], configs['small']
for config in (b, s):
    if config['base_url'].rstrip('/') != 'https://inference.distillabs.ai/v1':
        raise SystemExit('Distil preparation requires the official serving URL')
if (b['model'], b['base_url'].rstrip('/')) == (s['model'], s['base_url'].rstrip('/')):
    raise SystemExit('Both presets resolve to the same endpoint')
for name in ('baseline', 'small'):
    endpoint = json.loads((p / (name + '.json')).read_text())
    if endpoint.get('unique_endpoint_name') != configs[name]['model'] or not isinstance(endpoint.get('api_key_names'), list):
        raise SystemExit('Invalid endpoint record')
    if name == 'small' and ('fallback_model' not in endpoint or endpoint.get('deployment_id') != os.environ['RECEPTIONIST_SMALL_DEPLOYMENT_ID'] or endpoint.get('fallback_model') is not None):
        raise SystemExit('Small-model endpoint does not match the deployment or has a fallback')
    if name == 'baseline' and endpoint.get('deployment_id') is not None:
        baseline_deployment = json.loads((p / 'baseline-deployment.json').read_text())
        if (baseline_deployment.get('id') != endpoint['deployment_id'] or
                not isinstance(baseline_deployment.get('slm_id'), str) or
                not baseline_deployment['slm_id']):
            raise SystemExit('Invalid baseline deployment lineage')
        if baseline_deployment['slm_id'] == os.environ['SFT_SLM']:
            raise SystemExit('Baseline endpoint uses the trained model')
    try:
        key = load_api_key(configs[name])
        if not key.strip():
            raise ValueError('empty key')
    except Exception:
        raise SystemExit(f'{name}: unusable API credentials') from None
    print('linked' if os.environ['RECEPTIONIST_DEMO_KEY_NAME'] in endpoint['api_key_names'] else 'missing')
PYCODE
{
  IFS= read -r baseline_link
  IFS= read -r small_link
} < "$CHECK_DIR/links"
new_links=0
for i in 0 1; do
  link=$baseline_link
  [[ $i == 1 ]] && link=$small_link
  if [[ $link == missing ]]; then
    endpoint=$RECEPTIONIST_BASELINE_MODEL
    [[ $i == 1 ]] && endpoint=$RECEPTIONIST_SMALL_MODEL
    echo 'Linking the configured demo key to an endpoint.'
    distil inference-endpoint link-api-key "$endpoint" "$RECEPTIONIST_DEMO_KEY_NAME" >/dev/null
    new_links=1
  fi
done
export DEMO_WAIT_FOR_KEY=$new_links
status=$(distil deployment status --output json "$RECEPTIONIST_SMALL_DEPLOYMENT_ID" | "$PYTHON" -c 'import json,sys; d=json.load(sys.stdin); print(d.get("endpoint_status", "unknown"))')
echo "Small-model deployment status: $status (the live probe is authoritative)."
"$PYTHON" "$ROOT/scripts/probe_demo.py"
echo 'Both tool-call probes passed.'
printf '\nLaunch web: cd %q && set -a && source %q && set +a && %q %q --port %q\n' "$ROOT" "$DEMO_ENV" "$PYTHON" "$ROOT/web_app.py" "${RECEPTIONIST_WEB_PORT:-8766}"
printf 'Launch console: cd %q && set -a && source %q && set +a && RECEPTIONIST_PRESET=baseline %q %q console --text\n' "$ROOT" "$DEMO_ENV" "$PYTHON" "$ROOT/livekit_agent.py"
printf 'Switch console model: cd %q && set -a && source %q && set +a && RECEPTIONIST_PRESET=small %q %q console --text\n' "$ROOT" "$DEMO_ENV" "$PYTHON" "$ROOT/livekit_agent.py"
