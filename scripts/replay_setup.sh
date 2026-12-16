#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ${1:-} == "--capture" ]]; then
  if [[ $# != 2 ]]; then echo "Usage: $0 --capture SCRATCH_DIRECTORY" >&2; exit 2; fi
  dest="$2"
  for file in agent_spec.json reservation_service.py PROMPT.md agent/tools.py agent/job_description.json agent/config.yaml agent/test_rollout_specs.jsonl; do
    if [[ ! -s "$dest/$file" ]]; then echo "Missing or empty rehearsal file: $file" >&2; exit 2; fi
  done
  tmp="$(mktemp "$dest/.conversion.diff.XXXXXX")"
  trap 'rm -f "$tmp"' EXIT
  while IFS= read -r -d '' file; do
    # diff returns 1 for the expected difference and 2 for an error.
    (cd "$dest" && diff -u /dev/null "$file") >> "$tmp" || [[ $? == 1 ]]
  done < <(cd "$dest" && find agent -type f ! -path '*/__pycache__/*' -print0 | sort -z)
  [[ -s "$tmp" ]] || { echo "No generated artifacts to capture" >&2; exit 2; }
  mv "$tmp" "$dest/conversion.diff"
  echo "Captured generated artifact diff in $dest/conversion.diff"
  exit 0
fi
if [[ ${1:-} == "--walkthrough" ]]; then
  if [[ $# != 2 ]]; then echo "Usage: $0 --walkthrough RECORDED_REHEARSAL_DIRECTORY" >&2; exit 2; fi
  recorded="$2"
  for file in agent_spec.json reservation_service.py PROMPT.md conversion.diff; do
    if [[ ! -f "$recorded/$file" ]]; then echo "Missing recorded rehearsal file: $file" >&2; exit 2; fi
  done
  if [[ ! -d "$recorded/agent" ]]; then echo "Missing recorded agent directory" >&2; exit 2; fi
  printf '%s\n' '=== Recorded rehearsal (not a live coding session) ===' 'Starter files: agent_spec.json, reservation_service.py' '=== Conversion prompt ==='
  cat "$recorded/PROMPT.md"
  printf '\n%s\n' '=== Generated files ==='
  (cd "$recorded" && find agent -type f ! -path '*/__pycache__/*' | sort)
  printf '%s\n' '=== Recorded conversion diff ==='
  cat "$recorded/conversion.diff"
  exit 0
fi
if [[ $# != 1 ]]; then echo "Usage: $0 EMPTY_SCRATCH_DIRECTORY | --walkthrough RECORDED_REHEARSAL_DIRECTORY" >&2; exit 2; fi
dest="$1"
mkdir -p "$dest"
if [[ -n "$(ls -A "$dest")" ]]; then echo "Scratch directory must be empty: $dest" >&2; exit 2; fi
cp -R "$root/demo_setup/starter/." "$dest/"
cp "$root/demo_setup/PROMPT.md" "$dest/PROMPT.md"
echo "Starter ready in $dest. Run from that directory:"
echo '  codex exec --skip-git-repo-check "$(cat PROMPT.md)"'
