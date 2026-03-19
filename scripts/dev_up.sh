#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
# kill leftovers
for p in 8011 8012 8013 8014; do lsof -t -i :$p | xargs -r kill; done
# start
python3 -m uvicorn services.intake.main:app      --port 8011 --reload &
python3 -m uvicorn services.validation.main:app  --port 8012 --reload &
python3 -m uvicorn services.aus_adapter.main:app --port 8013 --reload &
python3 -m uvicorn services.compliance.main:app  --port 8014 --reload &
echo "Started: intake 8011, validation 8012, aus 8013, compliance 8014"
