#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export $(grep -v '^#' .env | xargs -d '\n' -n1) 2>/dev/null || true

# Start all services in separate terminals/tmux panes if available,
# otherwise background them with logs.
python3 -m uvicorn services.intake.main:app --port 8011 --reload & echo $! > .pids.intake
python3 -m uvicorn services.validation.main:app --port 8012 --reload & echo $! > .pids.validation
python3 -m uvicorn services.aus_adapter.main:app --port 8013 --reload & echo $! > .pids.aus
python3 -m uvicorn services.compliance.main:app --port 8014 --reload & echo $! > .pids.compliance
python3 -m uvicorn services.summarizer.main:app --port 8015 --reload & echo $! > .pids.summary
python3 -m uvicorn services.lineage.main:app --port 8016 --reload & echo $! > .pids.lineage
echo "Services started: 8011 intake, 8012 validation, 8013 aus, 8014 compliance, 8015 summarizer, 8016 lineage"
