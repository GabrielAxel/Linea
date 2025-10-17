#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for f in .pids.*; do
  [ -f "$f" ] && kill $(cat "$f") 2>/dev/null || true
done
rm -f .pids.*
