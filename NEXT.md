Next steps:
- Step 12: Lineage store (SQLite, aiosqlite) – implement services/lineage/main.py.
- Optional patches outstanding (if desired):
  * Rendering anchors for OCR (Box 1 Wages, Gross Current/YTD, Ending Balance).
  * Intake OCR tweaks (text-first, tesseract config, fallback max).
- Quick resume: source .venv/bin/activate; ./scripts/dev_up.sh
- Quick health:
  curl -s http://localhost:8011/healthz || echo "intake down"
  curl -s http://localhost:8012/docs | head || echo "validation down"
