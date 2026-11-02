"""
Isolated, opt-in enhancements for the TSR pipeline.

Nothing in this package is imported by the existing pipeline
(src/pipeline, src/detection, src/ocr, src/structure) by default.
Everything here is invoked explicitly via:
  - scripts/preprocess_pages.py
  - scripts/run_pipeline_with_gemini.py
  - scripts/run_pipeline_local_repair.py
so the core pipeline behavior is unchanged unless you deliberately run these tools.

Rollback: delete this folder (and the matching scripts) and the rest of the
project is unaffected.
"""
