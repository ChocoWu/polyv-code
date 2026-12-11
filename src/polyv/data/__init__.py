"""Streaming data pipeline: HF-hosted annotations/media -> normalized manifests -> batches.

Manifest records (one JSON per line) are produced by scripts/build_manifest.py:
  {"id", "source", "turns": [{"role": "user"|"assistant", "text"}], "media": [...],
   "teacher": {...} | absent, "meta": {...}}
User text contains one "<media>" marker per media item, in order.
"""
