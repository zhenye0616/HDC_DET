# Five-view drawing masks: ablation evidence bundle

These five masks are deterministic extractions from the registered Commons
technical drawing. They are **not** SAM outputs, real observations, or
production-bank memories. Their only authorized use is the recorded offline
descriptor ablation, which produced no benchmark improvement.

`manifest.csv` records one reviewed evidence row per mask: the registered
asset/source group, exact mask path and SHA-256, explicit acceptance for
offline ablation, reviewer, and the production-bank prohibition. `run.json`
binds the exact manifest bytes and identifies this bundle as a reviewed
technical-drawing extraction. `positive_sources_open_v1.csv` binds both files,
the selected evidence row, its review status, and the same mask SHA-256.

Changing a PNG, either evidence file, a review status, or a source-manifest
binding makes `load_source_manifest(..., allow_ablation_only=True)` fail. The
normal bank builder never enables that ablation-only option.
