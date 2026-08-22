# Faintastic `bc87541` exact-archive review

Decision: **accept the exact FBX for isolated candidate rendering**. This is
an asset/render approval, not a live-bank promotion. The archive was supplied
by the user; its exact contents bind to the saved publisher record, but the
publisher origin of the ZIP was not independently authenticated.

## Bound source evidence

- Supplied ZIP SHA-256:
  `232757e7e2a2d4917b4c539705cfa4f33942193e42494813f02d754fa2d75f58`.
- The ZIP contains one file. The audited FBX is exactly the member
  `source/Shahed 136.fbx`.
- FBX SHA-256:
  `7222941fa85c4209eab8f0ef5604c4f1c77c4dbb485d0e83d62df120936d4ebb`.
- Publisher UID, source URL, author `faintastic`, downloadable flag, and
  CC-BY-4.0 declaration bind to the saved publisher metadata.
- The imported triangulated face count is `41,856`, exactly matching the
  publisher API face count. The imported vertex-record count differs from the
  API count; this is recorded as a representation difference rather than
  silently treated as proof of identity.

## Geometry and visual review

- Surface-area-weighted principal extents are approximately
  `2.4074 x 1.7591 x 0.3051` model units.
- Middle/largest ratio is `0.730725` versus the Shahed-136 technical reference
  `0.746269`, a relative difference of `2.08%` inside the declared `8%` gate.
- Coarse renders show a complete, unclipped delta airframe, central fuselage,
  twin tip fins, and pusher assembly. No support stand, scenery, reference
  plane, or unrelated object contaminates the silhouette.
- The FBX is not engineering-clean or watertight: 61 connected components,
  392 boundary edges, 40 non-manifold edges, and 60 degenerate triangles.
  These defects are acceptable for silhouette rendering because the visible
  outline remains complete; they would not be acceptable for engineering use.

The author axes point the nose opposite the existing Chenzoss canonical
direction. A static `align_z=180` correction was reviewed and adopted. It
preserves the dorsal axis while making the nose/tail convention agree across
lineages.

## Lineage result

The exact file hash, counts, and all four transform-invariant geometry
fingerprints differ from both Chenzoss and Idmental. This supports the
classification `no_lineage_collision_detected`; it does not prove independent
authorship.

## Render artifacts

- Unaligned coarse contact sheet SHA-256:
  `3650caf73555c37f79d4e7b9abd2e25cbe7bd88d02dd0854a56191ad0dc16507`.
- Reviewed alignment sweep:
  `review_alignment_z180/`.
- Accepted dense candidate sweep:
  `data/open_assets/renders/sketchfab_faintastic_dense_v1/`.
- Dense sweep: 3,744 views, `15/15/30` degree grid, 256-pixel renders,
  alignment `(0, 0, 180)`.
- Dense manifest SHA-256:
  `5af1f941020cc1426f97ed0ad2a6a1f58ef6436de4f25b2d36dca2ebe722fc7d`.
- Dense render-config file SHA-256:
  `02e17a29f456253d01599297cceb368619f49c0a5844d8bd97a14e1cac9492ed`.

The dense sweep passed complete schema-2 provenance, PNG inventory, alpha,
pose, model-hash, manifest-hash, and identity validation before candidate-bank
construction.

## Bank disposition

The asset is retained as a high-information positive geometry candidate. Its
first two-lineage max-over-bank evaluation did not pass promotion: positive
scores improved modestly but confuser scores increased more, and no held-out
recall improvement appeared at the existing loose threshold. The live bank
therefore remains unchanged.
