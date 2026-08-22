# MG `92a87f5` exact-archive review

Decision: **reject the downloaded scene as memory-bank geometry**.  The
publisher/license/archive bindings are sound, but the GLB is a composite
showcase scene rather than a clean Shahed-136 airframe.  Its automated
dimension pass is therefore a false positive.

## Bound source evidence

- Official ZIP SHA-256:
  `19097515cd3767baad429ae5e91ab69c80d961263b82085fe1b23e1c749d8f88`.
- The ZIP contains exactly two files.  The audited GLB is exactly the member
  `source/shahed 136.glb`.
- GLB SHA-256:
  `0ff37cf8caed454ceb8ffb586afda5bd403652e25a13fc2a6f40a142cd4d9088`.
- Publisher metadata UID, source URL, author `ghafurian.mahdi`, downloadable
  flag, and CC-BY-4.0 license all bind successfully.
- The imported triangle count is `77,168`, exactly matching the publisher API
  face count.  Blender imports `59,830` vertex records versus API `40,168`;
  this count expansion is recorded but is not, alone, an identity failure.

## Why the automatic geometry pass is invalid here

The full-scene principal extents are
`19.4419 × 13.8959 × 12.1190` model units.  Their middle/largest ratio is
`0.714744`, only `4.22%` from the Shahed reference ratio `2.50/3.35 =
0.746269`, so `exact_audit.json` reports a ratio-screen pass.  Those bounds do
not describe the aircraft:

- `Plane.001` is three large `Brick 01` scenery panels: 12 vertices, 6
  polygons, and world dimensions about `10.304 × 8.075 × 5.251`.
- `Cube.001` is a high-detail aluminium/tire support or launch-stand assembly:
  53,296 vertices and 65,976 polygons.
- `Cylinder.001` is the actual geometric drone sub-object: 6,498 vertices and
  11,174 polygons.  Its author-axis bounds are about
  `0.949 × 2.472 × 4.343`; the apparent span/length ratio is therefore about
  `0.569`, roughly `23.7%` below the `0.746` reference and outside the 8%
  screen tolerance.
- `Cube` is a tiny remote 24-vertex cube, far from the main scene.

The aggregate topology also confirms that this is not one airframe: 78
connected components, only `13.29%` of welded vertices in the largest
component, 2,204 boundary edges, 56 non-manifold edges, 4 degenerate
triangles, and a non-watertight result.

## Geometry versus texture finding

The small delta-wing appearance is **real geometry in `Cylinder.001`**, not a
Shahed image pasted onto scenery.  A direct original-scene render with every
other object hidden still produces the delta shape.  `Cylinder.001` has five
opaque materials, no image-texture nodes, and alpha 1.0.  The only image in
the GLB is `tire_normal`, used by the support/launch assembly.  Thus the
problem is scene contamination plus a questionable-proportion airframe
sub-object, not texture-only deception.

No filtered airframe has been approved or promoted.  Per-object GLBs and
renders under `review_objects/` are diagnostic derivatives only; they are not
publisher archive members and are not bank candidates.

## Lineage result

Transform-invariant fingerprints differ from both the accepted Chenzoss
reference and rejected Idmental reference.  Both comparisons classify as
`no_lineage_collision_detected`; this does not prove independent authorship.

## Review artifacts

- `exact_audit.json` SHA-256:
  `d14dbf6dbcba24abe4b70e6cb4bcea7c853ed75b4d19dca7394adf1e8b89288a`.
- `review_contact_sheet.png` shows the unfiltered scene across 48 coarse
  poses; SHA-256:
  `50e4182e0fa58d4d582a2e6a8a9403d2c7f88e388730b8d9f80ee8e2ddccca65`.
- `review_direct_components/contact_sheet.png` isolates the original scene
  components at the same diagnostic pose; SHA-256:
  `406b6ed3da9e4c01e74c4b8f1d7489a0748acc31f3c798995371b5cba04ad3bf`.
