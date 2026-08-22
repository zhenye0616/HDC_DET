# Public audit of the three queued Sketchfab meshes

Audit time: 2026-07-16 03:43 UTC (2026-07-15 20:43 PDT)

Current status: the initial anonymous download barrier below remains true, but
the user subsequently supplied exact archives for MG and Faintastic. Both were
moved into this staging tree, hash-bound, imported, and audited. Archive origin
from the publisher remains unauthenticated because no signed download receipt
was captured.

## Initial anonymous acquisition outcome (historical)

At the time of this anonymous request, no model archive was acquired. All
three public model records say `isDownloadable: true` and declare Creative
Commons Attribution 4.0, but the official anonymous archive request returned
the same authentication barrier for every model:

- endpoint: `GET https://api.sketchfab.com/v3/models/{UID}/download`
- response: HTTP `401`, `Content-Type: application/json`, `WWW-Authenticate: Token`
- exact 58-byte body: `{"detail":"Authentication credentials were not provided."}`
- body SHA-256: `dbff0849bc109eee7f9b7b1fe12e40fc8add21823b2f1fb600b37f620cbd7862`

This is the documented Sketchfab behavior, not a missing public URL. Sketchfab's [download documentation](https://sketchfab.com/developers/download-api/downloading-models) requires an authenticated request to that endpoint; a successful response supplies short-lived archive links. The [integration guidelines](https://sketchfab.com/developers/download-api/guidelines) also state that downloads require an authenticated Sketchfab account. No viewer-file scraper, private endpoint, credential, or unofficial mirror was used.

The exact public metadata responses are preserved as `api_model.json` under each asset directory and bound by SHA-256 in `acquisition_status.csv`. View and download counters are time-varying; identity, license, dates and geometry counts below come from those saved response bytes.

## Current exact-archive outcome

- MG archive SHA-256
  `19097515cd3767baad429ae5e91ab69c80d961263b82085fe1b23e1c749d8f88`
  contains the exact audited GLB. Its 77,168 imported triangles match the API,
  but the scene includes reference panels and launch/support geometry. The
  isolated drone has an apparent span/length ratio near `0.569`, approximately
  23.7% below the technical reference, so it is rejected for bank geometry.
- Faintastic archive SHA-256
  `232757e7e2a2d4917b4c539705cfa4f33942193e42494813f02d754fa2d75f58`
  contains the exact audited FBX. Its 41,856 imported triangles match the API,
  its complete airframe ratio is `0.7307` (2.1% from the reference), and its
  transform-invariant fingerprints do not collide with Chenzoss or Idmental.
  It is accepted as a distinct declared research lineage, not as proven
  independent authorship or a live-bank promotion.
- Nabiyarov remains unacquired and quarantined as presumed Idmental lineage.

`archive_intake_receipt_v1.json`, both `exact_audit.json` files, and both
`MANUAL_REVIEW.md` files bind the detailed evidence and dispositions.

## Publisher and model evidence

### `sketchfab_shahed136_mg_92a87f5`

- Model: [suicide drone shahid(Shahed) 136](https://sketchfab.com/3d-models/suicide-drone-shahidshahed-136-92a87f5f4e6d4d5a9d56a27d09c49faf), UID `92a87f5f4e6d4d5a9d56a27d09c49faf`.
- Publisher: display name `MG`, username `ghafurian.mahdi`, user UID `e828a17659cf4e6aafbe75e728c137f8`.
- Created `2023-03-18T22:09:38.097228`; published `2023-03-18T22:22:52.887219`; last recorded update `2023-03-18T22:22:53.085377`.
- API geometry: `77,168` faces and `40,168` vertices; 9 materials, 1 texture, no animation.
- License evidence: API license slug `by`, full name `Creative Commons Attribution`, URL `http://creativecommons.org/licenses/by/4.0/`; publisher description also says `free model` and `downloadable`.
- Lineage: the counts do not match Chenzoss (`119,999 / 59,997`) or Idmental (`71,238 / 35,752`). It predates the Chenzoss upload by more than two years, so it cannot descend from that Sketchfab upload. Its public preview also has a distinct scene and modeling treatment. It is a plausible independent candidate, but shared or remeshed ancestry with the earlier Idmental model cannot be excluded without archive bytes.

### `sketchfab_shahed136_faintastic_bc87541`

- Model: [Shahed 136](https://sketchfab.com/3d-models/shahed-136-bc8754128c9d48c48baadeff1db8f0c7), UID `bc8754128c9d48c48baadeff1db8f0c7`.
- Publisher: display name `faintastic18`, username `faintastic`, user UID `5310df585bf949e3888ae1be6bd9b82a`.
- Created `2025-07-24T21:30:46.603917`; published `2025-07-24T21:32:32.507042`; last recorded update `2025-07-25T00:17:52.279519`.
- API geometry: `41,856` faces and `21,713` vertices; 11 materials, no textures, no animation.
- License evidence: API license slug `by`, full name `Creative Commons Attribution`, URL `http://creativecommons.org/licenses/by/4.0/`; publisher description says it is free to use with source credit.
- Lineage: its counts and public preview differ materially from both Chenzoss and Idmental. It was uploaded one month after Chenzoss, so chronology alone cannot establish independence. There is no public attribution or exact-count signature tying them together. Treat it as a plausible independent candidate pending topology, dimensions and vertex-level comparison.

### `sketchfab_shahed136_nabiyarov_efd5cb1`

- Model: [Shahed-136](https://sketchfab.com/3d-models/shahed-136-efd5cb19682a478394330cab0ef8776e), UID `efd5cb19682a478394330cab0ef8776e`.
- Publisher: display name `nabiyarov.fanzil2`, username `nabiyarov.fanzil`, user UID `b0339f94d1fa49409b096c19d0741ee8`.
- Created `2022-11-23T08:56:53.239872`; published `2022-11-23T08:58:46.344076`; last recorded update `2022-11-23T08:58:46.439604`.
- API geometry: `71,238` faces and `35,752` vertices; 5 materials, 2 textures, 1 animation.
- License evidence: API license slug `by`, full name `Creative Commons Attribution`, URL `http://creativecommons.org/licenses/by/4.0/`.
- Lineage: this is not credible as an independent mesh. It has the exact same model name, face count, vertex count, material count and animation count as Idmental UID `b604d1f1f8d04996a2959d34515bcf7d`. Idmental was created `2022-11-19T01:42:17.130303`, only 4 days 7 hours 14 minutes before this upload. Across the stable public scalar fields, the only scene-setting difference after removing account, timestamps, counters, thumbnails, licensing and texture count is PBR type (`null` versus Idmental `metalness`). The preview exposes the same distinctive overall geometry. This strongly indicates a common source scene or direct derivative.

Because the earlier Idmental record is currently non-downloadable and carries no license in its API metadata, the later uploader's CC BY declaration does not by itself resolve source-rights provenance. Keep Nabiyarov quarantined and never count it as independent consensus evidence unless exact archive comparison and attribution history disprove the shared-lineage finding.

## Audit disposition

| Asset | Public archive | Independence disposition | Next admissible step |
|---|---|---|---|
| MG `92a87f5` | User-supplied archive audited; publisher origin unverified | Distinct fingerprint, geometry rejected | Retain only as rejected provenance evidence |
| faintastic `bc87541` | User-supplied archive audited; publisher origin unverified | Distinct declared research lineage; authorship unproven | Isolated candidate evaluation only; promotion requires held-out gates |
| Nabiyarov `efd5cb1` | Blocked by account authentication | Presumed Idmental lineage | Acquire only for duplicate/provenance analysis; quarantine from consensus and bank eligibility |

None of these records is bank-authorized by this audit. Public thumbnails and polygon counts can triage lineage, but they cannot establish aerodynamic dimensions, topology independence or silhouette accuracy.

## Exact-byte audit path

`tools/audit_mesh.py` is now the fail-closed intake path. It records the model
and archive hashes, verifies that the exact model bytes occur inside a safe ZIP,
binds the saved publisher metadata and license URL, compares API/import counts,
uses a surface-area-weighted planform dimension screen, reports topology, and
compares complementary rotation/scale/index-order-invariant lineage
fingerprints against the accepted and rejected reference geometries.

The tool deliberately does **not** turn a passing report into bank eligibility:
publisher origin and independent authorship still require manual review. It
refuses unbound external-buffer `.gltf`, unsafe archive members or glTF
dependency URIs, malformed or schema-mismatched comparison audits, protected
output paths, and existing reports unless `--overwrite` is explicit. The
normal Sketchfab `scene.gltf` + `scene.bin` layout is supported only when the
JSON, buffer, and every external image match safe members of the same ZIP.

This path has now been run for the supplied MG and Faintastic archives. Future
archives should still be placed untouched beside a safely extracted tree and
audited with both reports in `reference_audits/`. Nabiyarov remains a
duplicate-analysis input even if a future dimensional screen passes.
