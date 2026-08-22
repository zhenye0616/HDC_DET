# Wikimedia Commons Shahed-136 positive-image staging audit

This directory is staging only. Nothing here is segmented, registered as an
accepted bank source, added to an evaluation corpus, or promoted to a bank.

## Result

- Ten byte-for-byte original Commons files were retained, totaling 2,378,224
  bytes (well below the 100 MB cap).
- Every retained file is licensed CC BY 4.0 on its individual landing page.
- The ten files form five indivisible source groups. Qom, the National
  Aerospace Park display, and the Dnipropetrovsk recovery event are reserved
  for a candidate-bank split; Kermanshah and the January National Police of
  Ukraine field event are reserved wholly for held-out evaluation. Images from
  one group must never cross that boundary.
- Six subjects are intact physical display articles, not operational-flight
  observations. Their Shahed-136 identity is visually strong and stated by the
  Commons descriptions, but their airworthiness and authenticity as operational
  articles are unverified. They must not be represented as operational-domain
  evidence.
- Two photographs show one near-intact and one damaged downed field article
  documented by the National Police of Ukraine. Commons categorizes both as
  Geran-2, and their shape is consistent with Shahed-136/Geran-2, but the source
  description only says "Russian kamikaze drone." Identity confidence is
  therefore recorded as moderate rather than silently upgraded to confirmed.
- Two additional photographs from a separate Dnipropetrovsk recovery event
  explicitly describe the airframe as an almost-undamaged Geran-2/Shahed-136.
  Those form the highest-confidence real-field candidate group in this audit.
- Every image is conditionally mask-usable. Display cradles, placards,
  backlighting, background aircraft, vegetation, field damage, and nearby people
  require review after segmentation. The damaged January field view is a
  diagnostic positive, not clean bank content. The Dnipropetrovsk views are only
  bank candidates after expert manual segmentation review because branches and
  reeds cross their outlines. No degraded or automatically merged mask should
  enter a clean memory bank.

## Source-group reservation

| Source group | Files | Reservation |
|---|---:|---|
| `commons_event_irgc_qom_sky_of_power_2023` | 3 | `candidate_bank` |
| `commons_event_irgc_kermanshah_sky_of_power_2023` | 2 | `held_out` |
| `commons_physical_exhibit_irgc_national_aerospace_park_shahed136` | 1 | `candidate_bank` |
| `commons_event_npu_dnipropetrovsk_near_intact_shahed_2024_02_09` | 2 | `candidate_bank` |
| `commons_event_npu_russian_drone_found_2024_01_26` | 2 | `held_out` |

The National Aerospace Park group is keyed to the physical exhibit rather than
the press-tour date. Any other photograph of the same museum article, including
the September 2023 park photograph, belongs to this same source group.

## Visual rejection notes

The broader visual audit rejected parade and anniversary-rally photographs
where launch racks or pickup mounts obscure the silhouette; the multi-drone
rack view; distant or people-obscured Qom views; the mixed Shahed-136/Shahed-131
park frame; the cropped Kermanshah close view; and debris-only Kyiv and Moldova
files. The Sumy Oblast image showing only a broken wing/nose fragment was also
rejected. Debris and parts are useful identity references but are not clean
positive silhouettes.

`_accepted_contact_sheet.jpg` is a derived review aid and is not a source
asset. Exact original URLs, landing pages, authors, licenses, hashes, view
aspects, physical-status caveats, group reservations, and mask notes are in
`provenance.csv`.
