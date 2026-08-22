# Repository Artifact Policy

The repository should review code and evidence, not duplicate large local
runtime payloads. `.gitignore` encodes the default boundary; an ignored file is
not permission to delete its local copy.

## Keep in Git

- source, tests, launchers, and documentation;
- concise `REPORT.md` / decision notes;
- bounded `run.json`, `*_run.json`, and evaluation summaries when they are the
  evidence needed to reproduce a conclusion;
- manifests, render configs, bank rules, source/provenance ledgers, license
  notes, and annotation schema/sidecars required by the runtime;
- small hand-authored fixtures whose review value exceeds their storage cost.

## Keep Local or in External Artifact Storage

- model weights, checkpoints, and all generated `.npz` banks;
- render PNG trees, harvested silhouettes, previews, and experiment arrays;
- raw open-asset geometry, archives, source images/video, and intermediate
  experiment outputs;
- footage clips, decoded frame/mask raster sequences, rendered overlays,
  uploaded job payloads, and packaged runtime archives.

Do not force-add an ignored payload. If a binary is genuinely release-critical,
record its source, checksum, generation command, and expected destination in a
small manifest, then choose explicit artifact storage (or Git LFS) in a
separate review.

## Before a Commit

1. Run `git status --short --untracked-files=all` and stage exact paths only.
2. Inspect `git diff --cached --stat`, `git diff --cached`, and
   `git diff --cached --check`.
3. Confirm that every retained run result is concise and that no video, frame
   tree, render tree, bank, or job payload slipped through.
4. Do not commit automatically. Show the exact staged scope and wait for
   explicit authorization.

## History Warning

In this workspace, `northstar-vision` and local `main` currently have unrelated
Git histories. Do not use reset, rebase, branch switching, or an unrelated-
history merge as a cleanup shortcut. Preserve the current working tree and
make intentional, path-scoped changes on the active branch.
