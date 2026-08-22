# Automatic Point-Lock Sprint Handoff

Prepared 2026-08-22 from the cleaned `northstar-vision` baseline. The sprint
scope and acceptance gate are in `NEXT_SPRINT_POINT_LOCK.md`.

## Frozen local inputs

These large artifacts stay outside Git. A sprint worktree must link the exact
bytes below rather than rebuilding or copying them silently.

| artifact | SHA-256 |
|---|---|
| `data/bank.npz` | `9784ec355ba3da7f9ecb7ef8714236b19cb283cefd12516804568d0cfcbf8f9f` |
| `data/bank.manifest.csv` | `88999c44f1305fcb98d986dbc65eea3a3d350ea3246c493565e9ee10ae347a41` |
| `data/banks/t72_v1.npz` | `e01f55f285b1fc1a90011307c7e0e074ed90ee4a5d8bbea736312948b2f3f285` |
| `data/banks/t72_v1.manifest.csv` | `fb6def6dff788df0edde5eea73be082e7d3877ac0e5aaf795bb92d3abf24dd96` |
| `footage/clips/real/t72_pier_close20s.mp4` | `ca252228558a18d19d279e789a278c03661841b2ae62f9d27b6cf425857a7084` |
| `footage/clips/real/t72_pier_drive20s.mp4` | `e1be5bbab94c36b416faf9128ed30a07df8c49637215d88ffcc5fdd28e8b0561` |
| `data/open_assets/staging/negatives/halmstad_cc0/V_AIRPLANE_002.mp4` | `52fcf8f1906bd4885d9728cb0ae2090bebd5880d863dfc0a4eee824dba95d41f` |

The compact runtime point sidecar is versioned and pinned at
`29932cc44e41b29e1b7174c7b4bdf9bb0e8ed8e9b4258d7583d25a23145a6798`.
It contains `barrel_tip` only across all 3,744 render poses. The exact source
mesh remains local at `~/Downloads/tank_3D.glb`, SHA-256
`25f79530b3cbdb8ee51106b4cb7ab4b4d72be93c05d4532c3bfe3ae06e7a4f36`.

## Deliberate retention boundary

The current bank manifests reference 3,641 unique masks. Those exact masks
remain in the original workspace because runtime memory thumbnails and the
banks release profile consume them. Unreferenced render pixels, run media,
experiment arrays/evaluations, stale archives, old checkpoints, retired demo
assets, and inactive class banks were removed. All cleanup used macOS Trash,
so the removed local artifacts remain recoverable until Trash is emptied.

The raw bank manifests are intentionally ignored rather than committed: they
contain machine-local source paths. The release packer emits sanitized copies.

## Sprint worktree contract

- Branch: `sprint/automatic-point-lock`
- Worktree: sibling directory `../HDC_Det-point-lock`
- Base: the final cleaned `northstar-vision` commit
- Environment: fresh `uv sync --frozen`; never share `.venv`
- Inputs: non-overwriting symlinks to the two banks, their two manifests, the
  two T-72 clips, and the Halmstad negative listed above
- Isolation: do not set `HDC_DET_ROOT`, because that would load code/UI state
  from the original workspace
- Ready check: clean Git status, all symlink hashes match this table, and the
  full test suite passes in the new worktree

Implementation is intentionally not started in this handoff commit.
