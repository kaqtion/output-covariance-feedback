**Stage 2B pre-launch amendment — 12 September 2026**

Recorded at 19:30:55 UTC, before any stage-2B run; `runs/ocf_stage2b` did not exist. The amendment changes only the items below. Everything else in the mechanically locked configuration from [stage 2A](OCF_STAGE2A_RESULTS.md) is unchanged.

| Change | Detail |
| --- | --- |
| Primary recipes: **unchanged** | Head-only at epoch 10; BP `1e-4` at epoch 30; OCF `1e-4` at epoch 20; E[J] `1e-4` at epoch 20; E[J]Σ `1e-5` at epoch 10; native EBD `3e-5` and DFA `1e-5` at epoch 10. The primary endpoint is still locked OCF minus locked head-only on BP backbones at the locked epochs. |
| **Added** secondary update-matched checkpoints | Evaluation at epochs 2, 4 and 6. At 500 images per class there are 312 updates per epoch, against 62 in stage 2A, so these checkpoints approximate each recipe's stage-2A update count. |
| **Removed** `dkp_locked` | The DKP-style port collapsed in stage 2A (10–15% accuracy, inflated conv2 activity) and is not a validated comparator. A faithful direct Kolen–Pollack comparator remains a contribution requirement. |

**Update-matched checkpoints**

| Arm | Stage-2A locked epoch (updates) | Stage-2B secondary checkpoint (updates) | Stage-2B primary epoch (updates) |
| --- | ---: | ---: | ---: |
| `head_locked` | 10 (620) | 2 (624) | 10 (3,120) |
| `ocf_locked` | 20 (1,240) | 4 (1,248) | 20 (6,240) |
| `bp_locked` | 30 (1,860) | 6 (1,872) | 30 (9,360) |
| `jacfb_locked` | 20 (1,240) | 4 (1,248) | 20 (6,240) |
| `jacfb_preconditioned_locked` | 10 (620) | 2 (624) | 10 (3,120) |
| `ebd_native_lr3e-5`, `dfa_lr1e-5` | 10 (620) | 2 (624) | 10 (3,120) |

The declared secondary update-matched contrasts are OCF at epoch 4 minus head-only at epoch 2, and OCF at epoch 4 minus BP at epoch 6. Both are paired by BP-backbone cell, reported descriptively and have no decision threshold.

**Hashes**

| Item | SHA-256 |
| --- | --- |
| Original locked config `configs/transfer/ocf_stage2b.json` (file) | `d433ce1c4198a781fed7273f317d182351c49d4eb364e916f2c0d3d182f21b4e` |
| Amended config `configs/transfer/ocf_stage2b_amended.json` (file) | `6743d8983face3fa790b241463221dcb95b781676f56bd8576226219eee5f3e2` |
| Amended protocol, runner's canonical JSON hash | `d37689300232d52a5bf492f36bd566b5e7ca706e8fb1ae29a6ef45b802f90d6a` |
| Runner code map (`src/ebd_credit`, runner, `tests`), canonical JSON hash | `394e94f17cbfd81cfb6ca79cd951bc5863d5f5b81041b0568007c0e363e8a5dc` |
| Amendment record `configs/transfer/ocf_stage2b_amendment_record.json` (file) | `4394ad2fe3caf200ed65060aeaf30fe30ccdb93a18a6093db2743601720ef5d8` |

The record also hashes the stage-2B design, the executed stage-2A protocol, the stage-2A and gate audits, and the selection script. At launch and on any resume, two hashes in the stage-2B manifest must match this record:

- `protocol_sha256` must equal the amended protocol hash.
- The canonical JSON hash of `code_sha256` must equal the runner code hash.

**Scope and monitoring**

The amended screen has 135 arm runs: 18 BP/EBD cells × 7 arms plus 3 random-backbone cells × 3 arms. The estimated runtime is 8–9 hours. `scripts/monitor_transfer_screen.py` provides a read-only live view. It is outside the runner's code hash, never opens the manifest the runner rewrites, and performs no evaluation.

**Outcome**

Stage 2B completed on 13 September 2026. Its manifest hashes match this record and its audit passed. Results are in [OCF_STAGE2B_RESULTS.md](OCF_STAGE2B_RESULTS.md).
