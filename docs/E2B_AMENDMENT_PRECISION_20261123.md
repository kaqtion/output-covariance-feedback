# E2b / S amendment: float32 networks with float64 statistics (23 November 2026, before any E2b or S run)

**Change.** Every E2b and S config sets `"precision": "float32_stats64"`:
- network parameters and activations are float32 (TF32 disabled);
- the error signal, OCF's covariance statistics, DFA's and KP's feedback matrices, and all metrics stay float64.

The broadcast rules' weight pullback now runs in the layer's precision (`src/ebd_credit/feedback.py`). This is bit-identical for float64 models, so every earlier result and test is unchanged.

**Why.** On this GPU (RTX 5070), float64 throughput is a small fraction of float32. A timing run on bp_tiny (2 epochs each, under the same load) gave:

| Arm | float64 | float32 |
| --- | ---: | ---: |
| BP | 43.0 s | 21.2 s |
| OCF | 64.1 s | 32.4 s |
| Local losses | 64.3 s | 32.5 s |

That roughly halves the about 286-arm E2b + S queue. The 2-epoch accuracies differed by at most 0.5 points.

**Consequences, declared now:**
1. All E2b and S arms share one precision, so every comparison inside them is like for like.
2. E2b's BP arms on the backbones shared with Run A no longer reproduce Run A's float64 numbers bit for bit. Run A stays a separate float64 result and is not pooled with E2b.
3. Alignment diagnostics are float64-only and stay off, as E2b already declared.
4. The summary scripts re-evaluate each selected checkpoint on the training device in its own precision. Up to 2 differing predictions out of 10,000, from float32 rounding, are tolerated and recorded; anything more stops the summary.

Selection, arms, grids and readings are unchanged from [E2B_PROTOCOL_20261123.md](E2B_PROTOCOL_20261123.md).
