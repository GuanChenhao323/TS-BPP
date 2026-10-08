# TS-BPP Chain D formal training: epoch 6 milestone

- Snapshot time (UTC): `2026-10-08T06:44:56.374322+00:00`
- Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_refscaleD_chain311_7epochs_seed0_20261007_6gpu`
- Completed epochs: **6 / 7**
- Current progress: **27268 / 30478 updates (89.47%)**
- Rank synchronization: **True**
- Latest complete state: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_refscaleD_chain311_7epochs_seed0_20261007_6gpu/training_state/epoch_000006`
- State boundary: `after_validation_ema_restore_and_counters`; next epoch: `6`; files recorded: `18`

## Epoch metrics

| Epoch | Train avg | Validation | Match | Boundary | Locator | Progress | Selection | Action | End pre-clip grad |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.327632 | 0.251674 | 0.530042 | 0.525162 | 0.599612 | 0.635374 | 0.397013 | 0.022253 | 9.034 |
| 2 | 0.280972 | 0.221698 | 0.529793 | 0.548132 | 0.292392 | 0.640105 | 0.463545 | 0.020186 | 23.099 |
| 3 | 0.270310 | 0.214388 | 0.553791 | 0.560620 | 0.250282 | 0.601133 | 0.361582 | 0.017428 | 115.457 |
| 4 | 0.266122 | 0.220802 | 0.586334 | 0.560500 | 0.256496 | 0.606632 | 0.333799 | 0.019459 | 304.264 |
| 5 | 0.264494 | 0.219831 | 0.561464 | 0.563389 | 0.284747 | 0.582653 | 0.270202 | 0.020330 | 1.396 |
| 6 | 0.257170 | 0.210215 | 0.531872 | 0.575290 | 0.245918 | 0.572257 | 0.315158 | 0.017360 | 193.946 |

## Current assessment

- Epoch 6 has the lowest aggregate validation objective so far: **0.210215**.
- Locator and action losses are at their best observed values, and progress and match recover relative to epochs 4-5.
- Boundary loss remains worse than at epoch 1, so the aggregate improvement does not establish correct boundary learning or closed-loop recovery.
- Recent median update time is **2.975 s/step** (p90 **3.585 s/step**).
- Recent pre-clip total gradient: mean **86.010**, median **56.958**, maximum **949.993**.
- Verifier gradient remains small (mean **0.042788**, maximum **0.167276**). Evidence-encoder gradient is larger (mean **18.313**, maximum **117.321**). The earlier Verifier-dominated failure has not reappeared, but the rising total gradient still requires monitoring.
- All sampled losses, gradient norms, and update rates are finite. No method or training configuration was changed.
- These training and validation losses do not establish task success, effect correctness, or recovery. Closed-loop evaluation remains required after the fixed final EMA is frozen.

