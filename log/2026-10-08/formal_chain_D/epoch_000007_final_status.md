# TS-BPP Chain D formal training: final seven-epoch record

- Finished (UTC): `2026-10-08T09:34:02.381729+00:00`
- Run: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_refscaleD_chain311_7epochs_seed0_20261007_6gpu`
- Status: **complete_7_epochs**
- Updates: **30,478 / 30,478**
- Six-rank synchronization: **passed**
- Total wall time: **26.31 hours**
- Final checkpoint: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_refscaleD_chain311_7epochs_seed0_20261007_6gpu/checkpoints/latest.ckpt`
- Final checkpoint SHA-256: `455fff6ac21320505d6b31fa275a510d601de8c2e412699c88e740b86562af06`
- Checkpoint policy: **fixed final-epoch complete-model EMA**
- Complete state: `/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_refscaleD_chain311_7epochs_seed0_20261007_6gpu/training_state/epoch_000007`
- Independent manifest audit: **18 / 18 files matched size and SHA-256**

## Epoch metrics

| Epoch | Train avg | Validation | Match | Boundary | Locator | Progress | Selection | Action | End pre-clip grad |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.327632 | 0.251674 | 0.530042 | 0.525162 | 0.599612 | 0.635374 | 0.397013 | 0.022253 | 9.034 |
| 2 | 0.280972 | 0.221698 | 0.529793 | 0.548132 | 0.292392 | 0.640105 | 0.463545 | 0.020186 | 23.099 |
| 3 | 0.270310 | 0.214388 | 0.553791 | 0.560620 | 0.250282 | 0.601133 | 0.361582 | 0.017428 | 115.457 |
| 4 | 0.266122 | 0.220802 | 0.586334 | 0.560500 | 0.256496 | 0.606632 | 0.333799 | 0.019459 | 304.264 |
| 5 | 0.264494 | 0.219831 | 0.561464 | 0.563389 | 0.284747 | 0.582653 | 0.270202 | 0.020330 | 1.396 |
| 6 | 0.257170 | 0.210215 | 0.531872 | 0.575290 | 0.245918 | 0.572257 | 0.315158 | 0.017360 | 193.946 |
| 7 | 0.254029 | 0.207594 | 0.521282 | 0.574949 | 0.247921 | 0.560380 | 0.313111 | 0.016820 | 46.906 |

## Assessment

- Epoch 7 has the lowest aggregate validation objective: **0.207594**.
- Final validation action loss is **0.016820**; locator loss is **0.247921**; progress loss is **0.560380**; effect-match loss is **0.521282**.
- Boundary loss remains high at **0.574949**, above epoch 1. Aggregate objective improvement does not establish correct boundary learning.
- Final recent median update time was **2.996 s/step** (p90 **3.504 s/step**).
- Final recent pre-clip total gradient mean/median/max: **105.735 / 66.078 / 1279.798**.
- Verifier gradient remained small (mean **0.042764**, max **0.182419**). Evidence-encoder gradient was larger (mean **23.553**, max **159.926**).
- All sampled values were finite. No training method or frozen configuration was changed.
- Closed-loop task success and recovery remain unverified until fixed-model validation calibration and LIBERO evaluation are completed.

