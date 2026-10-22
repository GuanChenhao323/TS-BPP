# K11 executor scripts (snapshot 2026-10-22, from 0414)

Copies of the scripts the executor ran on 0414 for the K11 batch (see ../../results/K11_HANDOVER.md §5, §7, §8).
Live versions: `/data/guanchenhao/ts_bpp/k7/` (`eval_suite_shm.sh`), `/data/guanchenhao/ts_bpp/k7/k11/` (`k11/*`).
- `tools/ksp11/gen_aug_demos.py`: the relocation-aug generator incl. `--open-loop-first` (live: `/home/guanchenhao/BPP_cvpr_k111f/tools/ksp11/`; not merged into the code branch).
- `implementation/ksp11/configs/ksp11_L2_regression_combination.yaml`: Combination copy of the L2 config (only name / suite changed; live in `BPP_cvpr_k111E`).
- `k11/aug_plumbing_v3.patch`, `k11/aug_plumbing_ksp9.patch`: the aug data plumbing applied on top of 8efa942 in `BPP_cvpr_k111E`.
Paths inside the scripts are absolute paths on 0414.
