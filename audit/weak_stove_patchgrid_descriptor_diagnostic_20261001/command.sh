set -eu
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=TS_BPP/implementation .conda/envs/bpp-cu128/bin/python -B TS_BPP/audit/weak_stove_patchgrid_descriptor_diagnostic_20261001/analyze.py
