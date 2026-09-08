#!/usr/bin/env bash
# Run a tools/deepasa script in the DeepASA venv on GPU0 under oomguard, with the
# three out-of-repo environment fixes (Python headers for triton's runtime C
# helper, a libcuda.so dev symlink for its linker, FMA lowering of fp32 dots for
# sm_75). Usage: tools/deepasa/run.sh tools/deepasa/run_probe.py [args]
set -euo pipefail
S=<SCRATCH>/external
H=$S/pyhdr/extracted/usr/include
exec ~/bin/oomguard -m 10G -H 9G -n 15 -- env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 TF_CPP_MIN_LOG_LEVEL=3 \
  TRITON_F32_DEFAULT=ieee CPATH="$H/python3.12:$H" LIBRARY_PATH="$S/cudalib" "$S/venv_deepasa/bin/python" "$@"
