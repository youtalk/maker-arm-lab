#!/usr/bin/env bash
# LeRobot conversion venv, deliberately separate from the Isaac Sim venv.
# lerobot 0.7.1 requires Python >= 3.12 (the Isaac venv is 3.11).
set -euo pipefail
cd "$(dirname "$0")"
on_thor=false
if [[ "$(uname -m)" == "aarch64" && -e /etc/nv_tegra_release ]]; then
    on_thor=true
fi
# A JetPack shell profile exports LD_LIBRARY_PATH=/usr/local/cuda/lib64. That directory takes
# precedence over the torch wheels' RUNPATH, so JetPack's CUDA 13.0 cuBLAS shadows the venv's
# pip cuBLAS 13.1 and every GEMM raises CUBLAS_STATUS_INVALID_VALUE. The checks below run with
# it unset; the venv's python has to run the same way (env -u LD_LIBRARY_PATH).
if $on_thor && [[ ":${LD_LIBRARY_PATH:-}:" == *cuda* ]]; then
    echo "setup_lerobot_env.sh: warning: LD_LIBRARY_PATH=$LD_LIBRARY_PATH holds a CUDA" \
        "library directory, which shadows the venv's pip CUDA libraries and breaks every" \
        "CUDA op. This setup unsets it; run the venv's python with env -u LD_LIBRARY_PATH." >&2
    unset LD_LIBRARY_PATH
fi
# --clear rebuilds the venv on every run: a re-run after a partial failure starts clean, and
# the result is exactly what this script pins (an --allow-existing re-run would keep a stale
# package that an == pin still accepts, such as a +cpu torch). uv's cache makes the rebuild a
# relink, not a download.
uv venv --clear .venv --python 3.12
# MS5 serves the policy on the Jetson Thor (aarch64, CUDA 13, sm_110). PyTorch's own cu130
# index carries aarch64 wheels built with sm_110 kernels, and they declare their CUDA
# libraries (the nvidia-*-cu13 packages) as pip dependencies, so the venv needs no system CUDA
# library (and must not load one, see LD_LIBRARY_PATH above). The Jetson AI Lab SBSA build of
# the same version links against system NVPL (libnvpl_lapack_lp64_gomp.so.0) and cuDSS
# (libcudss.so.0), which JetPack does not ship and which need root to install. 2.10.0 and
# 0.25.0 are what the Thor was verified with, inside lerobot 0.7.1's bounds (torch 2.7 to 2.15,
# torchvision 0.22 to 0.29); the index's +cu130 local versions satisfy the pins. They go in
# first, so the lerobot install below finds them satisfied and keeps them.
THOR_INDEX="https://download.pytorch.org/whl/cu130"
if $on_thor; then
    uv pip install --python .venv/bin/python --index-url "$THOR_INDEX" \
        "torch==2.10.0" "torchvision==0.25.0"
    TORCH=()
else
    # as setup_pi_env.sh: a later torch has no wheel with sm_120 for the RTX 5090
    TORCH=("torch<2.12")
fi
# The training extra brings the dataset packages, accelerate and Trackio, which train_act.sh logs
# to by default.
uv pip install --python .venv/bin/python "lerobot[training]==0.7.1" "h5py>=3.10" pytest pyzmq \
    ${TORCH[@]+"${TORCH[@]}"}
.venv/bin/python -c "import lerobot, trackio; from lerobot.datasets.lerobot_dataset import LeRobotDataset; print('lerobot', lerobot.__version__, 'trackio', trackio.__version__)"
if $on_thor; then
    .venv/bin/python -c "
import torch
assert torch.cuda.is_available(), 'no CUDA device'
assert torch.cuda.get_device_capability() == (11, 0), torch.cuda.get_device_capability()
x = torch.ones(256, 256, device='cuda')
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'check', float((x @ x).sum()))
"
fi
