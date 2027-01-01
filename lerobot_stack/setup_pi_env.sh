#!/usr/bin/env bash
# pi0.5 venv (MS7j), separate from the ACT venv (.venv): lerobot 0.7.1 with the pi, training and
# peft extras. transformers and peft are the versions that colab_train_pi05.sh pins too. torch below
# 2.12 keeps a wheel with sm_120 for the RTX 5090. pyzmq serves policy_protocol.py from the shared
# server. --clear rebuilds the venv, so a run over the lerobot 0.6.1 one leaves nothing of it.
set -euo pipefail
cd "$(dirname "$0")"
on_thor=false
if [[ "$(uname -m)" == "aarch64" && -e /etc/nv_tegra_release ]]; then
    on_thor=true
fi
# As setup_lerobot_env.sh, which has the reason: JetPack's CUDA libraries shadow the venv's. Run
# this venv's python with env -u LD_LIBRARY_PATH too.
if $on_thor && [[ ":${LD_LIBRARY_PATH:-}:" == *cuda* ]]; then
    echo "setup_pi_env.sh: warning: LD_LIBRARY_PATH=$LD_LIBRARY_PATH holds a CUDA library" \
        "directory, which breaks every CUDA op of this venv. This setup unsets it; run the" \
        "venv's python with env -u LD_LIBRARY_PATH." >&2
    unset LD_LIBRARY_PATH
fi
uv venv --clear .venv-pi --python 3.12
TORCH=("torch<2.12")
if $on_thor; then
    # The torch that setup_lerobot_env.sh pins for the Jetson Thor, from the same index. It goes in
    # first, so the install below finds it satisfied and keeps it.
    uv pip install --python .venv-pi/bin/python --index-url https://download.pytorch.org/whl/cu130 \
        "torch==2.10.0" "torchvision==0.25.0"
    TORCH=("torch==2.10.0" "torchvision==0.25.0")
fi
uv pip install --python .venv-pi/bin/python "lerobot[pi,training,peft]==0.7.1" \
    transformers==5.22.2 peft==0.22.0 "${TORCH[@]}" pytest pyzmq
ON_THOR=$on_thor .venv-pi/bin/python -c "
import os
import lerobot, peft, torch, transformers
from packaging.version import Version as V
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
print('lerobot', lerobot.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'torch', torch.__version__, torch.cuda.get_arch_list())
if os.environ['ON_THOR'] == 'true':
    assert torch.cuda.is_available(), 'no CUDA device'
    x = torch.ones(256, 256, device='cuda')
    print('cuda', torch.version.cuda, 'check', float((x @ x).sum()))
raise SystemExit(0 if V(torch.__version__) < V('2.12') else 'torch must be below 2.12')
"
