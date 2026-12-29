#!/usr/bin/env bash
# pi0.5 venv (MS7j), separate from the ACT venv (.venv): lerobot 0.7.1 with the pi, training and
# peft extras. transformers and peft are the versions that colab_train_pi05.sh pins too. torch below
# 2.12 keeps a wheel with sm_120 for the RTX 5090. pyzmq serves policy_protocol.py from the shared
# server. --clear rebuilds the venv, so a run over the lerobot 0.6.1 one leaves nothing of it.
set -euo pipefail
cd "$(dirname "$0")"
uv venv --clear .venv-pi --python 3.12
uv pip install --python .venv-pi/bin/python "lerobot[pi,training,peft]==0.7.1" \
    transformers==5.22.2 peft==0.22.0 "torch<2.12" pytest pyzmq
.venv-pi/bin/python -c "
import lerobot, peft, torch, transformers
from packaging.version import Version as V
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
print('lerobot', lerobot.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'torch', torch.__version__, torch.cuda.get_arch_list())
raise SystemExit(0 if V(torch.__version__) < V('2.12') else 'torch must be below 2.12')
"
