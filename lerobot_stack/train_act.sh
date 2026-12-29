#!/usr/bin/env bash
# ACT training wrapper (design spec section 5, acceptance gate): LeRobot
# directly, ACT preset hyperparameters, no validation split (the gate is an
# in-sim rollout evaluation; held-out data would buy nothing the eval doesn't
# measure). MS1 only puts the STEPS=100 smoke through this script -- training
# proper is the next milestone -- but the defaults below are the real ones, so
# the smoke exercises the path a real run would take.
# push_to_hub=false: this host has no hub login and the policy is local-only.
# env=null (the default): lerobot-train skips env eval when cfg.env is None,
# so no --eval_freq juggling is needed.
# Tracking: Trackio, which replaced wandb in LeRobot 0.7. It is on by default and stays on this
# host (`.venv/bin/trackio show --project maker-arm-lab`). LeRobot's own default would sync the
# run to a private Hugging Face Space of the logged-in account: TRACKIO_PUSH=true asks for that.
# TRACKIO_ENABLE=false turns tracking off.
# CAVEAT carried over from openyam-lab's M3, and NOT re-established on this
# arm: in-distribution loss and the rollout gate rate were decoupled there (a
# checkpoint that halved serving-path action error scored worse on the gate),
# so these curves are a liveness/throughput/ETA instrument, not a
# checkpoint-selection one. MS1 runs no rollout gate at all, so nothing in this
# milestone re-tests it; the milestone that trains for real is what would.
# LeRobot keeps the checkpoints out of Trackio by default (trackio.disable_artifact). MS1's own
# train smoke measured this policy at 51,599,239 learnable parameters for a 197 MB
# model.safetensors, so the 10 saves of the default 100k steps would be ~2 GB of copies. They
# are already on local disk under "$OUT", which is where any later gate eval reads them from.
# The l1_loss of these curves is not comparable with that of the runs on LeRobot 0.5.1 (every
# milestone up to MS7k): ACT now averages it over the actions that are not padding, and 0.5.1
# divided the same sum by all of them. So its weight against the KL term grew with the padding.
# SAVE_FREQ: MS2 trains 600k steps with a checkpoint every 50k (the selection ladder
# reads 300k..600k), so the cadence is a knob; 10000 stays the default for smokes.
# tolerance_s=0.01: carried over unchanged from openyam-lab, where a v3.0
# dataset's video files concatenated many episodes into single files up to
# ~5278 s long, and float32's rounding error on timestamps that large (ULP
# ~4.9e-4 s) exceeded lerobot's 1e-4 default -- so its DataLoader workers hit a
# deterministic FrameTimestampError partway through every run. That length has
# not been re-measured on the Maker Arm dataset, which is much smaller. 0.01 s
# is kept because it is harmless at any size: it is still well under half a
# frame period (16.7 ms at the 30 fps convert_to_lerobot.py writes), so it
# cannot select the wrong adjacent frame. The MS1 train smoke is what
# re-validates that it does not break this dataset.
set -euo pipefail

# Token contract: TRAIN_OK on a run that completed, TRAIN_FAIL on every other
# exit. An EXIT trap is the mechanism, rather than an echo at the end of the
# script, because `set -e` leaves through paths a trailing echo would never
# reach -- the same "not every exit path is tokenised" defect found in
# scripted_grasp_check.py and policy_server.py.
# lerobot-train is therefore deliberately NOT exec'd: a process replaced by
# exec never runs its traps. The cost is that this shell stays as the child's
# parent, so a SIGTERM addressed to this PID alone would orphan lerobot-train;
# a signal to the process group (Ctrl-C, or the group kill a sweep uses)
# reaches both, which is how long runs on this host are actually stopped.
# TRAIN_LAUNCHED flips to 1 right before lerobot-train starts. emit_train_token() reads it to
# decide whether to write the action_space marker (see the ACTION_SPACE block below for why
# that write happens here and not before the launch, and why it never overwrites one).
TRAIN_LAUNCHED=0
GRIPPER_MODE="${GRIPPER_MODE:-binary}"

emit_train_token() {
    local status=$?
    # An existing marker is never overwritten: LeRobot refuses to train into an $OUT that
    # already exists, and it refuses after TRAIN_LAUNCHED is set, so a relaunch with a
    # different ACTION_SPACE would otherwise relabel an earlier run's checkpoints.
    if [ "$TRAIN_LAUNCHED" -eq 1 ] && [ ! -e "$OUT/action_space.json" ]; then
        { mkdir -p "$OUT" && printf '{"action_space": "%s", "gripper": "%s"}\n' \
            "$ACTION_SPACE" "$GRIPPER_MODE" > "$OUT/action_space.json"; } \
            || echo "train_act.sh: could not write $OUT/action_space.json" >&2
    fi
    if [ "$status" -eq 0 ]; then
        echo "TRAIN_OK out=${OUT:-unset} steps=${STEPS:-unset}"
    else
        echo "TRAIN_FAIL status=$status out=${OUT:-unset} steps=${STEPS:-unset}"
    fi
}
trap emit_train_token EXIT

cd "$(dirname "$0")"

STEPS="${STEPS:-100000}"
JOB_NAME="${JOB_NAME:-act_smoke}"
BATCH_SIZE="${BATCH_SIZE:-8}"
SAVE_FREQ="${SAVE_FREQ:-10000}"

# MS2 hardening (spec section 4): no dataset or output default. MS1's defaults pointed a
# bare invocation at the 63-episode MS1 dataset, which is exactly the corpus a 600k-step run
# must never be started on by accident; every real run names both explicitly.
if [ -z "${DATASET_ROOT:-}" ] || [ -z "${OUT:-}" ]; then
    echo "train_act.sh: DATASET_ROOT and OUT are required (no defaults since MS2)" >&2
    exit 1
fi
# The dataset must be the whole corpus the campaign was asked for, not the partial one a
# swept or breaker-stopped campaign leaves behind. LEDGER is the campaign's ledger.json;
# its "target" (recorded by generate_dataset.py) is compared against the dataset's own
# meta/info.json total_episodes. A ledger without "target" (MS1's) needs MIN_EPISODES
# set explicitly instead. Both checks are in python3 (stdlib) because the count is JSON.
if [ -z "${LEDGER:-}" ]; then
    echo "train_act.sh: LEDGER=<campaign ledger.json> is required" >&2
    exit 1
fi
python3 - "$LEDGER" "$DATASET_ROOT" "${MIN_EPISODES:-}" <<'PY'
import json, sys
ledger_path, dataset_root, min_override = sys.argv[1], sys.argv[2], sys.argv[3]
ledger = json.load(open(ledger_path))
if min_override:
    target = int(min_override)
elif "target" in ledger:
    target = int(ledger["target"])
else:
    sys.exit(f"train_act.sh: {ledger_path} records no target; set MIN_EPISODES explicitly")
info = json.load(open(f"{dataset_root}/meta/info.json"))
episodes = int(info["total_episodes"])
if episodes < target:
    sys.exit(
        f"train_act.sh: {dataset_root} holds {episodes} episodes, below the campaign target "
        f"{target}; refusing to train on a partial corpus"
    )
print(f"train_act.sh: dataset {dataset_root} holds {episodes} episodes (target {target})")
PY

# MS4 lever 2: the action space the dataset was converted in. The policy server reads the
# marker written next to the checkpoints and adds the measured joint position back for
# "delta", so the wire and the real arm keep receiving absolute joint targets. The marker
# itself is written by emit_train_token(), the EXIT trap, once lerobot-train has returned --
# not here. LeRobot's TrainPipelineConfig.validate() raises FileExistsError whenever
# output_dir already exists and resume is false, and this script never resumes, so creating
# $OUT before the launch would make every real run fail at startup. Writing from the trap also
# means a swept run that dies mid-training, or one stopped by a group SIGTERM, still leaves its
# marker next to whatever checkpoints it managed to save. A marker that is already there is
# left alone: the run that wrote it is the one whose checkpoints are in $OUT.
ACTION_SPACE="${ACTION_SPACE:-absolute}"
python3 - "$DATASET_ROOT" "$ACTION_SPACE" "$GRIPPER_MODE" <<'PY'
import json, pathlib, sys
root, wanted, gripper = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
marker = root / "meta" / "action_space.json"
recorded = json.loads(marker.read_text()) if marker.exists() else {}
space = recorded.get("action_space", "absolute")
mode = recorded.get("gripper", "binary")
if space != wanted:
    sys.exit(
        f"train_act.sh: action_space mismatch: {root} holds {space} actions, "
        f"ACTION_SPACE={wanted}"
    )
if mode != gripper:
    sys.exit(f"train_act.sh: gripper mismatch: {root} holds {mode} actions, GRIPPER_MODE={gripper}")
PY

TRAIN_LAUNCHED=1
.venv/bin/lerobot-train \
    --dataset.repo_id=youtalk/maker-arm-legosort \
    --dataset.root="$DATASET_ROOT" \
    --policy.type=act \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --output_dir="$OUT" \
    --job_name="$JOB_NAME" \
    --steps="$STEPS" \
    --batch_size="$BATCH_SIZE" \
    --num_workers=8 \
    --save_freq="$SAVE_FREQ" \
    --log_freq=100 \
    --tolerance_s=0.01 \
    --trackio.enable="${TRACKIO_ENABLE:-true}" \
    --trackio.project="${TRACKIO_PROJECT:-maker-arm-lab}" \
    --trackio.push_to_hub="${TRACKIO_PUSH:-false}"
