#!/usr/bin/env bash
# pi0.5 in the camera view of a rig whose cameras stand elsewhere than the simulator's, on Google
# Colab: the demonstrations of that view, and the reads of a policy in it. The training between the
# two is colab_train_pi05.sh (LORA, START=<the adapter to adapt>). Run it from a clone of this
# repository on the runtime, after drive.mount("/content/drive"):
#   DRIVE_DIR=/content/drive/Shareddrives/<drive>/<folder> bash lerobot_stack/colab_rig_view.sh data
#   ... CORPUS=<folder of the pi0.5 corpus> ADAPTER=<pretrained_model> ... colab_rig_view.sh read
#
# data   records HEAPS sparse heaps of ten parts with the scripted teacher, one process a heap, and
#        turns them into two nested pi0.5 datasets under $DRIVE_DIR: few/ (the first FEW heaps) and
#        full/ (all of them), about ten one-part episodes a heap. Both carry the corpus's
#        meta/stats.json: an adapter that goes on keeps the normalization it learned. A second call
#        records only the heaps that are missing in $WORK. Any GPU runtime does (the simulator
#        renders through EGL); the cores set the pace.
# read   merges ADAPTER into the base and reads it on DRAWS draws of 50 parts of the readiness suite
#        (scripts/readiness_suite.py) in each of ROWS: sim (the simulator's own cameras), rig (the
#        rig's frames as they are) and warp (the rig's frames taken back to the simulator's view by
#        a homography, exact for the desk plane alone). The payloads go to $DRIVE_DIR/reads/$TAG.
#        INITIAL: not run on Colab yet (2026-12-28).
#
# env: DRIVE_DIR and CORPUS (required), HEAPS (100), FEW (20), JOBS (the cores), SEED (20410000: heap
#      i records on run seed SEED + i and layout seed SEED + 5000 + i), WORK (/content/rig_view),
#      OVERHEAD (phone, stand, left, right or shelf: where the overhead camera stands, below),
#      VIEW and WARP_VIEW (the stress knobs of the rig's cameras in full, in its place), SPREAD
#      (1.5), TEACHER (none: more flags of the teacher), SCENE (the deep tray, "--wide_area" or
#      "--tray --tray_lean 45 --flat_tray"); for read
#      ADAPTER, TOKENIZER (the paligemma tokenizer folder), TAG, ROWS ("sim rig warp"), DRAWS (4)
# -> one RIG_VIEW_OK / RIG_VIEW_FAIL line.
set -euo pipefail

emit_token() {
    local status=$?
    if [ "$status" -eq 0 ]; then
        echo "RIG_VIEW_OK ${RESULT:-}"
    else
        echo "RIG_VIEW_FAIL status=$status ${REASON:-}"
    fi
}
trap emit_token EXIT
fail() {
    REASON=$1
    echo "colab_rig_view.sh: $1" >&2
    exit 1
}

MODE=${1:-}
[[ "$MODE" =~ ^(data|read)$ ]] || fail "usage: colab_rig_view.sh data | read"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO=$PWD
[ -d "${DRIVE_DIR:-}" ] || fail "set DRIVE_DIR to a folder that exists (Drive mounted?)"
[ -f "${CORPUS:-}/meta/stats.json" ] || fail "set CORPUS: no meta/stats.json in '${CORPUS:-}'"
HEAPS=${HEAPS:-100} FEW=${FEW:-20} JOBS=${JOBS:-$(nproc)} SEED=${SEED:-20410000}
WORK=${WORK:-/content/rig_view}
# INITIAL: the old arm's rig (2026-12-18). The wrist camera sat at (86.0, 3.3, -74.5) mm in
# link_007, against (30, 0, -118) mm in the simulator; its half turn about the optical axis is
# taken out in software, as a turn about the camera centre is exact. The overhead camera looks at
# x = 0.15 m on the desk, its frame turned so that the base is at the bottom: a phone on a tripod at
# (0.65, 0, 0.95) m, cropped to 42 degrees, or the kit's USB camera on the kit's camera stand at
# (0.65, 0, 0.597) m, cropped to 54 degrees, or that stand beside the arm (left is +y) at
# (0.25, +-0.55, 0.6) m, cropped to 40 degrees, or (shelf) the right one where it was measured on
# 2026-12-30.
OVERHEAD=${OVERHEAD:-phone}
CAMERAS="--wrist_offset=0,0,0,0.0033,0.0268,-0.0657"
case "$OVERHEAD" in
    phone) CAMERAS+=" --overhead_offset=-27.76,0,0,0.4879,0,0.2371 --overhead_fov_delta=-18" ;;
    stand) CAMERAS+=" --overhead_offset=-39.95,0,0,0.4879,0,-0.1159 --overhead_fov_delta=-6" ;;
    left) CAMERAS+=" --overhead_offset=-6.65,39.62,4.25,0.0879,0.55,-0.1129 --overhead_fov_delta=-20" ;;
    right) CAMERAS+=" --overhead_offset=-6.65,-39.62,-4.25,0.0879,-0.55,-0.1129 --overhead_fov_delta=-20" ;;
    shelf) CAMERAS+=" --overhead_offset=-10.05,-40.03,-6.5,0.1274,-0.5775,-0.0946 --overhead_fov_delta=-20" ;;
    *) fail "OVERHEAD is phone, stand, left, right or shelf, not '$OVERHEAD'" ;;
esac
VIEW=${VIEW:-$CAMERAS --native_view}
WARP_VIEW=${WARP_VIEW:-$CAMERAS --warp_back}
# more flags of the teacher, over the ones below: "--flow --descend_speed 2.5 --wrist_max_deg 45" is
# the one that stops only where the jaws close and open, with the wrist on one side
# "--part_looks --sparse_turned 0.4" adds bricks in any colour, white and clear ones too, and bricks
# that lie with the underside up or on the long side
TEACHER=${TEACHER:-}
# where the bricks lie. "--wide_area" is the bare desk, over about twice the tray's floor, with the
# boxes further out. "--tray --tray_lean 45 --flat_tray" is the tray printed for the rig
SCENE=${SCENE:---tray --tray_lean 30 --deep_tray}
SPREAD=${SPREAD:-1.5} # each episode's calibration error, on the demonstrations alone
export MUJOCO_GL=${MUJOCO_GL:-egl} PYTHONPATH=$REPO/source
LAB=${LAB_PYTHON:-$REPO/.venv/bin/python}
CONVERT=${CONVERT_PYTHON:-$REPO/lerobot_stack/.venv/bin/python}
mkdir -p "$WORK/shards"

setup() { # what the runtime lacks; each part once
    command -v uv > /dev/null || pip install -q uv || fail "cannot install uv"
    # the GPU driver ships libEGL_nvidia without the file that names it to libglvnd
    local icd=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
    if [ "$MUJOCO_GL" = egl ] && [ ! -f "$icd" ]; then
        mkdir -p "$(dirname "$icd")"
        echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}' \
            > "$icd"
    fi
    if [ ! -x "$LAB" ]; then
        export PATH=$HOME/.cargo/bin:$PATH # maker-arm-rs builds from git
        command -v cargo > /dev/null \
            || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null \
            || fail "cannot install the Rust toolchain"
        uv sync -q --group dev || fail "uv sync failed"
    fi
    "$LAB" -c 'import mujoco
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light/><geom size=\".1\"/></worldbody></mujoco>")
r = mujoco.Renderer(m, 32, 32); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r.update_scene(d); assert r.render().any()' || fail "MuJoCo cannot render with MUJOCO_GL=$MUJOCO_GL"
}

record() { # heap $1: the scene of the readiness suite, on the train split, at the teacher's pace
    local name
    name=$(printf 'rig_%04d' "$1")
    [ ! -f "$WORK/shards/$name.meta.json" ] || return 0
    # shellcheck disable=SC2086 # SCENE, TEACHER and VIEW are lists of flags
    "$LAB" scripts/mj_generate_batch.py --out_dir "$WORK/shards" --shard_name "$name" \
        --attempts 1 --num_envs 1 --run_seed $((SEED + $1)) --layout_seed $((SEED + 5000 + $1)) \
        --heap_k "${HEAP_K:-10}" --sparse_gap 0.035 --parts_split train --episode_draws \
        --gripper continuous --perceived $SCENE --desk_boxes 4 --deep_box_floor --release_lean \
        --carry_via --passenger_check --wall_band_cont \
        --descend_speed 3.0 --lift_hold_steps 10 --release_steps 10 --landing_steps 15 \
        --close_steps 25 --close_guard --abandon_cycle --end_at_done \
        $TEACHER $VIEW --camera_spread "$SPREAD" > "$WORK/shards/$name.log" 2>&1 \
        || rm -f "$WORK/shards/$name.hdf5" "$WORK/shards/$name.meta.json"
    tail -n 1 "$WORK/shards/$name.log" | sed "s/^/$name /"
}

convert() { # shards $2... into the LeRobot root $1, which grows if it exists
    local root=$1
    shift
    "$CONVERT" lerobot_stack/convert_to_lerobot.py --shards "$@" --root "$root" --split_cycles \
        --dagger --gripper continuous --context camera_box_target > "$WORK/convert.log" 2>&1 \
        || { tail -n 20 "$WORK/convert.log" >&2 && fail "the conversion into $root failed"; }
    grep CONVERT_OK "$WORK/convert.log"
}

publish() { # the LeRobot root $1 as the pi0.5 dataset $DRIVE_DIR/$2
    rm -rf "$WORK/vla_$2"
    "$CONVERT" lerobot_stack/derive_vla_dataset.py --src "$1" --out "$WORK/vla_$2" \
        | tee "$WORK/derive.log" | grep DERIVE_OK || { cat "$WORK/derive.log" >&2 && fail "derive $2"; }
    # how far this data leaves the range that the corpus maps to [-1, 1]
    "$CONVERT" - "$WORK/vla_$2/meta/stats.json" "$CORPUS/meta/stats.json" <<'PY'
import json, sys

new, old = (json.load(open(p)) for p in sys.argv[1:])
for key in ("action", "observation.state"):
    lo, hi = old[key]["q01"], old[key]["q99"]
    far = [
        max((a - n) / max(b - a, 1e-6), (m - b) / max(b - a, 1e-6), 0.0)
        for a, b, n, m in zip(lo, hi, new[key]["q01"], new[key]["q99"], strict=True)
    ]
    print(f"{key}: the 1 % to 99 % range leaves the corpus's by at most {max(far):.2f} of its width")
PY
    cp "$CORPUS/meta/stats.json" "$WORK/vla_$2/meta/stats.json"
    rm -rf "${DRIVE_DIR:?}/.tmp_$2" && cp -r "$WORK/vla_$2" "$DRIVE_DIR/.tmp_$2"
    rm -rf "${DRIVE_DIR:?}/$2" && mv "$DRIVE_DIR/.tmp_$2" "$DRIVE_DIR/$2"
}

data() {
    [ "$FEW" -ge 1 ] && [ "$FEW" -lt "$HEAPS" ] || fail "want 1 <= FEW < HEAPS"
    [ -x "$CONVERT" ] || bash lerobot_stack/setup_lerobot_env.sh || fail "no conversion venv"
    export -f record
    export LAB WORK SEED SCENE TEACHER VIEW SPREAD HEAP_K
    seq 0 $((HEAPS - 1)) | OMP_NUM_THREADS=1 xargs -P "$JOBS" -I{} bash -c 'record {}'
    local shards=() few=() rest=() i shard
    for ((i = 0; i < HEAPS; i++)); do
        shard=$WORK/shards/$(printf 'rig_%04d' "$i")
        [ -f "$shard.meta.json" ] || continue
        shards+=("$shard.hdf5")
        if [ "$i" -lt "$FEW" ]; then few+=("$shard.hdf5"); else rest+=("$shard.hdf5"); fi
    done
    [ $((10 * ${#shards[@]})) -ge $((9 * HEAPS)) ] && [ "${#few[@]}" -gt 0 ] \
        || fail "only ${#shards[@]} of $HEAPS heaps recorded: read $WORK/shards/*.log"
    rm -rf "$WORK/few" "$WORK/full" # the shards stay, so a second call converts them again
    convert "$WORK/few" "${few[@]}"
    cp -r "$WORK/few" "$WORK/full"
    convert "$WORK/full" "${rest[@]}"
    publish "$WORK/few" few
    publish "$WORK/full" full
    RESULT="data heaps=${#shards[@]} few=${#few[@]} out=$DRIVE_DIR"
}

merge() { # ADAPTER merged into the base at $1, serving 25 of its 50 actions a forward (MS7k)
    local pi=lerobot_stack/.venv-pi/bin/python base=$WORK/pi05_base start=$WORK/adapter
    local PI05_REV PALIGEMMA_REV
    eval "$(grep -E '^(PI05_REV|PALIGEMMA_REV)=' lerobot_stack/colab_train_pi05.sh)"
    [ -x "$pi" ] || bash lerobot_stack/setup_pi_env.sh || fail "no pi0.5 venv"
    # the server loads the gated tokenizer by name: from this cache, as colab_train_pi05.sh does
    export HF_HUB_CACHE=$WORK/hf_hub
    local repo=$HF_HUB_CACHE/models--google--paligemma-3b-pt-224
    rm -rf "$repo" && mkdir -p "$repo/refs" "$repo/snapshots"
    cp -r "$TOKENIZER" "$repo/snapshots/$PALIGEMMA_REV"
    printf %s "$PALIGEMMA_REV" > "$repo/refs/main"
    "$pi" -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download("lerobot/pi05_base", revision=sys.argv[1], local_dir=sys.argv[2])' \
        "$PI05_REV" "$base" || fail "cannot download lerobot/pi05_base"
    rm -rf "$start" "$1"
    cp -r "$ADAPTER" "$start"
    cp "$CORPUS/action_space.json" "$start/" 2> /dev/null \
        || cp "$CORPUS/../action_space.json" "$start/" || fail "no action_space.json by $CORPUS"
    set_json "$start/adapter_config.json" base_model_name_or_path "\"$base\""
    "$pi" lerobot_stack/merge_lora.py --adapter "$start" --out "$1" --device cuda \
        | grep MERGE_ || fail "the merge failed"
    set_json "$1/config.json" n_action_steps 25
}

set_json() { # key $2 of the JSON file $1 becomes the JSON value $3
    python3 -c 'import json, sys
doc = json.load(open(sys.argv[1]))
doc[sys.argv[2]] = json.loads(sys.argv[3])
json.dump(doc, open(sys.argv[1], "w"), indent=2)' "$@"
}

suite_args() { # the suite's supervisor flags with the client knobs $1, NUL between them
    python3 -c 'import sys
sys.path.insert(0, "scripts")
import readiness_suite as suite
args = suite.argv(suite.BASE)
args[-1] = " ".join([args[-1], "--retry_noise_at 20 --guard_margin 0.020", sys.argv[1]]).strip()
print("\0".join(args), end="\0")' "$1"
}

read_rows() {
    [ -f "${ADAPTER:-}/adapter_model.safetensors" ] || fail "set ADAPTER to a pretrained_model"
    [ -f "${TOKENIZER:-}/tokenizer_config.json" ] || fail "set TOKENIZER to the tokenizer folder"
    [[ "${TAG:-}" =~ ^[A-Za-z0-9_.-]+$ ]] || fail "set TAG, the name of the read"
    local row flags out merged=$WORK/merged args=() draws=${DRAWS:-4}
    merge "$merged"
    echo '{"runs": []}' > "$WORK/ledger.json"
    for row in ${ROWS:-sim rig warp}; do
        case "$row" in
            sim) flags= ;;
            rig) flags=$VIEW ;;
            warp) flags=$WARP_VIEW ;;
            *) fail "unknown row $row" ;;
        esac
        out=$WORK/reads/$TAG/$row
        mkdir -p "$out" "$DRIVE_DIR/reads/$TAG/$row"
        mapfile -d '' args < <(suite_args "$flags")
        # MS7k's serving of its candidate C, chunked at warp 1.0, on the suite's own seed
        HF_HUB_OFFLINE=1 python3 scripts/run_gate_eval.py "${args[@]}" --pi05 --n_action_steps 25 \
            --action_warp 1.0 --pi05_noise_scale 0 --pi05_still_noise_scale 1.0 \
            --pi05_jaw_noise_abs 1 --pi05_jaw_latch 15 --pi05_retry_noise_scale 1.0 \
            --checkpoint "$merged" --ledger "$WORK/ledger.json" --seed 20390000 \
            --processes "$draws" --lanes "$draws" --out_dir "$out" > "$out/supervisor.log" 2>&1 \
            || { tail -n 20 "$out/supervisor.log" >&2 && fail "the read of row $row failed"; }
        cp "$out"/eval_[0-9][0-9][0-9].json "$DRIVE_DIR/reads/$TAG/$row/"
        python3 - "$out" "$row" <<'PY'
import json, sys
from pathlib import Path

sys.path.insert(0, "scripts")
import readiness_suite as suite

reads = [suite.measures(json.loads(p.read_text())) for p in Path(sys.argv[1]).glob("eval_???.json")]
total = {k: sum(r[k] for r in reads) for k in ("parts", "lifted", "correct", "wrong")}
print(f"{sys.argv[2]}: " + " ".join(f"{k}={v}" for k, v in total.items()))
PY
    done
    RESULT="read tag=$TAG rows=${ROWS:-sim rig warp} out=$DRIVE_DIR/reads/$TAG"
}

setup
if [ "$MODE" = data ]; then data; else read_rows; fi
