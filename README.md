# maker-arm-lab

maker-arm-lab teaches the [MakerMods Maker Arm](https://github.com/makermods-robotics/maker-arm-sdk) to sort a heap of mixed LEGO parts into boxes by class. The arm has 6 joints and a parallel gripper. The work happens in simulation first. A scripted teacher records demonstrations, imitation-learning policies train on them, and a gate scores every milestone against a bar that was set before the read.

The aim is sim-to-real. The simulation uses the vendor URDF and the arm's own joint coordinates. Thus a trained policy can run on the physical arm through the [maker-arm-rs](https://github.com/youtalk/maker-arm-rs) SDK.

## Results

Each milestone has a report in [`docs/`](docs/), and the reports keep the failed milestones too. The [milestone table](#milestones) lists all of them. These are the main results:

- MS3, six bricks into bins by color. After the port from Isaac Lab to MuJoCo, an ACT policy sorts 605 of 720 bricks (0.840) against a bar of 0.70.
- MS6, picking from a heap. An ACT policy stows 2759 of 3000 parts (0.920) from 50-part heaps, at 1.198 cycles per stowed part. The bar was 0.80.
- MS7, sorting from a perceived state. The loop decides only from what a real rig can sense: noisy part poses, and a hold that it reads from the jaw gap. The policy puts 5521 of 6000 parts (0.920) into the correct box, at 1.123 cycles per correct stow.
- MS7, a wider task. With 4 to 8 boxes, 8 classes, and round, LDraw and flat parts, the policy puts 5299 of 6000 parts (0.883) into the correct box.
- MS7, a vision-language-action policy. A π0.5 LoRA places 5126 of 6000 parts under real-arm serving, against 5073 for the best ACT policy (difference +53, standard error 44.15). The ACT policy is faster, at 332 to 344 correct stows an hour against 208 to 225.

## How it works

- The teacher. `core/oracle.py` decides the next goal. `OracleRig` turns each goal into a joint plan with a global IK solver from maker-arm-rs and a minimum-jerk walk. For a heap, the teacher also selects the target, synthesizes grasps from the part geometry and remembers the cells where a grasp failed.
- The policies. `lerobot_stack/` trains LeRobot ACT policies and π0.5 LoRAs, and serves them over ZMQ to the simulation clients.
- The loop and the grader. `core/loop.py` runs a heap episode. The policy drives each cycle, and a grader that sees the true state scores it. The loop itself reads only the perceived state, and a test enforces this boundary.
- Two backends. The Isaac Lab task stays at its MS3 features. The MuJoCo backend carries every milestone after MS3.
- The SDK. Gains, torque caps and the command clamp come from `maker_arm_rs.profile()` at import time. Thus every recorded action is a command that the real arm accepts. There is no fallback table, and a missing `maker_arm_rs` fails at import.

## What comes next

MS5 moves this system to the physical Maker Arm. A π0.5 policy puts up to six LEGO bricks from a shelf or a tray into their box there ([`ms5-first-sorting-runs.md`](docs/ms5-first-sorting-runs.md)). A full heap, other parts and a success rate come next. MS5 covers real sensing, which maps an overhead camera and a wrist camera to the simulator's views and to the perceived state. It also covers the control stack of maker-arm-rs: gravity compensation, admittance and a disturbance observer.

## Milestones

Two tracks run in this repository. The MA milestones prepare and identify the physical arm. The MS milestones build a sorting task in simulation and train policies on it. MS1 to MS4 sort six bricks into bins by color. MS6 and MS7 sort a heap of mixed parts into desk boxes by class. MS5 is the real-arm milestone, and it has no gate yet.

| Milestone | Task | Result | Report |
| --- | --- | --- | --- |
| MA0 | Bench preparation | A record. It was written before MS1 and not read again against it. | [`ma0-bench-prep.md`](docs/ma0-bench-prep.md) |
| MS1 | The LegoSort environment on Isaac Lab | Failed: the oracle sorts 30/50 = 0.600 against 0.70. | [`ms1-maker-arm-sim.md`](docs/ms1-maker-arm-sim.md) |
| MS2 | The first ACT training and rollout gate | Failed: 52/720 = 0.072 against 0.15. | [`ms2-act-gate.md`](docs/ms2-act-gate.md) |
| MS3 | The MuJoCo port and the corpus recipe | Passed: 605/720 = 0.840 against 0.70. | [`ms3-mujoco-gate.md`](docs/ms3-mujoco-gate.md) |
| MS4 | Corpus levers, then DAgger with the oracle as expert | Passed: DAgger round 1 reads 660/720 = 0.9167 against 0.90. | [`ms4-corpus-levers.md`](docs/ms4-corpus-levers.md), [`ms4-dagger.md`](docs/ms4-dagger.md) |
| MS5 | The heap loop and a learned policy on the real arm | No gate yet. In each of eight runs in a row a π0.5 policy put every 2x4 brick on the shelf into the right box, then five of six, and three of six when three bricks lay on their side. From a tray it put six of eleven and five of ten there, each in its first try. It saw no real picture in its training. | [`ms5-foundations.md`](docs/ms5-foundations.md), [`ms5-production-desk.md`](docs/ms5-production-desk.md), [`ms5-first-sorting-runs.md`](docs/ms5-first-sorting-runs.md) |
| MS6 | A teacher, then an ACT policy, for a heap of 50 mixed parts | Goal met: the teacher stows 0.933 of held-out parts, and the ACT policy stows 2759/3000 = 0.920 at 1.198 cycles per stowed part, against 0.80. | [`ms6-bare-desk-heap.md`](docs/ms6-bare-desk-heap.md), [`ms6-square-wrist.md`](docs/ms6-square-wrist.md) and the reports before them |
| MS7 | The heap sorted into 4 to 8 desk boxes by class. The loop reads only a perceived state, a classifier names each part, and a π0.5 policy runs beside ACT. | Passed with four boxes (5205/6000 = 0.868), with a perceived state (5521/6000 = 0.920) and with 8 classes (5299/6000 = 0.883). Failed on 150-part heaps (2522/3000 = 0.841) and in a head-to-head against the teacher. The π0.5 LoRA places 5126 of 6000 against 5073 for ACT, at about two thirds of its rate. | [`ms7-sorting.md`](docs/ms7-sorting.md) and the ten `docs/ms7*.md` reports after it |
| MA2 | A MuJoCo bench for the tracking controller | `BENCH_FAIL`: 8 of 10 bars pass. | [`ma2-tracking-bench.md`](docs/ma2-tracking-bench.md) |

## Layout

```
source/maker_arm_lab/
  robots/            frames.py (measured constants, isaaclab-free) + maker_arm.py (ArticulationCfg)
  actuators/         MIT-mode actuator; gains and caps from maker_arm_rs.profile()
  assets/            urdf_prep.py (Z-up derived URDF), GravityCompensatedArticulation
  core/              isaaclab-free logic: layout, oracle, global_ik, trajectory, grader (stowed,
                     checker), gate, trace, profile; heap teacher (parts, grasp, heap_oracle);
                     loops (batch_loop, eval_loop, dagger_loop, loop); desk_boxes, perception,
                     hold, torque, dynamics_model, overlay
  mj/                MuJoCo backend: env, scene, recorder, depth, context_names;
                     bench and bench_gate (the MA2 tracking bench)
  real/              MS5 real rig: env (RealEnv), arm (maker_arm_rs Tracking), perceive, sources,
                     camera_model, rig, pacing, frames, latency; ros.py is the only rclpy import
  tasks/manager_based/lego_sort/
                     Isaac env cfgs and the five task ids, mdp/, datagen, oracle_runtime
                     (OracleRig), vision
assets/vendor/maker_arm_description/   pinned copy of maker-arm-sdk urdf/maker_arm (+ VENDOR.md)
assets/parts/                          LDraw part hulls and studs as JSON (scripts/ldraw_parts.py)
assets/housing_mass_model.json         housing mass model for maker_arm_rs.Dynamics
assets/usd/                            generated maker_arm.usd, NOT committed
lerobot_stack/                         LeRobot venv: HDF5 conversion, policy protocol and server,
                                       ACT train wrapper, part classifier trainer
perception_stack/                      perception worker wire format (numpy + stdlib only)
scripts/                               setup, smokes, checks, generation, eval clients, supervisors
tests/                                 CPU-only pytest (no isaaclab import at collection time)
docs/                                  milestone reports
```

## Environment setup

This repository uses three separate environments. `uv run pytest` does not collect `lerobot_stack/`.

```bash
# Isaac Sim 5.1 + Isaac Lab v2.3.2 (Python 3.11) + the pinned maker_arm_rs wheel + this repo, editable
export ISAACLAB_PATH="$HOME/src/IsaacLab"
export OMNI_KIT_ACCEPT_EULA=YES      # the script refuses to accept NVIDIA's licence on your behalf
bash scripts/setup_isaac_env.sh

# LeRobot 0.7.1 (Python 3.12), for dataset conversion and training
bash lerobot_stack/setup_lerobot_env.sh

# CPU tests and lint (Python 3.12); this is what CI runs
uv sync --group dev
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

`uv sync` builds maker-arm-rs from git, so it needs `cargo`. The tests use MuJoCo's EGL backend unless `MUJOCO_GL` names another one. CI sets `MUJOCO_GL=disable`. Without a GL context, each render test skips.

Some tests run `maker-arm-cli` of the pinned maker-arm-rs revision (the `rev` in `pyproject.toml`). Install it in its own folder and name it in `MAKER_ARM_CLI`. The tests do not look on `PATH`, because `~/.cargo/bin/maker-arm-cli` can be the arm's daemon of another revision. Without `MAKER_ARM_CLI`, those tests fail with this command:

```sh
cargo install --locked --git https://github.com/youtalk/maker-arm-rs --rev <pin> --root ~/opt/maker-arm-cli-pin maker-arm-cli
export MAKER_ARM_CLI=~/opt/maker-arm-cli-pin/bin/maker-arm-cli
```

Activate the Isaac venv before every Isaac command below. Without it, `isaaclab.sh -p` fails with `python: command not found`:

```bash
source "$ISAACLAB_PATH/.venv/bin/activate"
```

The MuJoCo scripts need no Isaac. They run under the uv venv with `uv run python`.

## Simulation asset build

The Isaac simulator loads `assets/usd/maker_arm.usd`. This file is generated and git-ignored:

```bash
"$ISAACLAB_PATH/isaaclab.sh" -p scripts/convert_urdf_to_usd.py --headless    # CONVERT_OK
```

Run this once after you clone the repository. If `scripts/convert_urdf_to_usd.py`, `source/maker_arm_lab/assets/urdf_prep.py` or the vendored URDF changes, run it again. Nothing tests the freshness of the USD. A stale USD loads without an error and then behaves wrongly in the physics.

The vendored URDF is committed and is never edited. To vendor a new upstream commit, bump `PIN_SHA` in the script. Then run the script and the URDF test again:

```bash
bash scripts/vendor_maker_arm_description.sh
uv run pytest tests/test_urdf_validation.py
```

## Registered task ids

The last column shows what the `--task` default of each script selects. It comes from the scripts, not from the original spec. The two diverged at the move of the oracle. Since MS4 the Isaac task is frozen at its MS3 features and only gets smoke tests. Every new capability goes to the MuJoCo backend.

| Task id | Arm action | Cameras | Runs on it today |
| --- | --- | --- | --- |
| `MakerArm-LegoSort-v0` | clamped absolute joint position | none | `smoke_lego_sort.py` (default), `scripted_grasp_check.py` (default) |
| `MakerArm-LegoSort-IK-Rel-v0` | task-space delta pose (differential IK) | none | no check by default. It is registered and smoke-tested via `--task`. |
| `MakerArm-LegoSort-IK-Rel-Vision-v0` | task-space delta pose | wrist, overhead | no check by default. It is registered and smoke-tested via `--task`. |
| `MakerArm-LegoSort-Datagen-v0` | clamped joint position + vision + domain randomization + recorders | wrist, overhead | `generate_batch.py`, `release_envelope_check.py`, `oracle_check.py` (all three by default) |
| `MakerArm-LegoSort-Eval-v0` | clamped joint position + vision + eval terminations | wrist, overhead | `eval_policy.py`, and smoke-tested via `--task` |

In MS1 the oracle moved onto `core/global_ik.py`, and `Datagen-v0` moved with it from the IK-Rel action space to clamped joint position. The envelope and oracle checks moved with it. Thus the two IK-Rel ids no longer back a gate, although the spec first gave them one. They stay registered and smoke-tested, so the differential-IK path stays available and cannot break unseen. The dataset contract did not change: the recorded action stream was always the joint target after IK. See `docs/ms1-maker-arm-sim.md` section 4.3.

## Checks

Every GPU script prints one token line (`<NAME>_OK` or `<NAME>_FAIL`) and exits through `os._exit` with a real code. It does this on every exit path, argparse usage errors included. A tokenless exit is a defect.

```bash
# SMOKE_OK: joint/body counts, articulation root, Z-up base orientation
"$ISAACLAB_PATH/isaaclab.sh" -p scripts/smoke_usd.py --headless

# SMOKE_OK: the id constructs and steps, no NaN, tool axis within 30 deg of world -z
"$ISAACLAB_PATH/isaaclab.sh" -p scripts/smoke_lego_sort.py --headless [--task <id>] [--enable_cameras]

# the FK sweep that pinned HOME_JOINT_POS
"$ISAACLAB_PATH/isaaclab.sh" -p scripts/find_home_pose.py --headless

# GRASP_OK: hover / descend / close / lift, gated on pinch evidence
"$ISAACLAB_PATH/isaaclab.sh" -p scripts/scripted_grasp_check.py --headless

# ENVELOPE_OK: EXTEND convergence and RELEASE stow; one process per layout, 0..4
"$ISAACLAB_PATH/isaaclab.sh" -p scripts/release_envelope_check.py --headless --layout_index N

# ORACLE_OK: full sorts, every brick, every phase
"$ISAACLAB_PATH/isaaclab.sh" -p scripts/oracle_check.py --headless --trials 2

# ORACLE_OK: the same, exercising the HDF5 image streams
"$ISAACLAB_PATH/isaaclab.sh" -p scripts/oracle_check.py --headless --enable_cameras --with_cameras --trials 1
```

Run `release_envelope_check.py` as one process per layout and read the five tokens. Its single-process loop over the five layouts hangs after the second `gym.make`. The script fixes the pick at (0.20, 0.0) by design. Thus it samples `core.layout.SCATTER_MAX_RADIUS` at one azimuth only and does not give a second, independent test of that bound. If you change what it sweeps, sweep the tracking, not the IK feasibility.

## Data generation and conversion

One batch, for a probe or a smoke:

```bash
"$ISAACLAB_PATH/isaaclab.sh" -p scripts/generate_batch.py --headless --enable_cameras \
    --out_dir /tmp/batch0 --attempts 10 --num_envs 12 --probe        # BATCH_OK exported=<n> attempts=<m>
```

A full campaign runs generation and LeRobot conversion run by run. It keeps a ledger and a crash marker per run, so an interrupted campaign resumes without duplicate episodes. `generate_dataset.py` is stdlib-only `python3` and needs no virtualenv of its own. It launches `generate_batch.py` under `isaaclab.sh` (or `mj_generate_batch.py` with `--backend mujoco`) and `convert_to_lerobot.py` under the LeRobot venv. This host sweeps long background jobs, and `setsid` alone does not always prevent it. Daemonize the campaign:

```bash
setsid bash -c 'cd "$PWD" && python3 scripts/generate_dataset.py \
  --out_dir ~/data/maker-arm-ms1/work --dataset_root ~/data/maker-arm-ms1/dataset \
  --target 50 --attempts_per_run 50 --num_envs 12 --seed 20260905 \
  > ~/data/maker-arm-ms1/supervisor.log 2>&1' < /dev/null &
# per-run BATCH_OK, then CONVERT_OK, then CAMPAIGN_OK total=<n> runs=<m>
```

To continue an interrupted campaign, add `--resume`. If a run was killed between its conversion and its ledger entry, the campaign stops and does not duplicate the run.

A campaign reads the checkout for hours. Run it from its own git worktree, so that a branch switch in the main checkout cannot break it.

### MS4 corpus levers

MS4 adds a set of corpus levers. They are MuJoCo only, and the Isaac batch script accepts and ignores them.

- `--episode_draws` draws the bins, the lights and the cameras again at every episode reset, not once per run.
- `--frame_jitter` samples a small overhead-camera jitter again on every rendered frame.
- `--spatial_scale` multiplies the jitter of the camera pose and of `bin_x`, in the run draw and in every episode draw. `--spatial_scale 3.0` on `mj_eval_policy.py` or `run_gate_eval.py` scores a policy far outside its training distribution.
- `--context {none,camera,privileged}` on the same two scripts picks the extra channel that the env serves to the policy: the overhead camera pose or the six brick poses. It must match the checkpoint.

`mj_generate_batch.py` and `generate_dataset.py` take the first two flags. On the conversion side:

- `--context {camera,privileged,camera_box}` writes that channel into the dataset.
- `--no_images` drops both image features, for the privileged-state ceiling.
- `--action_space {absolute,delta_prev}` sets what the six joint columns of `action` hold. The trainer takes the same choice as `ACTION_SPACE`, refuses a dataset that disagrees, and records the choice next to the checkpoints.

One MS4 campaign is converted three times. Thus `generate_dataset.py --keep_shards` keeps every converted shard on disk, so the later conversions can read them.

### MS4 DAgger

MS4 round c2 adds DAgger with the oracle as expert. `scripts/mj_dagger_batch.py` rolls a policy out and lets the oracle rig take an env over on a trigger. There are five triggers:

- No jaw close for 400 steps.
- A jaw close far from every brick.
- Closed jaws with no pinch.
- A grasp center outside the workspace.
- A random trigger at a mean interval of 300 steps, which doubles each round.

A takeover runs one brick cycle from the state that the policy reached, then gives the env back. The recorder keeps only takeover frames. `obs/actor` holds the takeover ordinal of each kept frame. If a cycle does not stow its brick, its ordinal goes negative. `convert_to_lerobot.py --dagger --split_cycles` keeps the positive-actor cycles. The ceiling lanes of c2 record with `generate_dataset.py --no_cameras --context privileged --no_images`.

```bash
uv run python scripts/mj_dagger_batch.py --num_envs 12 --run_seed 1 --layout_seed 2 \
    --permutation 0,1,2,3 --episode_draws --frame_jitter --context camera \
    --server tcp://127.0.0.1:5700 --round 1 --out_dir /tmp/dag --shard_name proc_0
```

### MS6 heap

MS6 phase A adds a heap of mixed parts on the desk. It is MuJoCo only.

- `--heap_k K` on `mj_generate_batch.py` replaces the six bricks with K parts from a 29-part parametric catalog. The catalog holds bricks from 1x1 to 4x8, tall bricks up to 1x2x5, and 45-degree slopes with two or more studs along the run.
- Plates, tiles and round bricks left the catalog on 2026-09-18 (`docs/ms6-bare-desk-heap.md`). They stay constructible for replays. MS7e adds round, LDraw and flat families again behind `--families`.
- The parts drop in batches of five onto the bare desk and settle. They spread over the six-brick scatter zone in front of the arm and to its left and right. A part that slides out of the reach band stays there.
- `--parts_split {train,heldout,all}` picks the side of the stratified 20 percent held-out split, seeded by `--parts_seed`.
- Every part goes to one destination bin that is drawn per episode, and colors carry no meaning. The far wall of the bin is a 0.18 m backstop. It catches a part that slides off the tilted jaws at the release.

The teacher is `core/heap_oracle.py`. It ranks grasps on the part geometry (`core/grasp.py`) and takes the highest clear one. If no grasp clears, it takes the top-ranked one. It remembers failures per 5 cm cell. If a LIFT comes up with a part other than its target, the teacher carries that part to the bin.

A heap run exports every episode. `obs/actor` holds the ordinal of each pick cycle, negative for a cycle that did not stow. Thus `convert_to_lerobot.py --dagger --split_cycles` keeps the good cycles. `--dagger` also drops the success-attribute filter. A heap episode sets that attribute only after all its parts stowed. A heap run's `BATCH_OK` count therefore gives the episodes written, not the episodes where every part stowed.

The heap contexts are wider:

- `--context camera_box` writes the overhead camera pose and then the destination box pose as one 9-wide `observation.environment_state`.
- `--context camera_box_target` appends the 7-wide target row, for 16 in all. The row (`obs/context_target`) holds the center of the target part at the cycle start and the teacher's grasp. The grasp is the closing-axis heading as cos and sin, the width and the half height. The heap loop writes the row at selection, and the rig stashes it with the cycle part.

Heap shards also carry `obs/images/overhead_depth` (uint16 millimeters, 0 is a hole), `obs/target_part`, `obs/context_box`, a `parts` attribute and `initial_state/destination_bin`. The overhead image carries a white marker on the target part.

Two flags of `mj_generate_batch.py` change how the teacher moves. Both are off by default.

- `--flow` lets a leg start before the one before it has ended, so the arm stops only where the jaws close and open. Without it each leg runs from rest to rest. LIFT then walks at `--descend_speed` too.
- `--wrist_max_deg D` picks with the wrist roll at or under D degrees where a branch of the arm allows it. The jaws are the same after a half turn, so 45 loses no heading. Use it where the cable on the wrist has slack to one side only.

`scripts/heap_yield_read.py` sums a set of `*.meta.json` sidecars into the phase A read.

```bash
uv run python scripts/mj_generate_batch.py --out_dir /tmp/h0 --attempts 12 --num_envs 12 \
    --heap_k 50 --parts_split heldout --probe                          # BATCH_OK exported=12 attempts=12
python3 scripts/heap_yield_read.py --meta '/tmp/h*/shard.meta.json' --out /tmp/read.json   # YIELD_OK {...}
```

### Dataset schema

Both sides use this schema (spec section 4.2, `docs/ms1-maker-arm-sim.md`):

| key | shape | content |
| --- | --- | --- |
| `observation.state` | (7,) | 6 URDF joint angles [rad] + gripper opening fraction (0 closed, 1 open) |
| `action` | (7,) | 6 URDF joint targets [rad] + binary gripper (`>= 0` open, `< 0` close) |
| `observation.images.wrist`, `observation.images.overhead` | 224x224x3 | uint8 RGB |
| `observation.images.overhead_depth` | 224x224 | uint16 millimeters, 0 is a hole (heap shards) |
| `observation.environment_state` | (6,), (66,), (9,) or (16,) | only with `--context`. (6,) is the camera pose (x, y, z, roll, pitch, yaw). (66,) holds per brick the position, rotation, target and stowed mask. (9,) is the camera pose and the destination box (x, y, yaw). (16,) adds the target row. |

Under `--action_space delta_prev`, the six joint columns of `action` hold this frame's clamped target minus the previous frame's target. On the first frame of a sub-episode they hold the measured joints. The converter records the choice in `meta/action_space.json`. At inference the eval client sends its previous clamped command as the `anchor` array, and the policy server adds it back. Thus the wire and the real arm still carry absolute joint targets. Both sides refuse the c1 definition (`delta`, the target minus the measured joints of the same frame).

Under `--gripper continuous` (MS6 phase B and later), the seventh action column is the jaw gap in meters: `0.0` closed and `0.104825` open. The dataset names it `gripper_gap_m`. The `action_space.json` of the checkpoint and the server handshake carry `gripper`. Every corpus before phase B is `binary`.

To convert a shard by hand:

```bash
lerobot_stack/.venv/bin/python lerobot_stack/convert_to_lerobot.py \
    --shards /tmp/batch0/shard.hdf5 --root ~/data/maker-arm-ms1/dataset   # CONVERT_OK episodes=<n> total=<n> read=<n> skipped=<n>
```

## Evaluation and gating

`scripts/run_gate_eval.py` is the gate supervisor. It is stdlib-only `python3`. It starts one policy server under the LeRobot venv and N eval clients, then sums their payloads. A six-brick read (`--heap_k 0`) runs `mj_eval_policy.py`, or `eval_policy.py` on Isaac. A heap read runs `mj_eval_heap.py`. The seeds of a read must be disjoint from the ledger. If the policy, the inference configuration and every switch match, the supervisor reuses a cached `eval_NNN.json`.

The inference protocol depends on the task:

- Six-brick reads serve under the MS3 protocol, `--n_action_steps 1 --temporal_ensemble_coeff 0.01`.
- Heap reads serve open loop with no temporal ensembling. On the heap, the MS3 protocol read 0.1868 against 0.3230 open loop (`docs/ms6-heap-policy.md` section 6).
- Since `docs/ms6-target-context.md`, heap reads execute 50 actions per forward (`--n_action_steps 50`).

### The heap gate

The heap gate drives `scripts/mj_eval_heap.py` through `core/loop.py`. A `HeapOracle` selects each target, the policy drives, and the privileged grader ends the cycle. With `--oracle_driver`, the rig drives every cycle and the read needs no policy server.

```bash
uv run python scripts/mj_eval_heap.py --num_envs 1 --heap_k 50 --parts_split heldout \
    --run_seed 20261300 --layout_seed 20261310 --oracle_driver --out /tmp/preflight.json
python3 scripts/run_gate_eval.py --backend mujoco --checkpoint <pretrained_model> \
    --ledger ~/data/maker-arm-ms6/l/ledger.json --threshold 0.85 --max_cycles_per_stowed 1.3 \
    --seed 20261400 --processes 8 --num_envs 5 --heap_k 50 --parts_split heldout \
    --episode_draws --frame_jitter --context camera_box --gripper continuous \
    --n_action_steps 50 --out_dir ~/data/maker-arm-ms6/l/gate
python3 scripts/heap_cycle_census.py \
    --evals "$HOME/data/maker-arm-ms6/l/gate/eval_[0-9][0-9][0-9].json"   # CENSUS_OK {...}
```

`heap_cycle_census.py` sums the cycle census of a read. It gives how far each failed cycle got and the stows of parts other than the target. It also gives the first close distance on a continuous run and the step count per end reason.

The heap loop switches go to the client through `--client_flags '...'`. The supervisor lists each switch in `LOOP_SWITCHES`, so its cache refuses a payload read with other switches. `run_gate_eval.py` forwards the MS7e and MS7f switches directly.

### The hold census (MS7c)

A real arm has no contact sensors. `core/hold.py` reads the hold and the lift from three signals only: the measured jaw gap, the commanded jaw gap and the FK pick point. The loop runs this detector beside the contact truth on every step. With `--perceived` off, no decision reads the detector.

Each census row records `hold_detected`, `lift_detected`, `first_hold_at` and `first_held_at`. Each payload has a `hold_agreement` block. `mj_eval_heap.py --hold_trace PATH` also writes a per-step trace as gzipped JSON lines.

`scripts/hold_agreement.py` reports the agreement over a set of payloads, and it can replay the detector over traces at other thresholds. It tests the pre-registered bar. Precision and recall must be 0.95 or more for the hold and for the lift. The median first-hold offset must be 5 steps or fewer.

```bash
uv run python scripts/hold_agreement.py --payloads '/tmp/gate/eval_*.json'   # HOLD_OK or HOLD_FAIL {...}
uv run python scripts/hold_agreement.py --traces '/tmp/gate/*.trace.jsonl.gz' --stable 0.0004
```

### The perceived state (MS7c)

`--perceived` puts one boundary between the simulator and the decisions of the loop. The decisions read only the perceived state of `core/perception.py` and the hold detector.

- The selector ranks the detected parts.
- The target row, a frozen marker and the box row come from the detection of the target at selection.
- The end of a lifted hold ends the cycle: `placed` over a perceived box, `dropped` anywhere else. The step budget also ends it.
- At a lift, the box row follows the class drawn for the part between the jaws.

The grader, the tracker and the census still read the truth, so the numbers compare with MS7a.

`--noise_scales` sets a scale per perception knob (`pos`, `heading`, `size`, `box`, `miss`, `class`, or `all`). A scale of 0 turns that model off, and 1 is the nominal. `--contact_hold` is the pre-registered fallback: the stop flag of the serving rules reads the contacts again. `--perceived` needs `--desk_boxes`, `--gripper continuous` and a policy server. Each payload has a `perception` block. `run_gate_eval.py` forwards the three flags, and its cache refuses a payload read with other values.

```bash
python3 scripts/run_gate_eval.py ... --tray --desk_boxes 4 --tray_lean 30 --perceived --noise_scales heading=2
```

### The perception levers (MS7d)

MS7d adds nine levers to the MS7c protocol. Each lever has its own switch on `mj_eval_heap.py`, and every switch is off by default. All switches except `--hold_force` and `--force_cap` need `--perceived`. The passing read uses all nine (`docs/ms7d-perception-levers.md`).

| Lever | Switch | What it removes |
| --- | --- | --- |
| L1 | `--box_filter_xy` | the in-box re-picks |
| L2 | `--release_gap` | the dead steps of a slow release |
| L3 | `--marker_bias` | the lateral bias per episode, with a marker on the gripper |
| L4 | `--wrist_fix` | the bias and most of the noise at the grasp, with a wrist camera look |
| L5 | `--class_views` | the parts in a wrong box, with a third class view |
| L6 | `--hold_force` | the false holds, from the torques of the arm's own motors (`core/torque.py`) |
| L7 | `--force_cap` | finger presses of up to 45 N |
| L8 | `--rearm_hold` | the dead steps after a false or failed hold |
| L9 | `--box_walls` | the failed re-picks beside a desk box |

### The widened task (MS7e)

MS7e widens the task. These switches are in `core/batch_loop.py`, and `run_gate_eval.py` forwards them:

- `--box_draw N` draws the box count of each episode, uniform from 4 to N.
- `--families round,ldraw,flat` adds the round parts, the LDraw parts of `assets/parts/` and the flat parts (plates and tiles). Any family also turns on the eight classes.
- `--deep_box_floor` extends the collider of each box floor under the desk.
- `--carry_via` and `--passenger_check` are adopted teacher levers. `--thin_snap` and `--wall_band_cont` are adopted serving levers.
- `--snap_closed`, with `--pick_snap`, ends the landing hold once the measured jaw gap is under the served width plus a margin. It fixes the flat pinches that the hold detector misses (`docs/ms7e-flat-study.md`).

`scripts/ldraw_parts.py` builds the LDraw JSON files from LDraw `.dat` files. It needs the `ldraw` dependency group (CoACD and trimesh), so run it in a throwaway venv. The runtime reads only the committed JSON. `scripts/mj_part_table.py` drops one part at a time into the tray and reads whether the teacher lifts and stows it.

### Real-scale sorting (MS7f)

MS7f adds 150-part heaps, six categories over 66 kinds, a classifier trained on renders, and speed. Each switch defaults off, and off is MS7e. The supervisor refuses a switch that is not in `MS7F_READY`. The main switches:

- `--categories` sorts by the six categories over the drawn boxes. It needs `--box_draw`.
- `--deep_tray` raises the tray walls and drops every part at the start. `--tray_refill` fills the tray with a share of the heap and refills it between cycles.
- `--classifier PATH` reads a TorchScript category classifier on three views. `--lift_view_steps`, `--carry_votes` and `--passenger_drop` tune the views and the vote.
- `--missed_lift` reads a carry that the hold detector missed. `--cell_failure_cap 5` sets the failure cap of the perceived selector.
- `--action_warp 1.5` on the supervisor makes the policy server play each action chunk faster.
- `--pile_pgs` solves a large pile with PGS and every other island with Newton. It stays out of the reads, because its paired screen falls outside the parity tolerance. It serves only the renders.

The classifier is trained on rendered frames and loaded in-process by the heap client on the CPU. `lerobot_stack/policy_server.py` serves only the ACT policy.

```bash
# 1. Render the classifier's overhead, lift and carry views on teacher cycles: RENDER_OK
MUJOCO_GL=egl uv run python scripts/mj_render_set.py --out_dir /tmp/rs --num_envs 1 --heap_k 50 \
    --parts_split train --run_seed 20302000 --layout_seed 20302000 ...   # full flag list: its docstring
# 2. Write the perceived size beside each render file: SIZES_OK
uv run python scripts/render_set_sizes.py /tmp/rs/render_*.npz
# 3. Train the classifier and export TorchScript: CLS_OK
lerobot_stack/.venv/bin/python lerobot_stack/train_part_classifier.py \
    --train /tmp/rs/render_*.npz --read /tmp/c1/render_*.npz --out /tmp/cls/model_v1
```

`scripts/mj_stretch_run.py` is the MS7f stretch run. It chains rollouts on one env that never resets and serves a pool of `--heap_k` parts through the tray refill. It counts the interventions per 1000 parts (`STRETCH_OK`).

### Heap DAgger

`mj_eval_heap.py --dagger_dir` serves a heap and records the takeover frames only (MS7f wave 3). Convert with `--dagger --split_cycles --context camera_box --gripper <mode>`.

### Reads across hosts

`scripts/fleet.py` runs a campaign across hosts. It uses only the standard library. It reads the host table `<campaign>/hosts.json`, and the default campaign is `~/data/maker-arm-ms7`.

- `sync` puts the campaign worktree of every host on one SHA from GitHub and runs a fast test subset.
- `ship` copies a directory or a file with rsync and compares the file lists at both ends.
- `run` starts a logged job in the worktree of a host.
- `read` splits one gate read across hosts by their lane caps. It pulls the payloads into one new TAG directory, refuses a payload older than the read, and then runs the aggregate pass.
- `status` prints the last token line of every job log.

A payload records the checkpoint path as its policy id. Thus every path must be the same absolute path on every host.

```bash
python3 scripts/fleet.py sync --sha "$(git rev-parse origin/main)"             # SYNC_OK {...}
python3 scripts/fleet.py ship <dir> c:<dir> --streams 4                         # SHIP_OK {...}
python3 scripts/fleet.py run c <name> -- <command>                              # RUN_OK {...}
python3 scripts/fleet.py read --ckpt <abs pretrained_model> --tag <TAG> --seed 20261700 \
    --draws 0-11 --hosts c,a,b [-- <more run_gate_eval.py flags>]               # GATE_OK {...}
python3 scripts/fleet.py status                                                 # STATUS_OK
```

## Tracking-controller bench (MA2)

The bench tests the compliant tracking controller of maker-arm-rs (`maker_arm_rs.Tracking`) on an arm-only MuJoCo plant before the real arm runs it. `mj/bench.py` is the plant: the vendored URDF with gravity, a 1 ms step and the RobStride MIT law. `mj/bench_gate.py` holds the pre-registered scenarios and the ten bars. Two timing scripts run on the Jetson Thor under plain `python3`, with only stdlib and `maker_arm_rs`.

```bash
uv run --no-sync python scripts/mj_track_bench.py --out ~/data/maker-arm-tracking/gate-20260925.json   # BENCH_OK or BENCH_FAIL
python3 scripts/track_timing.py                     # Thor, T1: update() timing at 200 Hz; TIMING_OK
python3 scripts/track_soak.py --minutes 10 --rt 80:5  # Thor, T2: real 200 Hz loop, FIFO 80 on CPU 5; SOAK_OK
```

`scripts/export_housing_mass_model.py` wrote `assets/housing_mass_model.json` once. It needs trimesh: `uv run --no-sync --with trimesh python scripts/export_housing_mass_model.py`.

## Real arm (MS5)

`source/maker_arm_lab/real/` puts a real Maker Arm and its cameras behind the same env surface the heap loop already reads (MS5 design section 4.3), so `core/loop.py` and the served switches run unchanged on `RealEnv`. The arm runs `Tracking`, the SDK's contact-aware rung A, through `maker_arm_rs.Arm` (`real/arm.py`); the SDK refuses rung F, and the other bench rungs need a Python command every tick, so a real motor only turns on rung A until the owner rules on the rest. Perception is a separate worker over ZMQ (`perception_stack/perception_protocol.py`, the wire; `real/perceive.py`, the client), and the two cameras' latest frames are warped to the simulator's trained views by `real/camera_model.py`.

```bash
uv sync --group dev --group real     # adds PyYAML (rclpy) and opencv-python-headless (the wrist camera)
source /opt/ros/jazzy/setup.zsh      # zsh only; setup.bash silently drops PYTHONPATH there
```

The overhead camera is a USB camera or a phone. With the rig key `overhead_device` the loop reads that V4L2 device itself (`real/uvc.py`), undistorts each frame with `overhead_dist` and has no depth. Two cameras of the kit have the same name and serial number, so name them by their USB port (`/dev/v4l/by-path/...`), in `wrist_device` too. Calibrate the lens first, then the pose:

```bash
# The iPad shows checker.png and is held in front of the camera. Writes overhead_k, _size and _dist.
uv run python scripts/real_wrist_intrinsics.py --camera overhead --size 1920x1080 \
    --rig rig.json --rig_out rig_lens.json                           # WRIST_K_OK
# The iPad shows board.png and lies flat under the mounted camera. Writes overhead_pos and _quat.
uv run python scripts/real_calibrate_overhead.py --rig rig_lens.json \
    --rig_out rig_cal.json --report cal_report.json                  # CALIB_OK
```

A camera stand that bends moves the view. Then make a file of edges that stand still to the arm, from the picture that the pose was measured with, and name it in the rig key `overhead_ref`. Each look finds the edges again and corrects the camera's place. A `--band` is an area of the desk in the arm's base frame, x0,x1,y0,y1 in m and the height over the desk. Make the file again after each new calibration:

```bash
uv run python scripts/real_stand_reference.py --rig rig_cal.json --picture calibration.jpg \
    --out stand_ref.npz --band=0.33,0.47,-0.45,0.42 --band=0.05,0.40,0.27,0.46 \
    --band=-0.12,0.10,-0.16,-0.03,0.018 --check later.jpg            # STAND_REF_OK
```

Things that later stand on those edges make the look refuse a good picture. `--still stand_ref.npz` with new pictures in `--check` then keeps only the points that still show their edge. The camera needs no new calibration:

```bash
uv run python scripts/real_stand_reference.py --rig rig.json --still stand_ref.npz \
    --check look1.jpg look2.jpg look3.jpg --out stand_ref2.npz       # STAND_REF_OK
```

Without `overhead_device` the loop reads the overhead view and its depth from Conduit (MS5 design section 4.2, the Conduit design `2026-09-26-ar-aligned-depth` section 5): namespace `/conduit`, frame `camera_back_optical_frame`, and four topics, `camera/wide/image_raw/compressed` (JPEG), `camera/wide/camera_info`, `camera/wide/depth/image_raw` (16UC1 mm, 0 invalid) and `camera/wide/depth/camera_info`. `real/ros.py` is the only module that subscribes to them.

The rig key `parts` names the footprints that lie on the desk, `[[length, width], ...]` in m, for example `[[0.0318, 0.0158]]` for 2x4 bricks. A detection of another size is then no part. Without it a shadow that looks like a brick of another size can become a target.

`scripts/real_view.py` shows both USB cameras in Conduit, on the topics `/view/overhead/image_raw/compressed` and `/view/wrist/image_raw/compressed`, up to 5 pictures a second. For Conduit's 3D panel it sends the arm (`/robot_description`, `/tf`) and `/view/scene`, which holds the tray and the boxes and parts that the running program perceived last. With `--arm` the arm moves while its serve daemon runs. The viewer finds that daemon by itself and reads its status twice a second as a monitor, which cannot command the arm. With no daemon the panel shows the arm where the last daemon left it, or at its rest. The same status holds the winding temperature of each motor. The viewer sends them as `sensor_msgs/Temperature` on `/J1/temp` to `/J6/temp` and on `/jaw/temp`, for a plot panel. It sends no temperature without a daemon, because then nobody reads the motors. For the arm's real shape, run the [mesh helper](https://conduit.direct/robot-shape/) of Conduit once on the same host. It can run all the time beside the loop. While a program reads a camera, the viewer sends the copies that the program leaves in memory (`real/view.py`). While no program reads it, the viewer opens the camera itself, and lets go of it within a second when a program asks for it. It runs only on idle CPU time. A script that opens a camera without `real/uvc.py` must hold the same lock: `flock /dev/shm/maker_arm_camera_<name>.lock python3 script.py`, where `<name>` is the last part of the device path. It sends through the Zenoh router of `scripts/real_router.py` on port 7448, and Conduit connects to that address with the same domain ID. A device on one of the interfaces `--net` can only read, but every device there can see the pictures. On `tailscale0` the access rules of the tailnet decide who gets that far.

```bash
source /opt/ros/jazzy/setup.bash
taskset -c 1-4,6-13 python3 scripts/real_router.py --net wlP1p1s0 tailscale0 &   # Thor; ROUTER_READY
ROS_DOMAIN_ID=123 PYTHONPATH=$PWD/source:$PYTHONPATH taskset -c 1-4,6-13 \
    .venv/bin/python scripts/real_view.py --rig rig.json --arm   # VIEW_READY, at the end VIEW_OK
```

To keep both on, install the systemd user units `scripts/conduit-router.service` and `scripts/conduit-view.service` on the Jetson. They start at every boot, without a login, and again after each end. The viewer waits while a run is under way. The router ends by itself and starts again when the Wi-Fi gets a new IPv4 address, because it refuses every device that comes in through an address it did not see at its start. The units read the code from `~/src/maker-arm-lab-view`. After you change the code there or the link `rig.json`, restart the viewer.

```bash
ln -sfn <rig.json in use> ~/data/conduit-view/rig.json
cp scripts/conduit-*.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now conduit-router conduit-view
loginctl enable-linger                 # the user's services start at boot and stay without a login
journalctl --user -u conduit-view -f   # VIEW_READY, and a line for each camera that is lost
```

`scripts/real_buttons.py` makes the steps of the arm's script buttons in Conduit: the services `/arm/status`, `/arm/look`, `/arm/halt`, `/arm/serve`, `/arm/go`, `/arm/home` and `/arm/confirm`. `serve`, `go` and `home` only ask. The question names the version, which is the script that `~/data/conduit-view/arm` links to at the time of the press. The torque or the motion starts when `confirm` follows within 30 s. `halt` works at any time, also beside a running step. What the steps say is on `/arm/state`. A step goes on when the phone or this program is gone. The newest line comes again every second with the time. When that clock stands still, no button works. The services are closed to the network unless `real_router.py` runs with `--buttons <interface>`. Give it the home network only, never `tailscale0`: a person must stand at the e-stop. The other interfaces then get `halt` alone.

WARNING: With `--buttons`, every device on that network can move the arm, because nothing proves who presses. `halt` is no e-stop: the arm holds with its torque on, and a Wi-Fi loss takes the button away. In danger press the red button. Make sure that a person is at the e-stop from `serve` to the end of `home`.

```bash
ln -sfn ~/src/maker-arm-lab/scripts/real_steps/arm.sh ~/data/conduit-view/arm
systemctl --user start conduit-buttons@sim   # the simulated arm
```

```bash
# The sheet: where the operator places the four desk boxes, and which class goes to which box.
uv run python scripts/real_episode_sheet.py --seed 20265000 --episode 0 \
    --out ~/data/maker-arm-ms5/sheets/e000.json   # SHEET_OK, then the sheet as JSON

# The arm: the serve daemon of maker-arm-rs holds it, with PROFILE and MODEL of `maker-arm-cli export`
# and the arm's gripper map. Then walk from the folded rest to the policy's start pose.
maker-arm-cli serve --interface can0 --profile PROFILE --dynamics MODEL --gripper_map=A,B   # SERVE_READY
echo '[{"hold": 1.0}]' > hold.json
maker-arm-cli run --interface can0 --plan hold.json --profile PROFILE --marks walk.marks.json \
    --home 0,-0.156,0.149,0,0,0 --park -0.22,-1.54,2.03,-1.385,-0.03,0.05 --jaw 0.0398

# The heap gate client: one process runs one real episode under the MS7d served switches.
source /opt/ros/jazzy/setup.zsh
uv run python scripts/real_eval_heap.py --rig ~/data/maker-arm-ms5/rig.json --model MODEL \
    --sheet ~/data/maker-arm-ms5/sheets/e000.json --heap_k 10 --dilation 0.5 \
    --run_seed 20265100 --out ~/data/maker-arm-ms5/reads/e000.json   # EVAL_OK or EVAL_FAIL

# The same with a pi0.5 policy adapted to the rig's own cameras (lerobot_stack/colab_rig_view.sh).
# Its server first, on the merged checkpoint with n_action_steps 25 in its config.json:
lerobot_stack/.venv-pi/bin/python lerobot_stack/pi05_server.py --checkpoint <merged> \
    --noise_scale 0 --still_noise_scale 1.0 --jaw_noise_abs 1 --jaw_latch 15 \
    --retry_noise_scale 1.0                                          # SERVER_READY
uv run python scripts/real_eval_heap.py --policy pi05_rig --rig ...  # the rest as above

# The perception worker (perception_stack/setup_perception_env.sh builds its venv) serves the calls
# parts, boxes and wrist. Run the loop without lift:
perception_stack/.venv/bin/python perception_stack/worker.py --rig ~/data/maker-arm-ms5/rig.json   # WORKER_READY
uv run python scripts/real_eval_heap.py --without lift --policy pi05_rig --rig ...

# P7: the Conduit stream's stamp and photon latency methods.
uv run python scripts/conduit_latency.py stamp --seconds 300 \
    --out ~/data/maker-arm-ms5/p7/stamp.json
uv run python scripts/conduit_latency.py photon --on_cmd '<light on>' --off_cmd '<light off>' \
    --roi 900,600,1020,720 --cycles 30 --out ~/data/maker-arm-ms5/p7/photon.json   # LATENCY_OK
```

The rig's geometry and session settings are one JSON file, `real.rig.RigConfig` (`--rig`; the default is the nominal config). Five fields are placeholders a named step still measures: `overhead_pos`, `overhead_quat`, `wrist_rot` (the hand-eye rotation) and `wrist_device` wait on A2, and `tracking_params` waits on A1. `wrist_pos` is the wrist camera's position in `link_007`, of the same hand-eye fit, and `wrist_latency_s` the time from a wrist frame's exposure to its arrival. `overhead_k` and `overhead_size` may stay unset for a phone, because Conduit's camera info supplies them. `wrist_k` and `wrist_size` are not calibrated yet: unset, the wrist source expects the simulated 224x224 view, so a real UVC camera needs both set, or every frame of another size is dropped and the frame-age watchdog holds the arm. `PICK_FLOOR_MARGIN_M` in `real/env.py` and the gripper motor's linear angle-to-opening map in `real/arm.py` are placeholders the same way, on A0 and A1 respectively.

`real_eval_heap.py` never opens the CAN bus. It streams targets to the serve daemon (`real.arm.DaemonArm` over `maker_arm_rs.DaemonClient`), which must hold the arm already. The daemon has the joint signs, zeros, limits and caps of the arm in its profile, so the client and the policy speak URDF joint coordinates. The rig's `caps`, `calibration`, `gripper_map`, `rt` and `tracking_params` play no part there. Only one client at a time commands the daemon, so do not run the ROS 2 driver beside it. Before it sends a target the client refuses:

- a run with no `--model`. The loop reads the contact force as the motor torque that the model does not explain, so give it the file that the daemon runs with `--dynamics`.
- a rig JSON with no `jaw_open`, the position of one jaw with the jaws fully open (`maker-arm-cli status`, 0.0379 m on the first arm with the gripper map below). The simulator's jaws open to 0.0524 m. Up to 0.9 of the arm's travel a metre stays a metre, and the rest of the simulator's travel shrinks into the last tenth, so that fully open reads as fully open.
- an arm with a joint over 0.35 rad from the pose where every demonstration began. The walk above goes there. It is the simulator's start pose (`robots.frames.HOME_JOINT_POS`) in the first arm's own angles, that is less its `joint_zeros`. Its J4 of -1.237 needs a PROFILE whose `joints[3].q_lo` is set to -1.6 rad. The vendor's limit of -1.138 is not the arm's stop, which is at -1.752 (measured by hand; see the README of maker-arm-rs). With the vendor's limit the daemon clamps such a target, and lower ones of the policy. On this walk the pick point stays 8 cm or more over the plane of the base, lowest in the folded rest itself, and the hand stays under x 0.35 m (computed with the first arm's `joint_zeros`, not yet seen on the arm). Clear the space in front of the arm anyway.
- a motor at 50 C or more. At 55 C a run ends (`watchdog_hot`) with the arm held, and `arm.sh` folds it. The printed housing softens at 57 C.

The gripper map of the first arm is in `scripts/real_steps/gripper.json`, with two corrections that stay apart. `b_true` makes the reading true to the millimetre between the pads. `sim_under` takes 1.5 mm off, because the simulator shows a gripped part that much narrower than it is, and the policy learned that. With a map that read 2 mm too wide, the policy gripped a brick and never lifted it: it lifts only when the gap reads at least 0.8 mm under the part's width. `scripts/real_steps/gripper_map.py` prints the numbers for `--gripper_map` and writes the rig's `jaw_open`. Measure `b_true` again after any change of the gripper.

`scripts/real_steps/arm.sh` holds the steps of a run, one word per step:

```bash
export ARM_DATA=~/data/maker-arm   # profile.json, dynamics.json, rig.json, sheet.json, and arm.env with other names and flags
scripts/real_steps/arm.sh check    # the daemon's start-up test
scripts/real_steps/arm.sh look 2   # four boxes and two bricks? both cameras? moves nothing
scripts/real_steps/arm.sh serve    # the client loads, both cameras? then TORQUE ON, after a typed yes
scripts/real_steps/arm.sh go       # walk, jaws, the client, home, and the torque off
```

`serve` refuses over 45 C. `go` does everything up to the client in one go, because an arm that waits with the torque on gets warm: at the rest pose motor 3 by 4.8 C a minute, at the start pose motor 2 by 6 C a minute (the telemetry of 15 runs). An episode warms motor 3 by 1 to 2 C. After a normal end or a refusal the arm goes home by itself. After Ctrl-C or a watchdog it holds, and `home` folds it, up to 58 C. At the rest `home` takes the torque off and ends the daemon, for the same reason. Each step first asks the daemon where the arm is, and refuses out of its order. `serve` starts the client with `--wait_for FILE` before it asks for the torque: the client loads and waits for a picture of each camera, so a camera that hangs costs the motors no heat. A camera can hang and still open. `go` has the client look again before the walk, and the client takes the arm after the jaws. It then judges its first pictures by the rules of `look` (`real/shelf.py`) and refuses a shelf that is not ready. With a `look` and a client that started only then, the arm of the first runs held its start pose for 18 s before it moved. The client ends its episode, and the arm holds, when the step that called it is gone. `look` and `go` also take the number of bricks, and refuse any other. `look` names a brick that lies up to 30 mm beside the picking area, and measures how far the camera stand has moved. The client runs under `film.py`, which keeps five pictures a second of each camera and the answers of the perception worker in `$ARM_DATA/runs`. On a Jetson Thor set `CORES=0-4,6-13` in `arm.env`, and start the policy server and the perception worker under `taskset -c 0-4,6-13`: the daemon's loop runs on core 5. On the simulated arm there, 1 of about 368,000 of its periods then came over 0.5 ms late, and 5 of 80,000 without. `ARM_IF=sim` rehearses every step on the simulated arm. A person stands at the e-stop from `serve` to `release`.

The rig key `keep_in`, `[x_lo, x_hi, y_lo, y_hi]` in m in the arm's base frame, bounds the place of the whole hand. The client holds the arm and ends the run (`watchdog_reach`) before it sends a target that takes a corner of the hand outside. Set it where a wall or a display stands near the arm. A policy can ask for any place, and neither the policy nor the daemon knows of a wall. The check covers the hand with its camera mount and both jaws, not the cables and not the elbow. On the simulator's heaps the teacher's hand stays under x 0.36 m and within 0.28 m to each side.

The rig key `joint_zeros` holds six angles in rad, each joint's true angle less the angle that the arm reports. The client adds them to what it reads and takes them out of what it commands, and `scripts/real_register_base.py` adds them to its pairs. The daemon keeps the angles that its dynamics model was fitted on. The first arm's zeros are `[0, -0.0236, -0.0883, -0.0632, 0.0309, 0]` (`docs/ms5-production-desk.md`, section 5.6). A calculation with that section's model puts the arm 25 mm from a part that the overhead camera sees when the zeros are left out, and 2 mm with them (sideways, rms over the tray and the boxes, after the base registration). No real run has checked this. Give each arm its own zeros.

`--socket` names another daemon, for example one on the simulator (`maker-arm-cli serve --interface sim --persist --socket PATH`). `--arm sim` runs the SDK's simulator in the client's own process, with no daemon.

`--policy` names what the server serves, and the client refuses a server with other settings before it connects the arm. `act_s`, the default, is policy S in the simulator's nominal overhead view. `pi05_rig` learned the overhead view of a phone on a tripod at (0.65, 0, 0.95) m over the desk, looking back at x = 0.15 m. `pi05_stand` learned that of the kit's USB camera on the kit's camera stand, its lens at (0.65, 0, 0.597) m (`OVERHEAD=stand` of the script). `pi05_left` and `pi05_right` take that stand beside the arm (left is +y), its lens at (0.25, +-0.55, 0.6) m, for a desk with a wall ahead. One adapted policy can serve several of these views. The policy adapted to `pi05_rig`'s view put 574 of 600 parts into the right box in `pi05_stand`'s view with no more training (589 in its own), and 193 and 194 of 200 in the left and right views (197 in its own on the same draws). The frame is warped to the learned view and the marker is drawn through it. The rig's `overhead_pos` must be within 0.06 m of the learned place on each axis, and the frame must cover the view. A forward of pi0.5 takes 0.12 to 0.17 s on an RTX 5090 and 0.36 s on the Jetson Thor, and a refill runs up to two, so a tick that waited for one may take 0.9 s more than the 0.1 s cap. The arm holds its last row meanwhile.

The loop has three more looks: `marker` (how far the overhead camera's view has moved, from the gripper tag), `wrist` (a second look at the target from the wrist camera) and `lift` (the class of the part in the jaws). `--without` names the ones to run without. The switches `marker_bias`, `wrist_fix` and `class_views` then go off, and without `lift` a part goes to the box of the class that the overhead camera read. The worker's `parts` call finds the parts in the picture alone and takes each as one brick high, so it returns only the classes narrow and wide (`docs/ms5-production-desk.md`, section 8.1). The worker does not serve `lift` yet, and the client refuses it before it connects the arm unless `--without` names it. On the simulator, with the desk 44 mm under the base, the adapted pi0.5 stowed 537 of 600 parts without all three, against 576 with them. Most of the loss is missed grasps: the jaws close 3.3 mm off sideways, not 1.7 mm (medians). With `marker` alone it stowed 565, and 556 in a read with no height error in the camera, which is the rig's case. `wrist` alone gave 550 and 556. With twice the sideways error of the overhead camera `wrist` alone still stowed 559, and `marker` alone 539. The other parts lost there mostly went to a wrong box, for want of `lift`. All of these assume a camera bias of 2 mm, which no real frame has measured.

The worker takes the `wrist` look. When the jaws come within 40 mm of the target, sideways and over its top, the client sends the wrist frame, the camera's pose at the moment of the frame, and the target's centre and size from the overhead camera. The worker prompts SAM around that centre and returns the centre and the heading of the mask whose footprint has the target's sides within 4 mm, or nothing. Then the loop keeps the overhead camera's position. The look also takes out most of an error of the arm's own angles, because the camera sees the part from the tool. It needs `wrist_k`, `wrist_pos` and `wrist_rot` in the rig JSON. On recorded frames of single 2x4 bricks it missed under 4 % and read to 0.6 to 1.0 mm (`docs/ms5-production-desk.md`, 6.6).

The client takes the `marker` look itself. Fix an AprilTag 36h11 on the gripper where the overhead camera sees it, register the base with it (`scripts/real_tag_log.py`, then `scripts/real_register_base.py`, which writes `tag_offset`) and give its id as the rig key `tag_id`. At each selection the client compares the tag in the overhead frame with the place where the arm holds it, and takes the mean difference (x and y) off every part. It takes no look while the arm moves, because the frame is older than the joint angles. So the look removes a shift of the phone or the base since the registration. It does not remove an error that changes with the pose, for example wrong `joint_zeros`. The boxes keep the poses that the camera read. A tag that reads over 30 mm off ends the run with `watchdog_marker`: register the base again. The payload's `real.marker` holds the looks, the misses and the estimate.

A frame older than 300 ms (counted from its arrival) pauses the episode instead of ending it: the arm holds its last row, and the loop resumes once both cameras deliver a fresh frame, or holds and ends with `EVAL_FAIL reason=watchdog_frame` after a 2 s pause (`STALE_WAIT_S` in `real/env.py`). The payload's `real.stale_pauses` counts the pauses. Over the home Wi-Fi the Conduit stream drops past 300 ms about once every few minutes.

After the token the daemon still holds the arm, whatever ended the run: a finished episode, a watchdog, a Ctrl-C or a crash of the client. The motors heat up while it holds, J3 first. Support the arm and release it with the command that the client prints, `maker-arm-cli release --interface can0`. To walk it back first, use the `maker-arm-cli run` command above without `--home` and with the folded pose as `--park`.

`--release` counts only with `--arm sim`: `prompt` (the default) holds the arm until the operator types `RELEASE` or closes stdin, and a Ctrl-C at the prompt only re-asks; `now` disables the motors at once.

`RealEnv` is a blind scene (MS5 design section 4.3): it has no simulator truth, so its stowed/cycle metrics never fire and a payload's `real.graded` is always `false`. The payload is ungraded until the operator counts the boxes against the episode sheet.

## Training smoke

```bash
STEPS=100 OUT=~/data/maker-arm-ms1/train/smoke JOB_NAME=act-smoke \
  bash lerobot_stack/train_act.sh                                    # TRAIN_OK out=<dir> steps=<n>
```

The run is tracked with Trackio on this host only. `lerobot_stack/.venv/bin/trackio show --project maker-arm-lab` opens the dashboard. `TRACKIO_ENABLE=false` turns tracking off, and `TRACKIO_PUSH=true` syncs the run to a private Hugging Face Space of the logged-in account. LeRobot 0.7 replaced wandb with Trackio, so the runs before 2026-12-28 stay in wandb.

## License

This repository is under the Apache License 2.0 ([`LICENSE`](LICENSE)). Two vendored parts keep their own licenses: [`assets/vendor/maker_arm_description/`](assets/vendor/maker_arm_description/) (Apache-2.0, from the MakerMods SDK) and [`assets/parts/`](assets/parts/) (CC BY 4.0, from the LDraw parts library).
