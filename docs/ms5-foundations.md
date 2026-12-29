# MS5: real foundations

Date: 2026-10-16. This document pre-registers the arm sessions of the MS5 revision before any
powered session runs. Every rule below is fixed before its number exists. After a session, only
the Results section changes, and it sits below the pre-registrations. The design is the MS5
real foundations spec (claude-memory, `specs/2026-10-15-ms5-real-foundations-design.md`). "MS5
revision section N" below means a section of that spec.

Values marked `INITIAL` are placeholders. The owner can change them before session 1. After
session 1 starts, they are fixed.

## 1. Exposure steps (pre-registered 2026-10-16)

Amended 2026-10-16 before session 1.

Source: MS5 revision section 8.7. The twin step is gone. The steps run after the mock and
`SimArm` runs, which need no arm.

| Step | Arm state | Torque caps (`caps` in the rig) |
|---|---|---|
| 1 | One joint moves. The other joints hold. | 0.25 of the profile on all joints (`INITIAL`) |
| 2 | Full arm | 0.5 of the profile (`INITIAL`) |
| 3 | Full arm | Nominal profile caps |

A reduced cap can only lower the profile cap, never raise it. The rig's `caps` scale three keys
of the profile per joint: `tau_max`, `kp` and `kd`. The controller's error clamp `e_max` follows
kp so that the spring's largest torque, `kp * e_max`, stays the profile's: `e_max_j = 0.03 /
kp_scale_j` rad (0.03 rad is the SDK's default), written into the session's tracking
parameters (ruling R33). An explicit `e_max` in the parameters wins only where it does not
exceed that value. Without this rule a cap of 0.25 cuts the spring to a quarter while the
gravity feed-forward keeps its model error: on the bench, with the model at 0.65 of the plant's
mass, j2 ran 1.5 rad to its stop; with the rule it drifts 37 to 46 mrad. The reduced `tau_max`
still bounds the whole command.

Joint frame gate (ruling R32). The tracking controller's model (gravity, FK) works in URDF joint
coordinates. The only calibration the session accepts today is the identity, so the model reads
the motor frame's angles, and the profile's limits are the motor frame's too (j3 [3.882, 7.955]
rad against the URDF's [0, 3.14]; j5 and j6 disjoint). Until maker-arm-rs re-expresses the
limits through `direction` and `offset`, a session on the real arm runs only the SDK's hold
controller (`scripts/real_session.py --controller hold`: no model, PD at the start pose, every
tick logged), and `--controller tracking` is refused before connect. Every model-based step of
sessions 2 to 9 (gravity compensation, excitation, identification, deadband, jitter baseline,
the A/B) waits on that change. A real session also refuses an input that is not a terminal,
since the end of input releases the arm (ruling R34).

Promotion rule from one step to the next (`INITIAL`). All three must hold. Each names the
counter it reads:

- No fault bit on any motor during the step: `faults` of the `SESSION_OK` line (ticks with a
  fault bit), and no `SESSION_FAIL` with reason `fault`.
- Clamped ticks are under 1 % of the ticks: `clamped` over `ticks` of the `SESSION_OK` line.
- The 60 s hold drifts under 2 mrad per joint: `hold_drift` of `scripts/real_motion_read.py`
  (per joint, the mean q over the last 1 s of the hold less the mean over the first 1 s after
  the 1 s settle, absolute; the largest over the holds).

A step that fails the rule repeats at the same caps after the cause is found. It never promotes.

Standing conditions for every powered session (MS5 revision section 8.7):

- A person stays at the e-stop. The Thor runs no Kachaka or Autoware stack.
- The first gravity-compensation session starts with the arm physically supported.
- The observer compensation and the learned term pass through the clamp of `Tracking`. Each has
  its own per-joint output clamp and its own switch, off by default.
- The hold must survive the loop's worst tick, because motors disable themselves after 200 ms
  without frames (`CAN_TIMEOUT`).

## 2. Bring-up rules, session 2 (pre-registered 2026-10-16)

Amended 2026-10-16 before session 1.

Source: MS5 revision section 8.2. Under the joint frame gate of section 1, session 2 runs on the
hold controller.

- A 10-minute telemetry capture through the Rust stack has no fault and no dropped tick. It
  reads `faults` (zero), `dropped` (zero: ticks the 4000-tick rings lost between drains) and
  `late_ticks` (zero: gaps between consecutive logged ticks over 1.5 tick periods, 7.5 ms) of
  the `SESSION_OK` line and the log's attrs. `max_interval_s`, the largest such gap, is
  reported next to them, with no bar of its own.
- A 60 s hold drifts under 2 mrad per joint: `hold_drift`, as in section 1.
- The base registration is set so that FK agrees with the overhead camera's view of the gripper
  tag. Its RMS disagreement is reported in mm. There is no pass bar on it. It is the baseline.

## 3. The identification rule, sessions 3 and 4 (pre-registered 2026-10-16)

Amended 2026-10-16 before session 1.

Source: MS5 revision section 8.3.

- Data: ten excitation trajectories under reduced caps, logged by the telemetry ring. One run
  seed S = 20261016 (`INITIAL`, the owner can change it before session 3) writes them as
  `exc_00` to `exc_09`.
- Held-out set: `exc_08` and `exc_09` of that seed (`INITIAL`). The fit never sees them.
- Rule: the identified model's residual torque RMS is lower than the URDF model's on every
  joint, scored separately on two held-out groups, and both must pass: the held-out
  trajectories (`exc_08` and `exc_09`) and the held-out static poses (`static_00` to
  `static_02`, in `plan_heldout.json` with the two trajectories). The margin is 0: strictly
  lower. A joint whose two models' predictions differ by at most `TIE_NM` = 0.01 N m
  (`INITIAL`, session 3 reads the motors' torque resolution) on every sample of a group is
  reported as tied and not judged in that group: at a static pose j1 carries no gravity torque
  under any model, and the wrist joints very little, so a strict rule there reads only the
  torque noise. `scripts/real_ident.py` reports both groups, their tied joints and the
  verdict.
- `COND_MAX` is 200. A base-parameter regression whose condition number is above it is not
  accepted, and the excitation set is redesigned.
- The numbers, the margin (0), the seed and the held-out file indices go into the ledger before
  the fit.
- Reported, with no bar: the static error at the desk pose under each model, and the largest
  resistance torque while a person drags the arm with the admittance on.

## 4. The deadband rule, session 5 (pre-registered 2026-10-16)

Source: MS5 revision section 8.4.

- The deadband `tau_th` per joint is `K_DEADBAND` times the RMS of the observer's residual in
  free motion. `K_DEADBAND` is 4.
- Free-motion bar: over the fixed trajectory set, `yield_mm` is at most 0.5 mm.
- Push bar: a 5 N push at the tip, read on a scale, gives `yield_mm` of at least 2 mm.
- The push bar must still hold with the observer compensation on.

## 5. The jitter targets (to be written after session 3, before session 6)

Amended 2026-10-16 before session 1.

Source: MS5 revision section 8.5. The baseline runs on `Tracking` as it is on main, with the URDF
model. Session 5 and session 6 fill the baseline column. The target column is written after
session 3 and before session 6. No compensation number is read before the targets exist.

| Side | Metric | Unit | Baseline | Target |
|---|---|---|---|---|
| Motor | `tracking_rms` (q_r minus q during transport) | rad |  |  |
| Motor | `stop_sway` (peak to peak of q in the 0.5 s after a transport, trend removed) | rad |  |  |
| Motor | `hold_jitter` (std of q over a hold, after a 1 s settle) | rad |  |  |
| Motor | `free_residual_rms` (observer r in free motion) | N m |  |  |
| Tip | `tip_sway` (peak to peak of the gripper tag over the stop window) | mm |  |  |
| Tip | `flex_share` (variance share of tag motion that FK of measured q does not explain) | fraction |  |  |
| Tip | tip path error (the gripper tag against FK of q_r during a transport; read added before session 5) | mm |  |  |
| Contact | `yield_mm` (the admittance's shift of the reference at the tip: FK of q_r against FK of q_r less the offset; not the measured tip) | mm |  |  |
| Contact | `drag_resistance` (largest resistance torque while hand-guided) | N m |  |  |

A motor-side target is met on the worst joint: the largest value over the six joints must be at
or below the target (`free_residual_rms` included). A tip or contact target is met on the
pooled tip value. The tip path error needs the tag's offset registered on the gripper, so its
read is added before session 5, which is the first session that reads it.

## 6. The A/B rule and the timing bar (pre-registered 2026-10-16)

Amended 2026-10-16 before session 1.

Source: MS5 revision section 8.6.

Three arms run on the same held-out set and the same fixed trajectory set:

1. The identified model alone.
2. Arm 1 plus the observer compensation.
3. Arm 2 plus the learned residual (MLP).

Adoption rule, for each layer against the arm before it. All must hold:

- The layer meets the targets of section 5.
- No worse tracking (`tracking_rms`) and no worse tip sway (`tip_sway`).
- The 5 N push of section 4 still gives `yield_mm` of at least 2 mm.
- For the MLP only: `free_residual_rms` is also lower, compared as the RMS over the six joints
  (the section 5 target is still met on the worst joint).

A layer that fails is not adopted. The null result is recorded in the Results section.

Exposure for each layer: the bench plant first, with an injected unmodeled friction, then one
joint at low caps, then the arm under reduced caps, then nominal caps. Section 1 states the
promotion rule.

Timing bar: with both layers on, `update()` p99 is at most 100 us on the Thor. It is read with
`scripts/track_timing.py --params PARAMS.json --residual MODEL.json`, with the session's
observer parameters and the trained residual; its `residual_active_share` must be above 0, or
the read timed a residual that skipped every tick. A layer that breaks the bar is not
adopted, whatever its jitter gain.

## 7. The daemon path (amended 2026-11-29, before the first official read on the arm)

Source: the residual suppression design (claude-memory,
`specs/2026-11-29-residual-suppression-real-arm-design.md`, with its revision 1). The arm of
sections 1 to 6 never ran a model-based session: the joint frame gate of section 1 still
refuses it. The vendor firmware now runs the arm through `maker-arm-cli serve` under ROS 2.
This section moves the model-based work of sections 2 to 6 to that path. Where it differs
from a section above, this section wins. Every other rule stays as written.

Pilot runs came before this amendment, on 2026-11-29 (ledger
`~/data/maker-arm-ms5/control/README.md`). No number of theirs is an official read. They
gave four facts that this section uses:

- The low-speed pulse is a torque ripple of the motors that is fixed in the joint angle.
- The loop on `can0` runs at 178 to 196 Hz.
- The velocity feedback is coarse.
- J3 heats about 3 C per minute of torque.

### 7.1 The path, the log and the host

- The real arm runs under `real.launch.py` with the serve daemon. The lab does not open
  `can0`. The joint frame gate of section 1 stays: `scripts/real_session.py --controller
  tracking` is still refused on the real arm.
- `scripts/real_daemon_run.py` plays a session plan through `arm_controller` and writes the
  segment marks. The daemon writes every tick (`serve --telemetry`).
  `scripts/real_daemon_log.py` joins the two into the session log that the other scripts
  read.
- The host is the desktop. The timing bar of section 6 is read on the desktop, with the same
  100 us.
- Every arm runs the profile `real_profile_caps05.json` (caps 0.5) and the default
  `motion_ff`. This work does not promote to nominal caps.

### 7.2 The run protocol

- A person stays at the e-stop. Power-up: AC on with the e-stop pressed, wait about 30 s,
  then release it.
- Every launch sets `auto_park` false and `idle_home_s` 0.
- One run is one daemon life and at most 4 minutes of torque (`INITIAL`).
- Before a run starts, every motor must be under 45 C (`INITIAL`). If the plan is under 3
  minutes, the limit is 50 C. At 60 C (`INITIAL`) the run script cancels the goal.
- A run ends with a walk to a park pose near the folded rest, then `go_home`, then the
  release. A temperature stop walks to the park pose too. After any other cut the arm holds
  where it is, and the operator decides.
- A cut segment is not read. It is run again in a later run.
- Each ledger line gets its time from `date`.
- Before each run, the operator makes sure that the path of the hand is clear and that
  nothing hangs on the gripper (amended 2026-11-30, after a cushion touched the hand,
  Results). The bottle and its string go on the gripper only during the push prompt.

### 7.3 Bring-up (changes section 2)

- The telemetry rule is read on every run, not on one 10-minute capture: no fault and no
  dropped tick (`faults` and `dropped` are zero).
- `late_ticks` is reported with no bar. One tick is seven serial round trips on the bus.
  So the loop runs under its nominal 200 Hz, and many steps pass 7.5 ms. Every lab
  computation uses the measured tick times. `max_interval_s` is reported next to it.

### 7.4 Identification (changes section 3)

- The excitations are designed against the daemon's profile file, with ceilings of 1.8 rad/s
  and 3.6 rad/s^2 (the ROS joint limits are 2.0 and 4.0). The seed stays 20261016.
- Center `(0, -1.1, 1.4, -0.7, 0, 0)` rad and amplitude 0.3 rad (`INITIAL`). With them the
  condition number is 68.5. The lowest link origin is 0.068 m above the desk. No link origin
  comes closer than 0.306 m to the overhead camera. The design refuses a set that comes
  within 0.25 m of the camera (`--avoid`). The owner checks the swept volume on the rig
  before the first run.
- Each plan is cut into runs of at most 150 s of plan time (`INITIAL`). The fit reads the
  logs of all the fit runs.
- The identification runs carry no ripple lines. In a log of a run with ripple lines, the
  fit reads the motor torque less the ripple feed-forward (`trk/tau_rip`).
- Before the fit, a one-joint sweep at two `kp` values chooses `hold_steps`
  (`ident/fit.py`). The value goes into the ledger before the fit.

### 7.5 The deadband (changes section 4)

- The observer gain `k_o` is 10 and the yield corner is 0.5 Hz (`INITIAL`, the owner's
  choice of 2026-11-29). With the default `k_o` of 50, the velocity step of the feedback
  gives a deadband of about 2.9 N m on j2. A 5 N push cannot pass it.
- `K_DEADBAND` stays 4, read on the identified model's free-motion residual at that `k_o`.
- The 5 N push of section 4 is a known load (amended 2026-11-30, before the first run of
  arm 1). The operator hangs a mass of 0.50 to 0.53 kg on the gripper for 5 s: a 500 mL
  bottle of water. Its weight is 4.9 to 5.2 N, straight down. No scale reads the push,
  because the owner has no scale that reads 0.5 kg. The prompt of run A keeps its text, and
  the operator types the weight in N.
- The deadband gets a second term (amended 2026-11-30, after the first read of arm 1 failed
  the free-motion bar, Results). `tau_th` per joint is the larger of two values. The first
  is `K_DEADBAND` times the RMS, as before. The second is `PEAK_MARGIN` times the largest
  `|r|` of that joint in free motion. That value is `drag_free` of the motion read: the
  transports, stops and holds of the same runs. `PEAK_MARGIN` is 1.5 (`INITIAL`).
- The reason: the residual is not noise alone. It holds a friction error that changes sign
  with the direction of the motion, 0.2 to 0.35 N m on j3 and j4. It also holds the torque
  ripple of j4. In the slow sweeps its peaks pass 4 times the RMS.
- The two values come from the runs of the first read, the identified model with no
  deadband. The new arm 1 runs the fixed set twice. Both bars are read on those new runs.
- Both bars of section 4 stay.

### 7.6 The jitter table (changes section 5)

- The table gets one row: motor side, `slow_pulse`, in rad. It is read on a slow sweep of
  one joint. It is the size of the tracking error at the torque ripple lines of that
  joint's motor. The lines are 14, 28, 24 and 48 cycles per rotor turn, times the gear
  ratio. The read is in the joint angle, so it does not move with the sweep speed. Its
  target is met on the worst swept joint and the worst speed.
- The gripper tag does not exist yet. Until it does, the tip rows (`tip_sway`, `flex_share`,
  the tip path error) are not read. Their targets are not written and not judged.
- The baseline column stays the URDF model, run through the daemon.

The baseline and the targets (amended 2026-11-30). This table came after the baseline read
and the two repeats of arm 1. It came before any number of an arm with a layer. The owner
approved the target column. Each value is the worst joint.

| Side | Metric | Unit | Baseline | Target |
|---|---|---|---|---|
| Motor | `tracking_rms` | rad | 0.0151 (j6) | none |
| Motor | `stop_sway` | rad | 0.00099 (j2) | 0.0010 |
| Motor | `hold_jitter` | rad | 0.00016 (j3) | 0.0003 |
| Motor | `free_residual_rms` | N m | 0.521 (j2) | 0.26 |
| Motor | `slow_pulse` | rad | 0.0134 (j4) | 0.0045 |
| Contact | `yield_mm` | mm | 0 (no deadband) | the two bars of section 4 |
| Contact | `drag_resistance` | N m | not read | none |

- `slow_pulse` is the aim of this work. Its target is one third of the baseline. A pilot
  with ripple lines came before this table, and its worst sweep read about 2.7 mrad. So
  the target was written with that number known.
- `stop_sway` must stay at or under the baseline.
- `hold_jitter` is at the step of the encoder. The two repeats of arm 1 read 0.00021 and
  0.00015 rad. A target at the baseline can fail on that change alone, so the target is
  0.0003 rad.
- `free_residual_rms` must keep the gain of the identified model. The target is half of the
  baseline. Arm 1 reads 0.212 N m.
- `tracking_rms` gets no target. Its worst joint is j6, and the value is a static offset.
  While the other joints move, j6 stays where its friction stopped it: 14.4 mrad off in
  the baseline run, and 15.7 and 0.2 mrad off in the two repeats of arm 1. No layer decides
  that value. The no-worse rule of section 7.8 still reads `tracking_rms`, pooled at the
  tip.
- `drag_resistance` gets no target. The daemon path has no hand-guided run.
- The repeat spread of arm 1 is the tolerance of section 7.8. For `tracking_rms` it is
  0.024 mm (2.291 and 2.316 mm at the tip). For `stop_sway` it is 0.002 mm (0.520 and
  0.518 mm). For `slow_pulse` it is 0.00012 rad (0.01270 and 0.01282 rad).

### 7.7 The fixed trajectory set

- Run A: one 60 s hold, transports of J1, J2 and J3 with a stop after each, and the push
  prompts of section 4.
- Run B: a 10 s hold, then slow sweeps of every joint about the SRDF `work` pose, 0.2 rad
  each way, at 0.05, 0.15 and 0.25 rad/s (`INITIAL`). Their labels start with `slow_`.
- `scripts/real_fixed_set.py` writes both plans.
- A read pools the logs of both runs. An arm that ran the set more than once pools all its
  runs. The reads of two arms must hold the same labels, each as often per run of the set.

### 7.8 The A/B rule (changes section 6)

The arms are four. Each differs from the one before in one layer:

1. Arm 1: the identified model with the deadband of 7.5.
2. Arm 1r: arm 1 plus the ripple lines (maker-arm-rs `TrackingParams.ripple`).
3. Arm 2: arm 1r plus the observer compensation.
4. Arm 3: arm 2 plus the learned residual (MLP).

The adoption rule of section 6 applies to each layer against the arm before it, with these
changes:

- "No worse tip sway" becomes no worse `stop_sway` and no worse `slow_pulse`.
- "No worse" has a tolerance, because a worst-joint value moves from run to run. The earlier
  arm runs the set twice before the later arm runs. If a metric of the later arm rises by at
  most the spread between those two repeats, it is no worse.
- Each A/B interleaves its two arms: earlier, earlier, later, earlier, later. The reads of
  one arm are pooled.
- The ripple coefficients come from the 0.05 rad/s sweeps of a run B of arm 1. The fit reads
  the part of the motor torque that repeats with the angle. Only legs at 0.06 rad/s or
  slower enter the fit. `ripple_lead` is 0.008 s (`INITIAL`). An arm with ripple lines is
  never judged on the run that gave its coefficients.
- A motor power-up can move a line (j1 moved by 37 % and 20 degrees in the pilot). So after
  each power-up a new run B of arm 1 is fitted before an arm with ripple lines runs.
- Exposure: the "one joint at low caps" step is replaced, because no layer can run on one
  joint alone. The layer's own clamp bounds its torque: 0.5 N m for the ripple lines,
  `tau_th` for the observer compensation and `out_max` for the MLP. The first run of each
  layer is run B, and it is read before run A runs. The bench step stays first.
- If the trained model does not beat the zero model on its validation rows, arm 3 does not
  run.

### 7.9 The static group reads the models at rest (amended 2026-11-29, after the first verdict)

The first identification verdict on this path failed (Results). The held-out trajectories
passed on every joint. The held-out static poses failed on j1, j5 and j6. The owner chose
this change and a new held-out run.

- Cause: the rule of section 3 read both models at the measured velocity. At a held pose
  the reported velocity is never zero, because it has a step of 0.016 or 0.0215 rad/s. On
  such a velocity a friction law predicts a torque that flips sign. The URDF model has no
  friction, so it predicts none.
- Change: the static group reads each model at rest, with zero velocity and zero
  acceleration. So at a static pose a model predicts its gravity torque. The tracking
  controller does the same: its friction feed-forward reads the reference velocity, which is
  zero at a held pose.
- The trajectory group, the margin of 0, `TIE_NM` and the fit do not change. The fit logs
  stay those of 2026-11-29 (`exc_00` to `exc_07` of the seed 20261016). `hold_steps` stays
  `none`.
- The second verdict is read on a held-out run that nobody has read: `exc_08`, `exc_09` and
  `static_00` to `static_02` of the seed 20261130, with the same center, amplitude and
  ceilings. The held-out run of the first verdict is not read again for a verdict.
- This change came after a failed verdict. The Results section keeps the first verdict.

### 7.10 Identification with the ripple lines on (amended 2026-11-29, after the second verdict)

The second verdict failed on j4 at the static poses (Results). The torque at a held pose
holds the motor's torque ripple, and section 7.4 identified with no ripple lines. The owner
chose a third attempt the same evening, with the ripple handled first. This section fixes
it before any of its numbers exists.

- A ripple-map run comes first, under the URDF model with no ripple lines. Each joint in
  turn sweeps 0.3 rad each way about the excitation center at 0.05 rad/s.
  `scripts/real_ripple_fit.py` fits the lines of section 7.8 on it. `ripple_lead` is
  0.008 s.
- The identification runs carry those lines. This replaces the fourth point of section 7.4.
  The fit and both held-out reads take the motor torque less the ripple feed-forward
  (`trk/tau_rip`). That holds for the identified model and for the URDF model alike.
- All runs of this attempt are in one motor power-up. If the power cycles, the map run and
  every run after it start again.
- The fit runs record `exc_00` to `exc_07` of the seed 20261016 again, with the lines on.
  The held-out run is `exc_08`, `exc_09` and `static_00` to `static_02` of the seed
  20261201. No earlier log is read for this verdict.
- The rule is that of section 7.9: both groups, margin 0, `TIE_NM` 0.01, the static group at
  rest. `hold_steps` stays `none`.
- If the daemon refuses the fitted lines, or the rule fails, the attempt ends. No further
  attempt runs that evening.

### 7.11 Identification with the acceleration of the reference (amended 2026-11-29, after the third verdict)

The third verdict failed on j4 of the trajectories (Results). A study of the logs of the
three verdicts found the cause. The study is a diagnostic. It is not a verdict.

- The fit took the acceleration from the velocity feedback. On the excitation ticks that
  acceleration has an RMS of 0.92 to 1.89 rad/s^2. The acceleration of the reference has an
  RMS of 0.41 to 0.55 rad/s^2. Thus 82 to 95 % of the measured acceleration is noise.
- With that noise the inertia columns of the fit explain nothing. The bodies come out
  unphysical, and the fit grows the ridge on the wrist bodies by 100 to 1000. Their first
  moments then stay near the URDF values. That left a mean residual of -0.20 N m on j4.
- A synthetic log with 0.06 rad/s of velocity noise shows the same failure with no arm.

The change is one line of the method. `ident.fit.free_motion_ticks` takes the acceleration
from the second central difference of `trk/q_r`, the reference that the controller tracks.
The fit and both held-out reads take that acceleration, for the identified model and for
the URDF model alike. Nothing else in the fit changes.

This section fixes a fourth attempt before any of its numbers exists.

- The attempt runs on a later day than 2026-11-29, in one motor power-up. It follows the
  procedure of section 7.10: the ripple-map run, the lines, then the identification runs
  with the lines on.
- The fit runs record `exc_00` to `exc_07` of the seed 20261016 again. The held-out set is
  `exc_08`, `exc_09` and `static_00` to `static_23` of the seed 20261202. The second
  addition below gives the reason for 24 static poses.
- No log of 2026-11-29 is read for this verdict. Those logs chose the change.
- The rule is that of section 7.9: both groups, margin 0, `TIE_NM` 0.01, the static group at
  rest. `hold_steps` stays `none`.
- If the daemon refuses the fitted lines, or the rule fails, the attempt ends. No further
  attempt runs that day.

A second addition came on 2026-11-30, before any number of the fourth attempt. A diagnostic
run of 2026-11-29 read a plan that no fit and no verdict used (seed 20261203). It is not a
verdict.

- On the trajectories the change did what the study said. The identified model read
  0.150 N m on j4 against 0.209 N m for the URDF model. With the acceleration of the
  velocity feedback the same data read 0.274 N m against 0.214 N m.
- The static group failed on j4, 0.180 N m against 0.111 N m. The torque of j4 at rest
  scatters about the gravity torque of the identified model by up to 0.25 N m, in both
  directions. That is the stiction of the joint. The error of the URDF model on j4 at those
  poses has the same size. Three poses cannot separate the two models on j4.
- So the held-out set holds 24 static poses (`scripts/real_excitation.py --static_poses
  24`). The held-out runs are the three that `--run_s 150` cuts, in the one power-up of
  the attempt.
- The rule and its reader do not change. The static group is the RMS over every static
  sample, with both models at rest.

### 7.12 The ripple lines fade at rest (amended 2026-12-01, after the A/B of the ripple layer)

The A/B of the ripple layer failed on `tracking_rms` and on `hold_jitter` (Results). A study
of its logs and of the held-out logs of section 7.11 found the cause. The study is a
diagnostic. It is not a verdict.

- The lines do not push alone at rest. They cancel a real ripple there. The held-out runs
  of the fourth identification attempt hold 30 holds at rest with the lines on. Lines that
  push alone give a spring torque at rest of minus the line torque, a slope of -1. On j4
  the fitted slope between the two torques is +0.52, and on j6 it is +0.36.
- With its ripple cancelled, j4 stops where its static friction holds it. Near the end of
  the walk to the work pose it stops while its reference still moves at 0.03 rad/s. It then
  rests 18.2 mrad short. The spring holds 0.27 N m there (15 N m/rad). That is the size of
  the stiction of j4 (section 7.11).
- With no lines the ripple shakes the joint loose. j4 then moves in steps to the end of the
  walk and rests 4.7 mrad short.
- The creep agrees. While the other joints sweep, j4 creeps toward its reference. The sum
  of its spring torque and its line torque points the other way (+0.08 N m). So the
  friction holds the spring torque alone, and a real ripple takes the line torque.
- The lines help j6 at rest. With no lines j6 rests where its ripple holds it, 0 to 16 mrad
  off by run. With the lines its `tracking_rms` fell from 13.0 to 3.3 mrad.

The change is in maker-arm-rs. The lines of a joint now fade while its reference stands
still.

- Two tracking parameters are new: `ripple_rest_v` (rad/s) and `ripple_rest_s` (s). Each
  joint has a weight on its lines. The weight follows `min(1, |reference speed| /
  ripple_rest_v)` through a first-order lag of `ripple_rest_s`. The observer's model gets
  the same weighted torque.
- With `ripple_rest_v` at 0 the lines stay on at rest. That is arm 1r, bit for bit.
- So the lines act while the reference of the joint moves. At rest the joint is that of
  arm 1. The lines then give up the gain on j6 at rest.

A bench chose the two values. It is the plant of `mj/bench.py` at the gains of caps 0.5. Each
joint has a ripple equal to its fitted lines, and a static friction of twice its identified
Coulomb friction. The bench is a diagnostic. It is not a verdict.

- `ripple_rest_v` is 0.03 rad/s and `ripple_rest_s` is 0.1 s (`INITIAL`). The slowest sweep
  of the fixed set runs at 0.05 rad/s, so the lines are whole there.
- On the bench j4 rests 1.7 mrad short after the walk with no lines, 10.0 mrad with the
  lines and 5.8 mrad with the fading lines. With a ripple of 0.7 and 1.3 times the lines
  the three values are 4.3, 17.4 and 5.1 mrad, and 0.3, 7.6 and 3.3 mrad.
- The pulse of the slow sweep of j4 is 7.8 mrad with no lines and 1.3 mrad with the lines,
  fading or not.
- With `ripple_rest_v` at 0.01 rad/s the ripple comes back after the reference stops, and
  a joint then jumps by 1 to 2 mrad. At 0.03 rad/s the jump comes before the stop.
- The observer compensation in place of the fade removes the offset on the bench, but j4
  then hunts at rest, by 2 to 4 mrad. That is a note for arm 2. It decides nothing here.

This section fixes a second A/B of the ripple layer before any of its numbers exists.

- Arm 1f is arm 1 plus the ripple lines with `ripple_rest_v` 0.03 and `ripple_rest_s` 0.1.
  It takes the place of arm 1r in section 7.8. Arm 2 is then arm 1f plus the observer
  compensation.
- The rule does not change. Sections 6 and 7.8 apply with the targets of section 7.6 and
  the bars of section 7.5. No target and no bar moves.
- The A/B is whole and new: arm 1, arm 1, arm 1f, arm 1, arm 1f, in one motor power-up.
  The lines come from the last run B of arm 1 before the first run of arm 1f. The tolerance
  of "no worse" is the spread between the first two sets of arm 1 of this A/B.
- No log of 2026-11-30 is read for this verdict. Those logs chose the change.
- Exposure follows section 7.8. The bench step is the bench above and one run B on the
  simulated arm. The first run of arm 1f on the arm is run B, and it is read before run A.
- If arm 1f fails, the ripple layer is not adopted. No further attempt on it runs that day.

### 7.13 The observer compensation fades at rest (amended 2026-12-02, before any run of arm 2)

A bench read the observer compensation before arm 2 ran. It is the bench of section 7.12
with the lines of arm 1f and the feedback steps of the real motors. Its plant ripple is
0.7, 1.0 and 1.3 times the lines. The bench is a diagnostic. It is not a verdict.

- With the compensation as it was, a joint hunts at rest. At every `dob_f` from 0.3 to
  10 Hz the hold jitter of the worst joint is 1.1 to 1.8 mrad. At 0.1 Hz it is 0.31 to
  0.46 mrad. The target is 0.3 mrad.
- The cause is the static friction. At rest the compensation adds torque until the joint
  breaks loose. The joint then passes its reference, and the cycle starts again. No corner
  of the low-pass removes that.
- No arm ran with that compensation.

The change is in maker-arm-rs. The compensation of a joint now fades while its reference
stands still.

- Two tracking parameters are new: `dob_rest_v` (rad/s) and `dob_rest_s` (s). The weight
  of a joint's compensation follows the rule of the lines in section 7.12. The observer
  does not change.
- With `dob_rest_v` at 0 the compensation stays on at rest, as before.
- So the compensation acts while the reference of the joint moves. At rest arm 2 is arm
  1f. The layer then gives nothing to the rest offset, to `hold_jitter` or to a push at
  rest.

The same bench chose the values.

- `dob_rest_v` is 0.03 rad/s and `dob_rest_s` is 0.1 s, the values of the lines. `dob_f`
  is 10 Hz (`INITIAL`).
- With these values the hold jitter of the worst joint is 0.00 to 0.19 mrad in all 36 runs
  (sweeps of j2, j4, j5 and j6, `dob_f` 5, 10 and 20 Hz, the three ripple sizes).
- The gain is in motion. The pulse of the j4 sweep is 1.57, 0.87 and 2.21 mrad at the
  three ripple sizes. Arm 1f reads 3.63, 1.29 and 3.38 mrad there. The compensation takes
  the part of the ripple that the lines miss.

This section fixes the A/B of the observer compensation before any of its numbers exists.

- Arm 2 is arm 1f plus the observer compensation with `dob_f` 10 Hz, `dob_rest_v` 0.03
  and `dob_rest_s` 0.1.
- The rule does not change. Sections 6 and 7.8 apply with the targets of section 7.6 and
  the bars of section 7.5. No target and no bar moves.
- The order is arm 1f, arm 1f, arm 2, arm 1f, arm 2, in one motor power-up. The first two
  sets of arm 1f are the two sets of the second A/B of the ripple layer (Results,
  2026-12-02). The three sets that follow run in the same power-up, with the lines of that
  A/B. The owner chose this short form.
- The short form has a weak point. The first two sets were read before this section, and
  they ran hours before the other three. No number of them chose this change: the bench
  did.
- The tolerance of "no worse" is the spread between those first two sets of arm 1f.
- No other log of 2026-12-02 or earlier is read for this verdict.
- If a motor power-up comes before the three sets end, the short form ends too. The A/B is
  then whole and new: a run B of arm 1 for the lines, then five sets, and no log from
  before that power-up.
- Exposure follows section 7.8. The bench step is the bench above and one run B on the
  simulated arm. The first run of arm 2 on the arm is run B, and it is read before run A.
- If arm 2 fails, the observer compensation is not adopted, and arm 3 is arm 1f plus the
  learned residual. No further attempt on the compensation runs that day.

### 7.14 The learned residual does not run, and the friction law gets a low-speed term (amended 2026-12-02, before any run of arm 3)

A study read the residual model before arm 3 ran. It trained models on `b1f_1_b` and
`b1f_1_a` and read them on `c2_1_b` and `a1r_2_a`. No arm ran. The study is a diagnostic. It
is not a verdict.

- The recipe of `models/residual.py` beats the zero model on the other runs. The RMSE over
  the six joints falls from 0.107 to 0.080 N m and from 0.153 to 0.102 N m. So the stop
  rule of section 7.8 does not stop arm 3.
- But that model learns the controller and not the arm. At rest its slope in the newest
  velocity reading is -0.83 to -1.86 N m s/rad per joint. The `kd` of the joints is 1.0 to
  2.25. Its slope in the angle of j6 is -14 N m/rad, and the `kp` of j6 is 15. Its output
  moves 0.05 to 0.11 N m from tick to tick, in the holds and in the slow sweeps.
- The cause is the target. It is the motor torque less the rigid-body model. At rest and at
  low speed that is the feedback torque of the position loop, which the static friction
  holds. A joint has few reference values in the logs, so its angle gives its position
  error. The velocity reading is noise at these speeds. On j4 its deviation at rest is
  0.035 rad/s, and in a 0.05 rad/s sweep it reads up to 0.2 rad/s in both directions.
- A model that reads the angles and the temperatures alone does not beat the zero model on
  `c2_1_b` (0.107 against 0.110 N m).
- A model that trains only where the reference of a joint moves is not stable. On `c2_1_b`
  its error falls on four joints, and on j2 it rises from 0.156 to 0.545 N m.

The owner decided that arm 3 does not run. The stop rule of section 7.8 did not decide
that. The study did. The Results section records it.

The study also found what the identified model misses in motion. It is a friction at low
speed.

- In a slow sweep the swept joint passes the same angles in both directions. Half the gap
  between the torque of the two directions is the friction at that speed. The torque is the
  motor torque less the ripple feed-forward (`trk/tau_rip`), as in section 7.4.
- From 0.05 to 0.25 rad/s that friction does not change with the speed. It is 0.12, 0.18,
  0.20, 0.17, 0.11 and 0.12 N m on j1 to j6. Three run B logs agree within 0.015 N m.
- The identified law gives 0.058, 0.074, 0.071, 0.103, 0.055 and 0.064 N m at 0.05 rad/s.
  The identification read fast excitations, and its fit put most of the friction into the
  viscous term. So the feed-forward is 0.05 to 0.13 N m short at 0.05 rad/s. Over `kp` that
  is 1.4 to 4.5 mrad.

The change is in the dynamics file of the daemon. No code of maker-arm-rs changes.

- The friction law of maker-arm-rs is `(coulomb + (static-coulomb) exp(-(v/stribeck_v)^2))
  tanh(v/eps) + viscous v`. The identified file has `static` equal to `coulomb`.
- `scripts/real_friction_fit.py` fits `static` and `stribeck_v` of each joint on the slow
  sweeps of run B logs. `coulomb`, `viscous` and `eps` stay. So the law does not change
  above about 0.4 rad/s.
- The fit keeps `static` between `coulomb` and `coulomb` plus 0.3 N m. So the term never
  subtracts, and it adds at most 0.3 N m. That is the bound of the layer.
- The feed-forward reads the law at the reference velocity. At rest that velocity is zero,
  and the term gives nothing. The observer reads the law at the measured velocity, as
  before.

A bench read the term before any arm ran with it. It is the bench of section 7.12 with a
plant friction equal to a fitted law, and 1.6 times that at rest. The plant friction is
0.7, 1.0 and 1.3 times the fit. Every joint sweeps at 0.05, 0.15 and 0.25 rad/s. The bench
is a diagnostic. It is not a verdict.

- With a plant friction of 1.0 times the fit, the tracking error of the swept joint falls
  at every joint and speed. At 0.05 rad/s its RMS is 3.2, 2.3, 4.1, 7.2, 5.4 and 5.5 mrad
  without the term (j1 to j6). With the term it is 1.2, 0.8, 1.5, 3.6, 2.3 and 2.4 mrad.
- `slow_pulse` does not change. On j4 it is 0.57, 0.75 and 0.40 mrad without the term and
  0.31, 0.78 and 0.41 mrad with it. The term does not act at the ripple lines.
- With 1.3 times the fit the term helps too. With 0.7 times the fit the joint leads its
  reference, and at 0.15 rad/s its error rises by about 1 mrad (j4 from 1.9 to 3.1 mrad).
  Nothing grows, because the term reads the reference and not the arm.
- The hold jitter of the worst joint is 0.17 mrad without the term and 0.19 mrad with it.
- The bench plant does not give the pulse of the arm (4.3 mrad on j4). So the bench does
  not say what the term does to that pulse.

This section fixes the A/B of the term before any of its numbers exists.

- Arm 4 is arm 1f with the dynamics file that carries the fitted term. Its tracking
  parameters are those of arm 1f, with the same lines and the same deadband.
- An arm with the term is never judged on a run that gave its term.
- The rule is that of a layer in sections 6 and 7.8, with the targets of section 7.6 and
  the bars of section 7.5. No target and no bar moves. The rule for the MLP alone does not
  apply.
- The order is arm 1f, arm 1f, arm 4, arm 1f, arm 4, in one motor power-up. The first two
  sets of arm 1f are those of the second A/B of the ripple layer (Results, 2026-12-02).
  The term is fitted on their two run B logs, `b1f_1_b` and `b1f_2_b`. The three sets that
  follow run in the same power-up, with the lines of that A/B. The owner chose this short
  form.
- The short form has the weak point of section 7.13. The first two sets were read before
  this section, and they ran hours before the other three. The study above read `b1f_1_b`
  too. No number of an arm with the term chose anything, because none exists.
- The tolerance of "no worse" is the spread between those first two sets of arm 1f.
- `c2_1_b` is a run of arm 2. It is in no read of this verdict.
- If a motor power-up comes before the three sets end, the short form ends too. The A/B is
  then whole and new. A run B of arm 1 gives the lines. Two sets of arm 1f follow, and the
  term is fitted on their two run B logs. Then come arm 4, arm 1f and arm 4. No log from
  before that power-up enters.
- Exposure follows section 7.8. The bench step is the bench above and one run B on the
  simulated arm. The first run of arm 4 on the arm is run B, and it is read before run A.
- If arm 4 fails, the term is not adopted. No further attempt on it runs that day.

### 7.15 The A/B rule, revised (amended 2026-12-02, after the first run of arm 4)

Two A/Bs ended on one sweep of j4 that read over the `slow_pulse` target: 4.66 mrad for
arm 2 and 4.59 mrad for arm 4, against 4.5 mrad. The owner asked for a review of the rule.
A repeat study read every metric for each set of the fixed trajectory set, on the ten sets
that earlier reads hold. A set is one run A and one run B. The study is a diagnostic. It
is not a verdict.

What the study found:

- `slow_pulse` moves between two sets of one arm. Arm 1f reads 4.29 and 3.00 mrad, a
  range of 36 % of its mean. The margin of arm 1f to the target is 0.2 mrad.
- Section 7.8 pools `slow_pulse` as the maximum over all runs of an arm. A maximum grows
  with the number of runs. So an arm with no effect on the pulse can miss that target by
  chance alone.
- The pulse drifts in one motor power-up. The lines of 2026-12-02 came from a run at
  09:21. At 0.05 rad/s j6 then reads 0.83 mrad at 09:42, 2.39 at 14:12, 2.28 at 15:42 and
  2.94 at 16:46. Those runs are of arm 1f, arm 1f, arm 2 and arm 4. So runs that are hours
  apart do not compare on the pulse. The short form of sections 7.13 and 7.14 is weak
  there.
- The tolerance of section 7.8 is the gap between two sets. For the tip tracking of arm
  1f that gap is 0.005 mm. Three sets of arm 1 differ by 0.067 mm. Two values do not give
  the size of the noise.
- No metric reads how a joint tracks in slow motion. `tracking_rms` at the tip pools every
  row, and the rest offsets of j2 to j4 decide it. The tracking error of the swept joint
  in its own slow sweep repeats well: 3.88 and 3.77 mrad in the two run B logs of arm 1f.
  It reads 2.31 mrad in the run of arm 2 and 3.15 mrad in the run of arm 4.
- Except for the MLP, a layer needs no gain to be adopted.

The largest range that one arm showed between its own sets, as a share of its mean:

| Metric, for one set | Largest range | Arm |
|---|---|---|
| `tracking_rms` at the tip | 3 % | arm 1, 2026-12-02 |
| `stop_sway` at the tip | 10 % | arm 1f |
| `slow_pulse` | 36 % | arm 1f |
| `slow_tracking` (new, below) | 13 % | arm 1, 2026-12-02 |
| `free_residual_rms`, RMS over the joints | 7 % | arm 1, 2026-11-30 |

This section replaces the adoption rule of sections 6 and 7.8 for every A/B from now. The
metrics of one set, the targets of section 7.6 and the bars of section 7.5 do not change.

- The unit is the set. A metric of a set is read as before. `slow_pulse` of a set is its
  largest sweep.
- One metric is new: `slow_tracking`, in rad. It is the RMS, over the slow sweeps of a
  set, of the tracking error of the swept joint over its sweep. It has no target.
- An A/B has five sets in the order reference arm, layer, reference arm, layer, reference
  arm. That order balances a drift over the session. All sets run in one motor power-up
  and one session, with no pause over 60 minutes between two runs (`INITIAL`). The lines
  come from a run B of arm 1 at the start of that session. No set from before the session
  enters. So there is no short form.
- The value of an arm is the mean over its sets.
- Targets: the value of the layer meets every target of section 7.6.
- Tolerance: for each metric it is the larger of two numbers. The first is the range over
  the three sets of the reference arm. The second is the share of the table above times
  the value of the reference arm.
- If the value of the layer is above the value of the reference arm by more than the
  tolerance, the layer is worse on that metric. If it is below by more than the tolerance,
  the layer is better.
- Each layer has one aim, named before it runs. The ripple lines aim at `slow_pulse`. The
  observer compensation and the low-speed friction term aim at `slow_tracking`. The
  learned residual aims at `free_residual_rms`, as the RMS over the six joints.
- For adoption, all of these must hold. The layer is better on its aim. It is not worse
  on `tracking_rms` at the tip, `stop_sway` at the tip, `slow_pulse` and `slow_tracking`.
  It meets the targets. Both bars of section 7.5 hold in every run.
- Exposure does not change. The first run of a layer on the arm is run B, and it is read
  before the next run. That read ends an A/B only for a bound or a bar: a layer outside its
  clamp, a fault, or a yield in free motion. No value of one run ends an A/B.

What this section does not change:

- The verdicts in Results stand. Each is the verdict of the rule of its day.
- A layer that was not adopted can run again as a new attempt under this rule, in a new
  session. No run from before this section enters such a verdict.
- The five record runs of section 7.14 do not run. Under the rule of section 7.8 they
  change nothing, and under this rule they do not count.

The weak points of this rule:

- The shares of the table come from ten sets, with two or three sets for each arm.
- `slow_tracking` and the aims came after the first runs of arm 2 and arm 4 were read. So
  those two runs do not count as evidence for those layers.
- Five sets find only an effect that is larger than the tolerance. The rate of wrong
  verdicts of this rule is not known.
- In the one run B of arm 4 the `stop_sway` at the tip is 0.445 mm. The two run B logs of
  arm 1f read 0.373 and 0.360 mm. A new attempt on the friction term can fail on that.

### 7.16 A new attempt on the friction term and on the observer compensation (amended 2026-12-02, before any run under section 7.15)

The owner chose a new attempt on both layers that the rule of section 7.8 did not adopt.
This section fixes that attempt before any of its numbers exists.

A bench read both layers first, at the three speeds of run B. It is the bench of section
7.14. The plant friction is the law of the friction term. The plant ripple is 0.7, 1.0 and
1.3 times the lines. The bench is a diagnostic. It is not a verdict.

| `slow_tracking` on the bench, mrad | Ripple 0.7 | Ripple 1.0 | Ripple 1.3 |
|---|---|---|---|
| Arm 1f | 4.19 | 3.41 | 4.24 |
| Arm 1f with the friction term | 2.73 | 1.68 | 2.75 |
| Arm 1f with the compensation | 1.85 | 1.54 | 2.21 |
| Arm 1f with both | 2.15 | 1.83 | 2.49 |

- With a ripple that is 30 % off the lines, the bench gives the pattern of the arm. The
  pulse of j4 is 5.2 to 5.5 mrad at 0.05 and at 0.15 rad/s. With the compensation it is 2.3
  to 3.1 mrad at 0.05 rad/s and 5.2 to 5.9 mrad at 0.15 rad/s. So the compensation cuts
  the pulse at the lowest speed and raises it by up to 12 % at 0.15 rad/s. At 0.25 rad/s
  it raises it by up to 33 %.
- The two layers do not add. Each alone takes most of the gain in `slow_tracking`. Both
  together are 13 to 19 % worse than the compensation alone.
- So a second layer on top of the first is likely to miss its aim. The two layers are two
  ways to the same gain. Each is judged against arm 1f.

The attempt is one session with three arms.

- The reference arm is arm 1f: the identified model, the deadband of section 7.5 and the
  lines of the session with `ripple_rest_v` 0.03 and `ripple_rest_s` 0.1. The lines come
  from a run B of arm 1 at the start of the session.
- Arm 4 is the reference arm with the dynamics file of section 7.14,
  `reads/dynamics_arm4.json` (sha256 `83b451c556d0d2ba`). The term is not fitted again.
- Arm 2 is the reference arm with the observer compensation of section 7.13: `dob_f`
  10 Hz, `dob_rest_v` 0.03 and `dob_rest_s` 0.1.
- The session has seven sets, in this order: reference arm, arm 4, arm 2, reference arm,
  arm 4, arm 2, reference arm. With the run for the lines that is 15 runs.
- Each layer is judged by the rule of section 7.15 against the three sets of the reference
  arm. The aim of both layers is `slow_tracking`. The two verdicts share the reference
  sets. That is the one change against section 7.15.
- The pause rule of section 7.15 counts every run of the session. The session runs in one
  motor power-up.
- Exposure follows section 7.15. The bench step is the bench above, and each layer ran
  run B on the simulated arm. The first run of each layer in the session is its run B.
- A cut run is run again at once, and its log is not read. If a motor power-up, a fault
  hold or a pause over 60 minutes comes, the session ends and nothing of it is judged.
- If both layers are adopted, the layer with the lower `slow_tracking` joins the stack.
  The other layer can then run on top of it, as a new attempt on another day. If one
  layer is adopted, it joins the stack. If none is, arm 1f stays.
- A layer that fails is not adopted. No further attempt on it runs that day.

The weak points of this attempt:

- The two verdicts are not independent, because they share the reference sets.
- In the order of the sets, arm 4 runs half a set before the middle of the session and arm
  2 half a set after it. A drift over the session moves the two layers apart by that much.
- The session is long: 15 runs with the waits for the motors to cool.

An addition came on 2026-12-02, before the first run of the session. The owner asked for a
session that needs no input.

- The session script answers the prompts of run A. At the free-motion prompt nobody touches
  the arm, and the script answers after 10 s. At the push prompt nobody pushes, and the
  script answers `no push` after 6 s.
- So this session does not read the push bar of section 7.5. It reads the free-motion bar
  in every run, as before.
- The reason: the push acts on an arm at rest, and both layers give no torque at rest. The
  friction term reads the reference velocity, which is zero there. The compensation fades
  at rest (section 7.13). The first run of arm 2 read 0.000 N m of it in the holds.
- A layer that this session adopts joins the stack with the push bar open. Its push test
  is one run A with the bottle, on a later day. If that push yields under 2 mm, the layer
  leaves the stack.
- A person stays at the emergency stop through the whole session. The session does not ask
  before each run. The owner pauses it with a file named `PAUSE` in the control directory:
  no run starts while that file is there.

### 7.17 The instruments move to `maker-arm-cli` (amended 2026-12-03, after the session of section 7.16)

The rules of this section name scripts of this repository as their instruments. From this
amendment on, the instruments are commands of `maker-arm-cli` (maker-arm-rs). The lab keeps
learning and simulation, and maker-arm-rs holds the control tools. No rule changes: every
constant, target, bar and tolerance of sections 7.4 to 7.16 stays as it is.

| Rule | Instrument until now | Instrument from now |
|---|---|---|
| Identification and its held-out rule (7.4, 7.9 to 7.11) | `scripts/real_ident.py` | `maker-arm-cli ident` |
| The ripple lines (7.8, 7.10, 7.12) | `scripts/real_ripple_fit.py` | `maker-arm-cli ripple` |
| The low-speed friction term (7.14) | `scripts/real_friction_fit.py` | `maker-arm-cli friction` |
| The motor side of the motion read (7.6, 7.7) | `scripts/real_motion_read.py` | `maker-arm-cli read` |
| The verdict of a layer (7.15) | `scripts/real_layer_read.py` | `maker-arm-cli judge` |

A command reads the telemetry file of the daemon and the marks file of the run. The session log
in HDF5 is no longer a step of these reads. `maker-arm-cli read` takes the tip point as
`--tip-offset 0,0,-0.0321`, the measured offset that the lab's read holds as a constant.

Each command was accepted on one condition: from the recorded runs it gives the recorded result
again. The check ran on 2026-12-03 with the commands at commit `ae01400` of maker-arm-rs (pull
requests 42 to 48 there).

| Command | Recorded result | Difference |
|---|---|---|
| `ident` | The fourth identification verdict (2026-11-30, five runs) | The same samples, grid point, ridge growths, held values, tied joint and verdict. Group RMS within 1.1e-14 N m. |
| `ripple` | The lines of the session of 2026-12-02 | Every coefficient equal. |
| `friction` | `static` and `stribeck_v` of the session of 2026-12-02 | Equal on all six joints. |
| `read` | The seven set reads of 2026-12-02 (14 runs) | Every metric within 2.4e-13 relative. Counts and segments equal. |
| `judge` | The two verdicts of 2026-12-02 | The same verdicts and the same outcome of every check, from the lab's reads and from the reads of `maker-arm-cli read`. |

Two values differ, and neither enters a verdict:

- The report of `ident` holds a condition number of its base columns. The lab gives 93.67 and
  the command gives 91.14. The pick of the base columns has exact ties, and rounding decides
  them. The lab's own function gives both values on the same matrix, by the order of the matrix
  in memory.
- The clock offset of a run is the smallest value over every drain of the telemetry. The lab's
  read took it over one clock pair per 200 ticks. The offset is up to 0.7 ms smaller, and the
  largest pause of the session of 2026-12-02 reads 0.3 ms longer. The limit on a pause is 60
  minutes.

What stays in this repository:

- `scripts/real_ab_read.py`, the reader of the rule of section 7.8. The verdicts of 2026-11-30
  and of the morning of 2026-12-02 can be read again with it.
- `scripts/real_motion_read.py` and `real/motion.py`, for the tip side of the motion read (the
  camera tag).
- The run through the daemon (`scripts/real_daemon_session.sh`). The path of section 7.1 does
  not change here.

The earlier verdicts stand. The scripts that gave them are in the history of this repository.
The identification and the ripple fit are there up to the commit that removes them. The friction
fit is on the branch `feat/ms5-low-speed-friction`, and the layer read is on the branch
`feat/ms5-layer-read`.

The push test of the friction term (section 7.16) is still open. Its yield is read with
`maker-arm-cli read`.

### 7.18 The run with no ROS (amended 2026-12-03, before the first run of `maker-arm-cli run` on the arm)

Section 7.1 plays a plan through `arm_controller` of ROS 2. `maker-arm-cli run` (maker-arm-rs)
plays the same plan as the command client of the daemon, with no ROS. This section says how that
path is checked before it takes the place of the path of section 7.1.

What differs between the two paths:

- The reference. The lab's client sends rows 10 ms apart as one goal, and `arm_controller`
  samples a spline through them at its own phase. `maker-arm-cli run` sends the same rows, one
  every 10 ms. On the daemon's simulated arm the two references agree within 0.6 mrad on plan B.
- The way from the rest. `go_home` moves the arm to the SRDF `home` in 5 s.
  `maker-arm-cli run --home` walks there by a minimum-jerk move at 0.16 rad/s. That walk is in
  no judged segment. The pose of `--home` is 0, -0.156, 0.149, 0, 0, 0. It is 0.15 mrad from the
  SRDF `home`, which lies on the edge of the limit margin of `run`.
- The marks. On the ROS path a `traj` mark starts 50 ms before the motion. It ends with the
  goal's result, 2 to 108 ms after the last row is due (224 marks of the session of section
  7.16). On the direct path the mark starts at the first row and ends 10 ms after the last row
  is sent. `stop_sway` reads the 0.5 s after that end, so the timing of a mark moves it. Read
  again in the timing of the direct path, the three reference sets of 2026-12-02 give a
  `stop_sway` that is 4 to 6 % larger: 0.459 to 0.479, 0.463 to 0.483 and 0.444 to 0.470 mm. The
  tip tracking changes by 0.1 % or less.

What does not differ: the daemon and its files, the plans of the fixed set, the temperature
limits, the park pose, and the jaw. On the ROS path `go_home` closes the jaw, and the daemon
then gets the jaw value 0.0020056 m in every command of the run. That value is the position of
one jaw in the SRDF `closed` pose. `maker-arm-cli run` gets `--jaw 0.0020056`.

The first run. Before the session, one short plan runs through the direct path: a 1 s hold, the
trajectory `settle.npz` and the park walk. It is read only for these facts: no fault, no refused
command, whole marks, and a telemetry file that `maker-arm-cli read` accepts. If one of them
fails, the session does not start.

The session. One session and one motor power-up:

1. A run B of arm 1 through the ROS path, for the lines (section 7.15).
2. Three sets in the order ROS, direct, ROS. The arm is the adopted stack in all three: arm 1f
   with the lines of this session and the friction term of section 7.16.

That is seven runs. The owner chose this short form over a session of five sets, because a
person stays at the emergency stop for the whole session.

The read is `maker-arm-cli read` and `maker-arm-cli judge --short` (section 7.17). The flag
`--short` is new. With it the command takes two reference sets and one layer set, in the order
reference, layer, reference. Every other step of the command stays. Before the read, each `traj`
mark of a ROS run moves to the timing of the direct path: it starts 50 ms later, and it ends 10
ms after the last row is due. No other mark changes. So both paths are read in the same windows.
The two ROS sets are the reference, and the direct set takes the place of the layer. The value
of the ROS path is the mean of its two sets. The value of the direct path is its one set. The
tolerance of a metric is the larger of two numbers, as in section 7.15. The first is the range
over the two ROS sets. The second is the share of the table of section 7.15 times the value of
the ROS path.

The share of the tip tracking is 6 % in this check, not 3 % (`--share tracking_rms=0.06`). The
reason is a test on the three reference sets of 2026-12-02, one arm on one path. Under the 3 %
share the middle set reads worse than the two outer sets: 1.805 against 1.726 mm, with a
tolerance of 0.052 mm. Those three sets span 5.9 % of their mean. With 6 % the same test reads
the same. The other three guards read the same in that test, and their shares stay.

The path has no aim: it must be the same, not better. So the aim check of `judge` is not read.
The direct path is accepted on these conditions:

- No guard of section 7.15 is worse than its tolerance: the tip tracking, the stop sway, the
  pulse and the slow tracking.
- The direct set meets every target of section 7.6 that both ROS sets meet (amended in the
  session, after the first ROS set and before any direct set). The reason: the targets judge the
  arm, and the arm is the same on both paths. The line run was the first long run after the
  power-up, with J4 at 28 to 31 C. The first ROS set ran with J4 at 35 to 37 C. It reads a
  `slow_pulse` of 8.2 mrad on j4, over the target of 4.5 mrad. On 2026-12-02 the same stack read
  3.6 mrad.
- The bars of section 7.5 hold in every set.

The owner answers the prompts of every run A and hangs the bottle at the push prompt. So both
bars are read in every set. The run A of the first ROS set is also the push test of the friction
term (section 7.16). If that push yields under 2 mm, the friction term leaves the stack and this
session ends.

The weak points of the short form:

- Section 7.15 allows no short form for an A/B of a layer, because two values do not give the
  size of the noise. This check is not an A/B of a layer. The shares of section 7.15 are the
  floor of its tolerance. They came from ten sets, and the share of the tip tracking was too
  small for the session of 2026-12-02.
- One direct set has no mean. Between two sets of one arm, `slow_pulse` moved by 36 % and
  `stop_sway` by 10 %. So a wrong verdict is more likely than with five sets, in each direction.
- A small difference between the paths can pass. From the day of the change, the reference arm
  and the layer of an A/B both run through the direct path. So a difference between the paths
  does not enter a verdict on a layer. This check looks for a large difference and for a path
  that fails.

If the direct path is accepted, it is the path of section 7.1 for every later run, and the lab's
run client leaves this repository. If it is not accepted, the ROS path stays. A new attempt is a
new registration on another day.

Every other part of the run protocol of section 7.2 stays. A person is at the emergency stop for
the whole session, and the temperature limits do not change.

## Results

Results land below this line after the sessions. Nothing above this heading changes after
session 1, except the target column of section 5, which is written once, before session 6.
Section 7 is fixed from the first official read on the daemon path. Sections 7.9 to 7.16 are the
additions after that read.

### Identification, first verdict (2026-11-29): the rule failed

The runs went through the daemon at caps 0.5 with the URDF model. Two fit runs gave `exc_00`
to `exc_07` (51608 fit samples, condition number 64.6), and one run gave the held-out set.
`hold_steps` is `none`, from the check of section 7.4. Between `kp` 30 and `kp` 21 the
fitted viscous term of j1 moved by 0.015 N m s/rad under `none`. Under the hold models 0 to
5 it moved by 0.11 to 0.12.

Residual torque RMS on the held-out run, the identified model against the URDF model, N m:

| Group | j1 | j2 | j3 | j4 | j5 | j6 | Verdict |
|---|---|---|---|---|---|---|---|
| Trajectories, identified | 0.0975 | 0.5184 | 0.4011 | 0.3180 | 0.0835 | 0.1646 | pass |
| Trajectories, URDF | 0.1338 | 0.9089 | 0.9283 | 0.3378 | 0.1268 | 0.2079 | |
| Static poses, identified | 0.1101 | 0.5580 | 0.4273 | 0.2102 | 0.0960 | 0.2145 | fail |
| Static poses, URDF | 0.0940 | 0.8958 | 0.9094 | 0.2396 | 0.0925 | 0.2117 | |

No joint was tied. The rule needs both groups, so it failed. Section 7.9 gives the cause and
the change.

### Identification, second verdict (2026-11-29): the rule failed

The fit is the same. The held-out run is the new one of section 7.9 (seed 20261130). The
static group reads both models at rest. Residual torque RMS, N m:

| Group | j1 | j2 | j3 | j4 | j5 | j6 | Verdict |
|---|---|---|---|---|---|---|---|
| Trajectories, identified | 0.1223 | 0.5085 | 0.4771 | 0.3328 | 0.1011 | 0.1462 | pass |
| Trajectories, URDF | 0.1593 | 0.8282 | 0.9655 | 0.3347 | 0.1458 | 0.1931 | |
| Static poses, identified | tied | 0.2264 | 0.3055 | 0.4984 | 0.1117 | 0.0992 | fail |
| Static poses, URDF | tied | 0.7591 | 0.9172 | 0.4212 | 0.1266 | 0.1050 | |

The static group failed on j4, so the rule failed again. The work stops at stage 1. No
identified model is adopted, and no arm of section 7.8 runs.

The data shows one more thing, outside the rule. The torque at a held pose holds the motor's
torque ripple at that angle, up to 0.33 N m on j4. No model has it. The ripple lines of an
earlier fit predict the sign of the static residual on j2, j4 and j6 at the held-out poses.
Three poses cannot judge a joint whose ripple is that large. Less the ripple, the
identified j4 still reads about 0.2 N m under the measured torque at five of six poses.
Section 7.4 chose to identify with no ripple lines. That choice left the ripple in the fit
data and in the static read.

### Identification, third verdict (2026-11-29): the rule failed

This is the attempt of section 7.10, in one motor power-up. A ripple-map run gave the lines
(first-line amplitudes of 0.06 to 0.34 N m, the sum on j4 0.476 N m). The two fit runs and
the held-out run carried them (48531 fit samples, condition number 83.9). Every read takes
the torque less the ripple feed-forward. Residual torque RMS, N m:

| Group | j1 | j2 | j3 | j4 | j5 | j6 | Verdict |
|---|---|---|---|---|---|---|---|
| Trajectories, identified | 0.0816 | 0.4406 | 0.3391 | 0.2636 | 0.0792 | 0.0974 | fail |
| Trajectories, URDF | 0.1290 | 0.8785 | 0.9075 | 0.2517 | 0.1243 | 0.1334 | |
| Static poses, identified | tied | 0.1606 | 0.2176 | 0.1130 | tied | tied | pass |
| Static poses, URDF | tied | 0.8394 | 0.8984 | 0.2199 | tied | tied | |

The static group passed. The trajectory group failed on j4 by 0.012 N m, so the rule failed.
By section 7.10 no further attempt ran that evening. No identified model is adopted, and no
arm of section 7.8 runs.

Outside the rule: with the lines on, the static residual of j4 fell from 0.498 to 0.113 N m,
so the ripple was the larger part of it. The fit holds every armature at zero and the
viscous term of j4 at zero, and its prior did not settle. The model of j4 is the weak part.

### Identification, fourth verdict (2026-11-30): the rule passed

This is the attempt of section 7.11, in one motor power-up on 2026-11-30. A new ripple-map
run gave the lines (first-line amplitudes of 0.02 to 0.34 N m, the sum on j4 0.488 N m). The
two fit runs and the three held-out runs carried them (49633 fit samples, condition number
93.7). The fit and every read take the acceleration of the reference. No log of 2026-11-29
was read. Residual torque RMS, N m:

| Group | j1 | j2 | j3 | j4 | j5 | j6 | Verdict |
|---|---|---|---|---|---|---|---|
| Trajectories, identified | 0.0709 | 0.1772 | 0.2020 | 0.1689 | 0.0896 | 0.0900 | pass |
| Trajectories, URDF | 0.1200 | 0.8031 | 0.9234 | 0.2428 | 0.1326 | 0.1317 | |
| Static poses, identified | tied | 0.1618 | 0.2417 | 0.1646 | 0.1073 | 0.1122 | pass |
| Static poses, URDF | tied | 0.7465 | 0.9430 | 0.1737 | 0.1168 | 0.1213 | |

Both groups passed on every judged joint, so the rule passed. The identified model of this
read is the model of arm 1 of section 7.8.

One held-out run was refused at its start. The daemon read 47 C on J3 after the walk to
home, over the start limit of 45 C. No segment ran, the power stayed on, and the run started
again after the motor cooled.

Outside the rule: the static margins on j4, j5 and j6 are 0.009 N m each. The fit still
grows the ridge on five bodies, by 10 to 100. It holds every armature at zero, and its prior
did not settle.

### The deadband, first read (2026-11-30): the free-motion bar failed

Rule: sections 4 and 7.5 with `K_DEADBAND` 4. A fix of the command path came before these
runs. Until then each trajectory goal started at the measured position, so the command
stepped by the static error. The baseline and every run below came after that fix.

The identified model ran the fixed set once with no deadband (70898 free rows). Per joint,
N m:

| Value | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| RMS of `r` in free motion | 0.039 | 0.206 | 0.191 | 0.123 | 0.056 | 0.166 |
| Deadband, 4 times the RMS | 0.158 | 0.825 | 0.765 | 0.491 | 0.226 | 0.665 |
| Largest `r` in free motion | 0.196 | 0.942 | 0.711 | 0.595 | 0.179 | 0.364 |

Arm 1 with that deadband ran the fixed set once:

- The push bar passed. A load of 5.1 N on the gripper gave a `yield_mm` of 31.5 mm. The bar
  is at least 2 mm.
- The free-motion bar failed. The largest `yield_mm` was 1.107 mm. The bar is at most
  0.5 mm. Three slow sweeps passed it: j3 at 0.05 rad/s (1.107 mm), j4 at 0.05 rad/s
  (0.708 mm) and j3 at 0.15 rad/s (0.524 mm). The hold and the transports yielded 0.000 mm.
- The second repeat did not run. The bar reads the largest yield over the segments, so a
  second repeat cannot pass it.

Section 7.5 now gives the deadband a second term. With `PEAK_MARGIN` 1.5 the deadband is
0.294, 1.413, 1.067, 0.893, 0.269 and 0.665 N m. The new arm 1 is judged on new runs.

Found later: the two j3 values came from a contact (the second read, below). The j4 value
did not, so this verdict stays.

### The deadband, second read (2026-11-30): both bars passed, after a contact was removed

Rule: section 7.5 with the second term. The deadband is 0.294, 1.413, 1.067, 0.893, 0.269
and 0.665 N m.

The first run A was not read. At the pose with J2 out, the hand stopped 15 mm over its
commanded height, twice. The motors of j2 and j3 held 1.1 N m less than at the same pose in
the runs before. So something carried a part of the arm from below. The operator cleared
the space, and run A ran again.

Arm 1 then ran the fixed set twice. The pooled read of those four runs:

- The push bar passed. A load of 5.1 N gave a `yield_mm` of 15.0 mm and of 18.6 mm.
- The free-motion value was 0.669 mm. The bar is at most 0.5 mm. The first repeat yielded
  0.011 mm. All of the excess is in the second run B, in the three sweeps of j3 (0.669,
  0.423 and 0.248 mm).

The logs then showed the same contact in both runs B. At the low end of the j3 sweep the
commanded hand height is 0.147 m. With no deadband, before any bottle hung on the arm, the
hand went down to 0.150 m. In the two runs B it stopped at 0.156 m and at 0.161 m. Over
those rows the motor of j3 held 3.8 and 3.4 N m. With no deadband it held 4.2 N m. The pose
error of j3 reached 21 and 30 mrad, against 8 mrad.

Run B of the first read shows the same stop, at 0.157 m. So its two j3 values, 1.107 and
0.524 mm, came from the contact.

The cause was a cushion. It stood where the jaw tip touches it lightly at the home pose.
The home pose puts the grasp center 0.149 m over the base plane. The low end of the j3
sweep is 2 mm under that height, and the pose with J2 out is 9 mm under it. The operator
took the cushion away.

The two runs B with the cushion are not read. That decision came after their numbers were
read. The two runs A do not show the stop. The rule for the new runs was fixed before they
ran. Two new runs B replace the two with the cushion. The verdict is the pooled read of the two runs A and the two new runs B.

In the two new runs B the hand goes down to 0.149 m again, and the motor of j3 holds
4.2 N m. The pooled read of the two runs A and the two new runs B, with 0 dropped ticks and
0 faults in every run:

- The free-motion bar passed. The largest `yield_mm` over the 192 free segments is
  0.000 mm. The bar is at most 0.5 mm.
- The push bar passed. A load of 5.1 N gave a `yield_mm` of 15.0 mm and of 18.6 mm. The bar
  is at least 2 mm.

Per joint, N m:

| Value | j1 | j2 | j3 | j4 | j5 | j6 |
|---|---|---|---|---|---|---|
| Deadband | 0.294 | 1.413 | 1.067 | 0.893 | 0.269 | 0.665 |
| Largest `r` in free motion | 0.236 | 0.969 | 0.732 | 0.603 | 0.222 | 0.372 |

This arm is arm 1 of section 7.8.

### The A/B of the ripple layer (2026-11-30): not adopted

Rule: sections 6 and 7.8 with the targets of section 7.6. The lines came from the last run B
of arm 1. Arm 1 ran the fixed set three times and arm 1r twice, in the order 1, 1, 1r, 1,
1r, in one motor power-up. Every run has 0 dropped ticks and 0 faults, and the cushion of
the second deadband read was gone.

| Check | Arm 1 | Arm 1r | Limit | Result |
|---|---|---|---|---|
| Target `slow_pulse`, rad | 0.01282 | 0.00324 | at most 0.0045 | met |
| Target `stop_sway`, rad | 0.00082 | 0.00062 | at most 0.0010 | met |
| Target `hold_jitter`, rad | 0.00016 | 0.00030 | at most 0.0003 | failed |
| Target `free_residual_rms`, N m | 0.212 | 0.203 | at most 0.26 | met |
| No worse `tracking_rms`, mm at the tip | 2.293 | 2.763 | at most 2.318 | failed |
| No worse `stop_sway`, mm at the tip | 0.515 | 0.398 | at most 0.517 | met |
| No worse `slow_pulse`, rad | 0.01282 | 0.00324 | at most 0.01293 | met |
| Free-motion `yield_mm`, mm | 0.000 | 0.000 | at most 0.5 | met |
| Push `yield_mm`, mm | 18.9 | 16.2 | at least 2 | met |

The ripple layer is not adopted. The `hold_jitter` value of arm 1r is 0.0003002 rad.

The pulse fell on every joint. On j4, the worst joint, it fell from 12.8 to 3.2 mrad. But
j4 rests further from its reference with the lines on. After the walk to the work pose it
is 18 mrad off, and it creeps to 9 mrad while the other joints sweep. With no lines it is 4
to 5 mrad off. In the 60 s hold the motor of j4 holds 1.28 N m with the lines and 1.14 N m
with no lines. So at rest the line feed-forward adds a torque that the joint does not need
there. That offset is the higher `tracking_rms`, and its creep is the `hold_jitter` of j4.

Correction (2026-12-01): the cause in the paragraph above is wrong. A later study found that
the lines cancel a real ripple at rest. With its ripple cancelled, j4 stops in its static
friction, short of its reference (section 7.12). The verdict does not change.

### The second A/B of the ripple layer (2026-12-02): adopted

Rule: sections 6, 7.8 and 7.12 with the targets of section 7.6. Arm 1f is arm 1 plus ripple
lines that fade at rest (`ripple_rest_v` 0.03 rad/s, `ripple_rest_s` 0.1 s). The lines came
from the last run B of arm 1 before the first run of arm 1f. Arm 1 ran the fixed set three
times and arm 1f twice, in the order 1, 1, 1f, 1, 1f, in one motor power-up. Every run has
0 dropped ticks and 0 faults. No log of 2026-11-30 entered the read.

| Check | Arm 1 | Arm 1f | Limit | Result |
|---|---|---|---|---|
| Target `slow_pulse`, rad | 0.01263 | 0.00429 | at most 0.0045 | met |
| Target `stop_sway`, rad | 0.00080 | 0.00070 | at most 0.0010 | met |
| Target `hold_jitter`, rad | 0.00013 | 0.00017 | at most 0.0003 | met |
| Target `free_residual_rms`, N m | 0.195 | 0.194 | at most 0.26 | met |
| No worse `tracking_rms`, mm at the tip | 2.491 | 1.833 | at most 2.529 | met |
| No worse `stop_sway`, mm at the tip | 0.507 | 0.436 | at most 0.517 | met |
| No worse `slow_pulse`, rad | 0.01263 | 0.00429 | at most 0.01381 | met |
| Free-motion `yield_mm`, mm | 0.000 | 0.000 | at most 0.5 | met |
| Push `yield_mm`, mm | 16.5 | 16.1 | at least 2 | met |

The ripple layer with lines that fade at rest is adopted. Arm 2 is arm 1f plus the observer
compensation.

The pulse fell on every joint. On j4, the worst joint, it fell from 12.6 to 4.3 mrad. The
margin to the target is 0.2 mrad. After the walk to the work pose j4 rests 5 mrad short, as
with no lines. The stall of arm 1r (18 mrad) is gone, and the tip tracks better than with
no lines.

The exposure read of the first run B of arm 1f found one creep. In its 10 s hold j5 crept
from 6.1 to 3.4 mrad short of its reference, with its lines at zero. That hold read
1.14 mrad of `hold_jitter`. Over all 28 holds of arm 1f the value of j5 is 0.17 mrad.

The record of the runs has four points that the plan did not have:

- The first set of arm 1 ran its run B before its run A. The operator's terminal for the
  prompts was not open yet.
- The first five runs ran from 08:44 to 09:41 and the last five from 12:40 to 14:11. The
  arm lay released between them. The sixth run started with J3 at 31 C. The other runs
  started at 39 to 44 C.
- One run A of arm 1 held its torque for 377 s, because the answer to the free-motion
  prompt came late. Nobody touched the arm in that time: the residual stayed under 0.52 of
  the deadband on every joint.
- A run A of 2026-12-01 was stopped after 80 s, because nobody stood at the emergency
  stop. It is in no read.

### The A/B of the observer compensation (2026-12-02): not adopted, ended after the first run

Rule: sections 6, 7.8 and 7.13 with the targets of section 7.6. Arm 2 is arm 1f plus the
observer compensation that fades at rest (`dob_f` 10 Hz, `dob_rest_v` 0.03 rad/s,
`dob_rest_s` 0.1 s). By the exposure rule its first run on the arm was run B, and it was
read before run A. The run has 0 dropped ticks and 0 faults.

The layer stayed inside its bound. In motion the compensation torque was at most 0.27 to
0.50 of the deadband. At rest it was zero. The reference did not yield in free motion.

But the run cannot meet the `slow_pulse` target. The read takes the largest value over the
slow sweeps, and one sweep of that run is already over the target:

| Joint | Arm 1f, mrad at 0.05, 0.15, 0.25 rad/s | Arm 2, mrad at 0.05, 0.15, 0.25 rad/s |
|---|---|---|
| j1 | 0.52, 0.31, 0.21 | 0.76, 1.32, 0.30 |
| j2 | 0.53, 0.77, 0.15 | 0.77, 0.84, 0.08 |
| j3 | 0.71, 0.53, 0.38 | 0.45, 0.95, 0.36 |
| j4 | 4.29, 4.14, 1.58 | 1.85, 4.66, 1.98 |
| j5 | 1.57, 0.70, 0.58 | 0.54, 0.61, 0.53 |
| j6 | 0.83, 0.93, 1.20 | 2.28, 2.97, 2.32 |

The values of arm 1f are those of its first run B. The target is 4.5 mrad, and j4 reads
4.66 mrad at 0.15 rad/s. No later run can lower a maximum. So the owner ended the A/B
after that run, and the five other runs did not run. The observer compensation is not
adopted. Arm 3 is arm 1f plus the learned residual.

The other values of that run, next to the first run B of arm 1f:

| Metric | Arm 1f | Arm 2 |
|---|---|---|
| `tracking_rms`, mm at the tip | 1.812 | 1.403 |
| `stop_sway`, mm at the tip | 0.373 | 0.379 |
| `hold_jitter` in the 10 s hold, rad | 0.00114 | 0.00019 |
| `free_residual_rms`, N m | 0.181 | 0.182 |

The compensation helps where the bench of section 7.13 looked. At 0.05 rad/s the pulse of
j4 and of j5 fell to less than half, and the tip tracks better. It hurts where the bench
did not look. At 0.15 rad/s the first line of an RS00 motor is at 3.3 Hz, and the pulse of
j1, j3 and j4 rose there. On j6 it rose at every speed. A likely cause is the lag of the
compensation: its torque comes late and adds to the ripple. That cause is not tested. The
bench swept at 0.05 rad/s only, and that is a gap of the bench.

Correction (2026-12-02): the sentence "On j6 it rose at every speed" compares the run of
arm 2 with the first run B of arm 1f alone. The second run B of arm 1f reads 2.39, 1.96 and
1.69 mrad on j6. The run of arm 2 reads 2.28, 2.97 and 2.32 mrad. The pulse of j6 rose
through that day in every arm (section 7.15). So that run does not show that the
compensation raises the pulse of j6. The verdict does not change.

### The learned residual (2026-12-02): not run

Arm 3 did not run. No residual model went to the daemon, and no run of the arm carried
one. This is not a verdict of the A/B rule. It is also not the stop rule of section 7.8:
the model of the study beats the zero model on other runs (0.107 against 0.080 N m).

The owner decided it on the study of section 7.14. The model of the registered recipe
learns the feedback of the position loop. It learns the damping on the velocity reading
(-0.83 to -1.86 N m s/rad) and the spring of j6 (-14 N m/rad). Its output moves 0.05 to
0.11 N m from tick to tick. On the arm that is torque noise and a stiffer joint, and not a
correction of the model.

What the identified model misses in motion is a friction at low speed, 0.05 to 0.13 N m at
0.05 rad/s. The next layer puts it into the friction law (section 7.14, arm 4).

### The A/B of the low-speed friction term (2026-12-02): not adopted, ended after the first run

Rule: sections 6, 7.8 and 7.14 with the targets of section 7.6. Arm 4 is arm 1f with a
dynamics file that carries the low-speed term. The fit read `b1f_1_b` and `b1f_2_b`. Its
`static` is 0.159, 0.233, 0.257, 0.230, 0.140 and 0.155 N m (j1 to j6). Its `stribeck_v`
is 0.13 to 0.16 rad/s. By the exposure rule the first run of arm 4 was run B, and it was
read before run A. The run has 0 dropped ticks and 0 faults.

The layer stayed inside its bound. The term added at most 0.065, 0.114, 0.140, 0.068,
0.053 and 0.055 N m. Its bounds are 0.095, 0.160, 0.190, 0.100, 0.075 and 0.080 N m. The
residual stayed under 0.84 of the deadband. The reference did not yield in free
motion.

But under the rule of section 7.8 the run cannot meet the `slow_pulse` target. The read
takes the largest value over the slow sweeps, and j4 reads 4.59 mrad at 0.05 rad/s against
4.5 mrad:

| Joint | Arm 1f, first run B | Arm 1f, second run B | Arm 4 |
|---|---|---|---|
| j1 | 0.52, 0.31, 0.21 | 0.57, 0.46, 0.24 | 0.55, 0.38, 0.28 |
| j2 | 0.53, 0.77, 0.15 | 0.70, 0.81, 0.17 | 0.54, 0.51, 0.11 |
| j3 | 0.71, 0.53, 0.38 | 0.77, 0.74, 0.32 | 0.84, 0.19, 0.29 |
| j4 | 4.29, 4.14, 1.58 | 3.00, 2.51, 1.20 | 4.59, 4.37, 2.01 |
| j5 | 1.57, 0.70, 0.58 | 1.34, 0.61, 0.53 | 1.51, 1.10, 0.63 |
| j6 | 0.83, 0.93, 1.20 | 2.39, 1.96, 1.69 | 2.94, 2.31, 1.75 |

The values are in mrad at 0.05, 0.15 and 0.25 rad/s. The term is not adopted. The owner
first chose the five other runs for the record. The review of the rule then ended them
(section 7.15), and they did not run.

The value of j4 is close to what arm 1f shows by itself, 3.00 to 4.29 mrad. So this run
does not show that the term raises the pulse. The other values of the run, next to the
two run B logs of arm 1f:

| Metric | Arm 1f, first | Arm 1f, second | Arm 4 |
|---|---|---|---|
| `tracking_rms`, mm at the tip | 1.812 | 1.806 | 1.863 |
| `stop_sway`, mm at the tip | 0.373 | 0.360 | 0.445 |
| Tracking error of the swept joint, RMS over the slow sweeps, mrad | 3.88 | 3.77 | 3.15 |

The term does what the bench of section 7.14 said. Take the tracking error of the swept
joint in the 0.05 rad/s sweeps, as an RMS for j1 to j6. In the first run B of arm 1f it is
2.3, 2.3, 3.7, 7.4, 4.1 and 3.8 mrad. In the run of arm 4 it is 1.0, 1.5, 1.8, 6.0, 2.1
and 2.5 mrad.
The tip does not track better, and the sway after a stop is higher. A new attempt under the rule of section
7.15 is a new A/B in a new session.

### The new attempt on two layers (2026-12-02): the friction term is adopted, the compensation is not

Rule: sections 7.15 and 7.16 with the targets of section 7.6. The session ran from 18:08
to 22:09 in one motor power-up. A run B of arm 1 gave the lines. Seven sets followed in the
order reference arm, arm 4, arm 2, reference arm, arm 4, arm 2, reference arm. All 15 runs
have 0 dropped ticks and 0 faults, and no run was cut. The largest pause between two runs
is 24 minutes. The script answered the prompts, so the push bar was not read (section
7.16).

| Set | Arm | `tracking_rms`, mm at the tip | `stop_sway`, mm at the tip | `slow_pulse`, mrad | `slow_tracking`, mrad |
|---|---|---|---|---|---|
| 1 | reference | 1.750 | 0.459 | 3.74 | 3.87 |
| 2 | arm 4 | 1.712 | 0.426 | 3.57 | 2.86 |
| 3 | arm 2 | 1.256 | 0.423 | 4.53 | 2.25 |
| 4 | reference | 1.805 | 0.463 | 4.47 | 3.92 |
| 5 | arm 4 | 1.701 | 0.455 | 3.54 | 2.87 |
| 6 | arm 2 | 1.580 | 0.529 | 4.77 | 2.27 |
| 7 | reference | 1.702 | 0.444 | 4.00 | 3.82 |

The friction term, arm 4 against the reference arm:

| Check | Reference | Arm 4 | Tolerance or limit | Result |
|---|---|---|---|---|
| Aim `slow_tracking`, mrad | 3.87 | 2.86 | 0.50 | better |
| Guard `tracking_rms`, mm at the tip | 1.752 | 1.706 | 0.104 | same |
| Guard `stop_sway`, mm at the tip | 0.455 | 0.441 | 0.046 | same |
| Guard `slow_pulse`, mrad | 4.07 | 3.55 | 1.46 | same |
| Target `slow_pulse`, mrad | | 3.55 | at most 4.5 | met |
| Target `stop_sway`, mrad | | 0.66 | at most 1.0 | met |
| Target `hold_jitter`, mrad | | 0.16 | at most 0.3 | met |
| Target `free_residual_rms`, N m | | 0.197 | at most 0.26 | met |
| Free-motion `yield_mm`, mm | | 0.000 | at most 0.5 | met |

The friction term is adopted. Its `slow_tracking` is 26 % under the reference arm, and no
guard is worse. It joins the stack with the push bar open. Its push test is one run A with
the bottle, on a later day (section 7.16).

The observer compensation, arm 2 against the reference arm:

| Check | Reference | Arm 2 | Tolerance or limit | Result |
|---|---|---|---|---|
| Aim `slow_tracking`, mrad | 3.87 | 2.26 | 0.50 | better |
| Guard `tracking_rms`, mm at the tip | 1.752 | 1.418 | 0.104 | better |
| Guard `stop_sway`, mm at the tip | 0.455 | 0.476 | 0.046 | same |
| Guard `slow_pulse`, mrad | 4.07 | 4.65 | 1.46 | same |
| Target `slow_pulse`, mrad | | 4.65 | at most 4.5 | not met |
| Target `stop_sway`, mrad | | 0.74 | at most 1.0 | met |
| Target `hold_jitter`, mrad | | 0.17 | at most 0.3 | met |
| Target `free_residual_rms`, N m | | 0.181 | at most 0.26 | met |
| Free-motion `yield_mm`, mm | | 0.000 | at most 0.5 | met |

The observer compensation is not adopted. It has the larger gain: `slow_tracking` is 42 %
under the reference arm, and the tip tracks 19 % better. But its `slow_pulse` is 4.53 and
4.77 mrad in its two sets, and the mean of 4.65 mrad is over the target of 4.5 mrad. The
three reference sets read 3.74, 4.47 and 4.00 mrad. The bench of section 7.16 said the
same: the compensation raises the pulse at 0.15 and 0.25 rad/s.

By section 7.16 the friction term joins the stack. The stack is arm 1f with the dynamics
file `reads/dynamics_arm4.json`.

The record of the session has two points that the plan did not have:

- The second run B of arm 4 did not start from the usual rest. Its j2 was 9 degrees off,
  past its upper limit. Something moved the released arm in the wait before that run. The
  daemon pulled j2 back, the walk to the home pose ended as in every run, and the plan
  ran whole. The run stays in the read. That was decided before any of its metrics was
  read.
- The reader refused the first try at the verdicts. It took the segment times of a log for
  unix times, and they are on the clock of each run. So it saw a wrong order of the sets.
  The fix takes the run times from the clock pairs of each log. The values of the metrics
  did not change, and no verdict existed before the fix.

### The run with no ROS (2026-12-03): the direct path is accepted, and the friction term passes its push test

Rule: section 7.18 with the targets of section 7.6. The session ran from 21:08 to 23:19 in
one motor power-up. A run B of arm 1 through the ROS path gave the lines. Three sets
followed in the order ROS path, direct path, ROS path, all with the adopted stack. All seven
runs have 0 dropped ticks and 0 faults. The daemon refused no command, and no run was cut.
The largest pause between two runs is 43 minutes. The owner answered the prompts and hung
the bottle in every run A.

The first short run through the direct path ran twice before the session, at 20:50 and at
21:02. Both runs gave the four facts of section 7.18: no fault, no refused command, whole
marks, and a telemetry file that `maker-arm-cli read` accepts. The first of them had a wrong
jaw value (below). The second had the registered value, and its jaw command is -0.11337 rad,
as in every run through ROS.

| Set | Path | `tracking_rms`, mm at the tip | `stop_sway`, mm at the tip | `slow_pulse`, mrad | `slow_tracking`, mrad |
|---|---|---|---|---|---|
| 1 | ROS | 1.691 | 0.523 | 8.21 | 3.87 |
| 2 | direct | 1.800 | 0.541 | 8.98 | 4.29 |
| 3 | ROS | 1.750 | 0.519 | 9.51 | 4.38 |

The ROS sets are read with their `traj` marks in the timing of the direct path, as section
7.18 says. Their marks ended 1 to 61 ms after the last row.

| Check | ROS path | Direct path | Tolerance or limit | Result |
|---|---|---|---|---|
| Guard `tracking_rms`, mm at the tip | 1.721 | 1.800 | 0.103 | same |
| Guard `stop_sway`, mm at the tip | 0.521 | 0.541 | 0.052 | same |
| Guard `slow_pulse`, mrad | 8.86 | 8.98 | 3.19 | same |
| Guard `slow_tracking`, mrad | 4.12 | 4.29 | 0.54 | same |
| Target `stop_sway`, mrad | 0.75, 0.73 | 0.76 | at most 1.0 | met |
| Target `hold_jitter`, mrad | 0.15, 0.12 | 0.18 | at most 0.3 | met |
| Target `free_residual_rms`, N m | 0.214, 0.225 | 0.226 | at most 0.26 | met |
| Target `slow_pulse`, mrad | 8.21, 9.51 | 8.98 | at most 4.5 | not judged |
| Free-motion `yield_mm`, mm | 0.000, 0.000 | 0.000 | at most 0.5 | met |
| Push `yield_mm`, mm | 20.4, 16.6 | 15.4 | at least 2 | met |

The direct path is accepted. No guard is worse, the direct set meets every target that both
ROS sets meet, and both bars hold in all three sets. By section 7.18, `maker-arm-cli run` is
the path of section 7.1 for every later run, and the lab's run client leaves this
repository.

The push test of the friction term (section 7.16) passed. It was the run A of the first ROS
set: a load of 5.1 N gave a `yield_mm` of 20.4 mm. The friction term stays in the stack.

What decided the verdict, and what the session does not show:

- The tip tracking of the direct set is 4.6 % over the ROS path. Under the 3 % share of the
  first text of section 7.18, that guard reads worse. The 6 % share came before any direct
  set, from the three reference sets of 2026-12-02. There the middle set of one path was
  also 4.6 % over the two outer sets. So this session cannot tell a path effect of that size
  from the spread of one path.
- All four guards of the direct set are over the ROS mean, by 1.3 to 4.6 %. Each one is
  inside its tolerance. One direct set has no mean.
- `slow_pulse` is over its target on both paths: 8.2 to 9.5 mrad against 4.5 mrad. The line
  run was the first long run after the power-up, with J4 at 28 to 31 C. The runs B of the
  sets ran with J4 at 35 to 38 C. The first line of j4 is 0.361 N m, against 0.258 N m in
  the session of 2026-12-02. So the lines of this session do not suit the warm arm. A later
  session warms the motors before its line run.
- With the ROS marks as they were written, every guard also reads the same (`stop_sway`
  0.517 against 0.541 mm). That read is a diagnostic. It is not the verdict.

The record of the session has four points that the plan did not have:

- Section 7.18 changed four times on the day of the session. The owner approved each change
  before the data that it concerns. The jaw value changed twice. The first text gave 0, and
  the first correction gave 0.0040112 m. The telemetry of the first short run then showed
  that the value on the wire is the position of one jaw: 0.0020056 m. The timing of the
  marks and the 6 % share came from the recorded sets of 2026-12-02, before the first run.
  The target condition changed after the first ROS set and before any direct set.
- In the first short run the jaw command was -0.19254 rad, and the jaw opened from -0.128 to
  -0.183 rad. The owner then closed the jaw by hand. So the second short run started with
  the jaw past its limit, and the daemon counted 450 clamped ticks before the first command.
- The run A of the first ROS set held its pose for 438 s at the prompt `push_free`, because
  no answer came. The arm was under torque for 9.8 minutes, against the limit of 4 minutes
  of section 7.2, and J3 reached 59 C. The stop limit is 60 C. The run stays in the read:
  its trajectories ended before that prompt. From the next run on, the session script
  answers a prompt that waits for 60 s, and such a run A runs again. No later prompt waited
  over 17 s.
- `maker-arm-cli run` refuses the SRDF `home` as `--home`, because its values lie on the
  edge of the limit margin. The direct runs used 0, -0.156, 0.149, 0, 0, 0.
