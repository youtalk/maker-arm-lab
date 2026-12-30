# MS5: the production desk and the wrist camera

Date: 2026-12-18.

On 2026-12-17 the owner moved the Maker Arm to its production desk. This report records what the
first two days there measured, 2026-12-17 and 2026-12-18, and what each result means for the
work that follows. It covers the fixed trajectory set on the new desk and the supply drops. It
also covers the calibration of the wrist camera, the first reads of part positions through that
camera, and the camera's USB link. The overhead camera is not mounted yet. Section 8 holds the
proposal for its place.

The session ledgers are `~/data/maker-arm-ms5/README.md` (the wrist camera) and
`~/data/maker-arm-ms5/control/README.md` (the arm). The session tools are in
`~/data/maker-arm-ms5/wrist/tools/`. They are in no repository yet, and this report adds no
code. All powered runs went through the serve daemon of maker-arm-rs under the control stack
that the reads of 2026-12-03 adopted (`docs/ms5-foundations.md` section 7).

Two kinds of numbers are in this report. A registered number had its rule in the ledger before
the data. A post hoc number came from a change made after the data, and the text marks it.

Terms used below:

- A look is one held pose of the arm from which the wrist camera records frames.
- The mount is the pose of the camera in `link_007`, the gripper's link.
- A zero is the offset between the angle that a joint reports and its true angle.
- A play is a free motion in the structure that the joint encoders do not see.

## 1. Lessons

1. The simulator puts the desk top at the base origin. On the real arm the desk top is 33.7 mm
   under it with the arm's own plate, and 43.7 mm under it on this desk (section 2).
2. The real wrist camera does not sit where the simulator has it. It is 56 mm further from the
   tool axis and 44 mm nearer to the wrist along that axis. It is also turned half a turn about
   its optical axis. With the camera straight down, the jaws reach 152 mm under it. So the
   planned look from 0.12 m is impossible, and a straight-down look puts the gripper over the
   part (sections 5.6 and 6.1).
3. The arm's zeros are off by degrees: -1.4, -5.1, -3.6 and +1.8 degrees on J2 to J5
   (section 5.6).
4. The base post has a tilt play of 1.9 degrees. It switches side where the J2 torque changes
   sign. A look near that torque read about 7 mm off, because the model did not know the side
   (sections 5.4, 5.5 and 5.7).
5. A fit of the arm's model with a missing term returns wrong zeros at a nearly equal pixel
   error. Three guards found this: a read that needs no arm model, runs that the fit never saw,
   and a ruler (sections 5.2, 5.3 and 5.5).
6. A mask seen from the side includes the part's side faces. The position rule must move the
   edges that face the camera back, or the position leans 2 to 4 mm toward the camera
   (section 6.2).
7. With these in place, the wrist look reads a 2x4 brick to 0.5 to 0.6 mm with the camera's
   pose from tags in the frame. With the pose from the joint angles it reads to 1.7 to 1.8 mm
   (section 6.5). Both are inside the limits of the MS5 plan.
8. The motor supply drops out about once in 2.5 powered hours, at no special load. Until a new
   supply is in place, no plan can put the gripper over the iPad (section 4).
9. The wrist camera leaves the USB bus in about two of nine passages of one wrist pose, and
   only under power. The cause is open (section 7).
10. The shelf stands on carpet and sways. The joint encoders measure the arm against its base,
    so no read of this report sees that sway (section 3).

## 2. The rig

The arm stands on the top of a three-tier shelf, and the shelf stands on carpet. A wall is
0.24 m from the base center on the arm's right side. A printed plate of 10 mm is screwed to the
shelf top. The arm's own plate (100 x 200 x 8 mm) is bolted to it.

Heights above the shelf top, from the vendored meshes and the 10 mm plate:

| Part | Height, mm |
| --- | --- |
| Printed mount plate | 0 to 10 |
| The arm's plate | 10 to 18 |
| J1 motor, inside a printed post | 18 to 69 (post to 72) |
| Base origin of the URDF (the middle of the J1 motor) | 43.7 |
| Cap with a thin bearing ring | 72 to 82 |
| Shoulder block | from 77 |
| J2 axis | 133 |

`core/layout.py` puts the desk top at z = 0 of the base frame, and `mj/scene.py` does not move
the base. So the simulated arm stands 33.7 mm deeper in its desk than a real arm on its own
plate. It stands 43.7 mm deeper than this one. `real/rig.py` has `desk_z` for this value.

An iPad Air 11 (M2) lies flat on the shelf top in front of the arm. Its center is about 0.43 m
ahead of the base axis. It shows a board of six AprilTag 36h11 tags of 49.26 mm at true
size. The glass is 6.1 mm above the shelf top, that is z = -37.6 mm in the base frame. The iPad
is in front of the arm, not under it, for one reason: after a torque loss the arm falls about
straight down, so no gripper point is ever above the glass. At home the jaw points reach
x = 0.268 m. With a keep-off of 0.03 m, the board center must be at x = 0.39 m or more.

The wrist camera is a USB camera on the gripper, 640 x 480 YUYV at 30 frames per second. The
tools write every third frame with its arrival time, and join frames, telemetry and segment
marks by time.

## 3. The fixed trajectory set on the new desk

The fixed set of `docs/ms5-foundations.md` section 7.7 ran once on 2026-12-17 (runs `g0`,
`gS1_a`, `gS1_b`: refused 0, fault 0, dropped 0). The table compares it with the three sets of
2026-12-03 at the old desk (`e_R1`, `e_D1`, `e_R2`).

| Metric | New desk | 2026-12-03 sets |
| --- | --- | --- |
| tracking_rms, tip, mm | 1.612 | 1.691, 1.800, 1.750 |
| stop_sway, tip, mm | 0.530 | 0.523, 0.541, 0.519 |
| hold_jitter, tip, mm | 0.100 | 0.099, 0.089, 0.079 |
| hold_drift, tip, mm | 1.190 | 0.535, 0.289, 0.246 |
| free_residual_rms, largest joint, N m | 0.197 (J2) | 0.226 (J2, `e_D1`) |

The tracking, sway, jitter and residual rows are at their 2026-12-03 values. By joint, the
tracking error of J1 is about twice its 2026-12-03 value (1.84 against 0.88 mrad), and those of
J2 and J3 are lower. Two rows are not a clean comparison:

- The hold_drift value is one event. In the 60 s hold, with the command constant, J1 swung at
  4.65 Hz for 2 s. It grew to 4.5 mrad in 1.2 s, which is 1.2 mm at the tip, and the joints then
  rested at new points. The other 56 s read as on 2026-12-03, and the 13 short holds read 0.00
  to 0.06 mm. Nothing touched the shelf and nobody walked by. The cause is open: a burst of the
  control loop with the shelf is possible.
- The slow_pulse row is higher on J1, J2, J5 and J6 (3.24, 3.15, 4.03, 5.85 mrad against 0.68
  to 4.05) and lower on J4 (5.24 against 8.21 to 9.51). Plan B ran at the slowest loop rate of
  any set, a median tick of 5.946 ms against 5.0 to 5.6 ms. The CAN adapter makes seven serial
  round trips per tick, and its rate varies between runs.

In a later hold of 150 s the owner shook a corner of the shelf. J1 swung at 3.7 Hz for 2.2 s,
with a peak of 10.2 mrad, and the motion ended within 0.4 s. So the shelf with the arm on it
has its own motion near 4 Hz.

Every metric above comes from the joint encoders. It is the arm against its base. The sway of
the shelf in the room is not in it. A camera that does not stand on the shelf sees that sway as
an error.

## 4. Supply drops

The motor supply is a generic 48 V, 15 A adapter behind an e-stop box. On 2026-12-18 the motor
power dropped out during a hold, in the tenth look of run `loadA`. The arm fell onto the shelf
in front of the iPad, and nothing was damaged. Nobody touched the e-stop.

- The records show the same sequence as on 2026-11-30: one torque value at the end of its
  scale, then zero torque on every motor, then feedback timeouts on all seven motors. The
  daemon released the arm, and every motor restarted with torque off.
- The load is not the cause. Over all 99 daemon logs (17470 powered seconds), the sum of the J2
  and J3 torques was 5.5 N m or more for 12068 s, with peaks of 9.6 N m. The two drops came at
  5.75 and 6.15 N m.
- The rate is two drops in 4.9 powered hours since 2026-11-29. At that rate a chain of ten
  minutes meets a drop in about 7 % of the cases. At the rate of 2026-11-19 it is about 18 %.
- The firmware reports no bus voltage. So the logs cannot tell the adapter from the e-stop box
  or the wiring between them. The records of November point at the supply: the arm also dropped
  with the drivers disabled, and once with no CAN traffic.
- This recovery works: press the e-stop, switch the AC off for about one minute, switch it on,
  wait about 30 s, then release the e-stop.

Two rules follow. A plan keeps every gripper point off the iPad, as section 2 says. The
registered wrist look, which must hold the gripper over the part, waits for a new supply.

## 5. Calibration of the wrist camera

The calibration finds the mount and, with it, the errors of the arm's model. The unknowns are
the mount, the pose of the iPad's screen for each run, and the named terms of the arm's model.
The data are the pixels of the tag corners in every look. A planner picks the look poses from
random samples. Each pose must pass three rules:

- The tags are in view above the jaws.
- Every gripper point is off the iPad and off the wall.
- A safe straight walk leads to the pose from the pose before it.

Before the real arm, the whole chain ran on the daemon's simulated arm with drawn frames. It
found an injected mount again to 0.13 mm and 0.015 degrees, at 0.49 px.

### 5.1 The first run did not close

Run `real2` (12 looks, six tags in each) gave 9.74 px, against 0.52 px in the rehearsal. The
fitted screen was 14 degrees off level. Each view alone was sound: the camera pose from one
view's tags fits to 0.19 to 0.53 px.

A pair test needs neither the mount nor the screen. For two looks, the motion of the link and
the motion of the camera must turn by the same angle. Over the 66 pairs, the camera's turn
minus the arm's turn was 3.84 degrees rms and 9.04 degrees at worst. So the forward kinematics
of the arm was off by degrees.

These causes were ruled out:

- A wrong sign on J4, J5 or J6.
- A scale on J6.
- The focal length and the image center.
- The size of the board on the screen.
- A camera that moves on the gripper. The gap between the jaws stays within 3 px in the image
  over ten looks.

A zero on the pitch joints (J2, J3, J4) helps: one zero of -10 degrees on J3 gives 3.56 px. But
12 looks do not give each joint's share. The most folded look also did not fit with the other
eleven under any set of zeros.

### 5.2 A ruler agrees that the model is off

At rest, the lowest point of the jaws is 55 mm above the shelf top by a ruler. The URDF with
the reported angles gives 92 mm. The zeros fitted on the 12 looks give 32 to 48 mm. So a
measurement with no camera shows the same two facts: the model is off, and zeros alone do not
repair it.

### 5.3 The sweep run found a play

Run `sweepA` starts from one middle pose and moves each joint alone through seven stops, 49
looks in all. Its read needs no arm model: for each joint it compares the camera's turn with
the encoder's turn.

J1, J4, J5 and J6 read scales of 0.97 to 1.00. J2 and J3 read 1.126 and 1.054, and the cause is
a step, not a slope. In the J2 sweep the camera turns 1.87 degrees more than the encoder
between J2 torques of +0.29 and -0.17 N m. It then stays there. In the J3 sweep the same step
comes where the J2 torque changes sign, while the J3 torque stays at 3.3 to 4.1 N m. Frame by
frame, the step takes 0.1 to 0.2 s at the end of a move.

So the structure has a play of about 1.9 degrees that the encoders do not see. The play
switches side with the sign of the J2 torque.

The pixel fit shows why a model-free read is needed:

| Model fitted on `sweepA` | Fit, px | `real2` held out, px | Zeros of J3 and J4, degrees |
| --- | --- | --- | --- |
| Zeros of J2 to J5 only | 1.925 | 5.9 | -15.7, +6.1 |
| The same with a play | 0.63 to 0.68 | 1.9 to 2.0 | -5.4, -3.5 |

The first row has a small error and wrong zeros. A check in simulation shows the same failure,
on an arm drawn with a J4 scale of +3 %. With that scale in the model, the fit gives the zeros
within 0.4 degrees at 0.66 px. Without it, the fit gives zeros that are wrong by 1 to 5.5
degrees, at 0.75 px.

### 5.4 Hand tests place the play in the base post

With the torque off, the tools recorded the camera and the joint angles while the owner moved
the arm by hand.

- A lift of the elbow pitched the camera by 1.0 to 1.4 degrees that the encoders did not see.
- Rocking the shoulder block sideways rolled the camera by 1.4 to 1.6 degrees from side to side.

The tilt goes both ways, in pitch and in roll. So it is not the gear of J2, which can only
pitch. The pivot of the motion is 4 to 10 cm above the shelf top. The cleanest test, the
sideways rocking, gives 5 cm. That is inside the base post, at the height of the J1 motor. The
part that gives is not known: the output of J1 and its support bearing are a guess from the
geometry. The owner felt no rattle by hand and saw no seam open.

One limit applies to these tests. With no torque the arm falls forward until the gripper rests
on the shelf. So a hand test is a closed chain, and its tilt sizes do not compare with the 1.9
degrees of the powered runs.

### 5.5 Loaded looks and the model on runs it never saw

Run `loadB` has 59 looks that a planner chose by their J2 torque, from the gravity term of the
dynamics model: a middle pose at 1.0 N m or more, far looks, and folded looks at -0.9 to
-1.5 N m. That gravity term agrees with the measured J2 torque over 61 looks: correlation
0.982, rms difference 0.131 N m. Run `real4` repeats the 12 looks of `real2`. A first try of
the same plan, `loadA`, ended at its tenth look with the supply drop of section 4.

The model of the evening before, fitted on `sweepA` and `real2`, read both new runs without a
new fit. The spread of the screen's center across looks is the measure, because the screen does
not move.

| Run never seen by the fit | Looks | Spread across the desk, mm rms | Spread in height, mm rms |
| --- | --- | --- | --- |
| `loadB` | 59 | 0.76 (worst 1.81) | 0.83 (worst 3.12) |
| `real4` | 12 | 0.85 (worst 1.64) | 1.46 (worst 2.57) |

For comparison, an earlier test held `real2` out of a fit on `sweepA` alone. The spread across
the desk was 1.94 mm with the full model, 6.30 mm with zeros only and 16.30 mm with the plain
URDF.

### 5.6 The adopted model

The adopted fit uses all four runs, 126 looks (`sweepA` 44, `real2` 11, `loadB` 59, `real4`
12), at 0.732 px.

| Term | Value | Range over the variants |
| --- | --- | --- |
| Zero of J2 | -1.351 degrees | -0.9 to -1.6 |
| Zero of J3 | -5.058 degrees | -4.8 to -5.9 |
| Zero of J4 | -3.620 degrees | -3.2 to -3.7 |
| Zero of J5 | +1.772 degrees | +1.66 to +1.78 |
| Tilt play of the base | 1.9 degrees, pivot 47 mm above the shelf top | |
| Compliance on the J2 torque | -0.381 degrees per N m | |
| Camera in `link_007` | (86.04, 3.34, -74.47) mm | |

The simulator has the camera at (30, 0, -118) mm in `link_007` (`WRIST_CAM_UNVERIFIED` in
`robots/frames.py`). The real camera is also turned half a turn about its optical axis against
the simulator's. Its pitch against the tool axis is about 30 degrees, as in the simulator.

With this model the screen's center spreads 0.57 to 0.83 mm across the desk and 0.65 to 1.33 mm
in height over the four runs. The calibration stops here, at about 1 mm.

The data do not decide these points:

- The height of the pivot. The fit holds it at 47 mm, and a free pivot moves to 63 or 88 mm at
  the same error.
- Whether the tilt axis turns with J1. Both models fit (0.732 and 0.770 px), over a J1 range of
  -43 to +33 degrees.
- Where the compliance is, in the base or in the gear train of J2.
- Four looks with J1 at +19 to +33 degrees read 1.3 to 2.3 mm high. No term that was tried
  removes this.

### 5.7 The play is a switch on the J2 torque

The first model chose the side of the play by the J2 torque: the low side under -0.35 N m, the
high side over +0.10 N m, and the middle between the two. A study on 2026-12-18 fitted the
side of the play for each look alone, with every other term held, over 153 looks of six runs.

| J2 torque of the look, N m | Looks | Side that fits |
| --- | --- | --- |
| -0.26 and under | 16 | Low side, all 16 |
| -0.21 and -0.17 | 2 | One in the middle, one on the low side |
| -0.01 and over | 135 | High side, all 135 |

So the play is a switch with a narrow band, and the first band was too wide on the low side.
The lower threshold moved from -0.35 to -0.25 N m. The upper threshold stays, because the only
looks between -0.25 and +0.10 N m are five looks of one sweep.

Two limits remain. This change is post hoc, and its test is the next registered read. The
measured J2 torque at one pose moved between -0.26 and -0.38 N m over four runs. The friction
of the reducer is in it. The gravity term of the dynamics model at the look's pose is a
steadier variable for the switch. It is not built.

## 6. The wrist look

The wrist look gives the position and the heading of a part on the desk from one mask in one
wrist frame. SAM 2.1 (small) makes the mask from one point per part.

### 6.1 The real mount changes the look

With the camera straight down, the lowest point of the jaws is 152 mm under the camera and
41 mm off its axis. The MS5 plan has a look from 0.12 m. At that height the jaws are 32 mm
under the glass. From 0.20 m the jaws are 48 mm over the glass, and from 0.25 m they are 98 mm
over it. So a straight-down look holds the gripper over the part. For a read on the iPad it
holds the gripper over the iPad, and by section 4 that read waits for the new supply.

The reads of this report use side views from the 12 looks of the calibration, where the
gripper is never over the iPad. They are a pilot, not the registered read.

### 6.2 The position rule and the side-face step

The rule projects the mask's outline onto the plane of the part's top and takes the rectangle
of the smallest area. The rectangle's center is the position, and its long side is the heading.

From the side, the mask includes the side faces that face the camera. In the top plane those
faces lie between the part and the point under the camera, so the rectangle grows toward that
point. On exact outlines of a 2x4 brick, the lean does not depend on the camera's height. It is
0.5 mm at 10 degrees off the axis, 1.4 mm at 20 degrees and 2.4 mm at 30 degrees.

The side-face step repairs this. The edges of the rectangle that face the point under the
camera move back by the ratio of two camera heights: the height over the part's top and the
height over the surface that the part stands on. A test used the exact outlines of four bricks
in 96 drawn views of the 12 looks. With the step, the mean error is (0.01, -0.02) mm and the
worst case is 0.67 mm. Without it, the mean error is 3.75 mm toward the camera.

Real bricks agree with the step. A rest look with no torque took the camera's pose from two
tags. It read ten 2x4 bricks on the shelf at 0.17 to 0.21 m, 31 to 47 degrees off straight
down.

| Rule | Long side, mm | Short side, mm |
| --- | --- | --- |
| True size | 31.8 | 15.8 |
| With the step, eight bricks | 31.69 +- 0.34 | 15.79 +- 0.26 |
| Without the step | 31.4 to 37.1 | 17.5 to 25.1 |

The other two bricks touch a neighbor in the image and read 30.0 and 34.9 mm on the long side.
Parts that touch are the failure case of a mask from one point. The sparse layouts of the
registered read do not have that case. A heap does.

### 6.3 Expected error before the pilot

Two checks ran before the pilot.

- The camera's pose from the joint angles, tested on the recorded tag looks of the two runs
  that the fit never saw (418 tag looks, ranges 0.34 to 0.53 m): 0.93 mm rms on the desk, 1.69
  mm at the 95th percentile. The error grows with the view angle: 0.8 mm under 35 degrees off
  straight down, 1.05 mm from 35 to 55 degrees, 2.0 mm over 55 degrees.
- The whole chain on drawn frames with the real lens distortion (96 frames, 384 reads): a
  spread of 0.53 mm and a bias of 0.59 mm away from the camera. The cause of the bias is that
  the mask ends about one pixel row short at the bottom of a dark side face.

### 6.4 The pilot's rule

The rule went into the ledger before the first run.

- The scene: the iPad shows a template with four tags and four brick outlines, and four 2x4
  bricks lie on the outlines, placed by hand. The 12 looks are those of the calibration.
- The `frame` path takes the camera's pose from the tags in the same frame. It tests the mask
  and the rule alone.
- The `chain` path takes the camera's pose from the joint angles and torques through the
  adopted model. It is the path of real operation and the primary row. The screen's pose is
  fitted on the tag looks of the same session.
- The limits are those of the MS5 plan, four times the simulator's nominal noise of the wrist
  look: a spread of 2.0 mm, a bias of 2.0 mm, a heading spread of 8 degrees and a miss rate of
  0.20. The spread is one standard deviation of the x and y errors about their means.
- Known limits of the truth: the hand places a brick to about 0.5 mm.

### 6.5 Results of the two pilot runs

Run `wl1a` lost its last three looks to a camera drop (section 7). Run `wl1b` repeats it with
the scene untouched. Each look gives 8 frames and 4 bricks. The ranges are 0.34 to 0.43 m, 29
to 53 degrees off straight down. No read missed a brick.

| Run | Looks | Reads | Path | Spread, mm | Bias, mm | Worst, mm | Heading spread, degrees |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wl1a` | 9 | 288 | frame | 0.49 | 0.18 | 1.77 | 1.5 |
| `wl1a` | 9 | 288 | chain | 1.70 | 0.54 | 8.66 | 1.5 |
| `wl1b` | 12 | 384 | frame | 0.59 | 0.28 | 2.29 | 1.9 |
| `wl1b` | 12 | 384 | chain | 1.81 | 0.24 | 9.95 | 1.9 |

All four rows are inside the limits.

In both runs one look carries most of the chain spread. Look 00, the most folded one, reads 6.6
and 7.6 mm off. Its J2 torque is -0.34 and -0.35 N m, inside the first band of section 5.7, so
the model took the middle of the play. Section 5.7 shows that the look is on the low side. With
the new threshold the chain rows become:

| Run | Path (post hoc) | Spread, mm | Bias, mm | Worst, mm |
| --- | --- | --- | --- | --- |
| `wl1a` | chain | 0.73 | 0.35 | 2.98 |
| `wl1b` | chain | 0.89 | 0.42 | 4.59 |

Three more readings of the two runs:

- The chain error repeats by look. Look 02 reads (-1.2, +1.4) mm in the first run and (-1.6,
  +2.2) mm in the second. Look 06 reads 1.0 and 0.6 mm off. The other looks, apart from look
  00, are under 0.6 mm in both runs. So what remains is an error of the model at some poses,
  not noise.
- Each brick's mean position agrees between the runs to about 0.3 mm. Its offset from the
  outline, up to 1.1 mm, is the hand placing, with any constant error of the rule.
- A second way to choose among SAM's masks, by the expected area, is no better (0.50 and
  1.76 mm in the first run).

So the mask and the rule are good to about 0.5 mm on single bricks, and the camera's pose from
the joints adds the rest. The play of the base is the largest part of that rest.

### 6.6 The look in the perception worker

The perception worker takes the look for the heap client (`perception_stack/rules.py`,
`wrist_look`). It uses the rule of section 6.2. It differs from the pilot in two points:

- It starts from the overhead camera's read of the part, which is some mm off. The pilot had one
  point on each brick.
- It accepts a mask only if both sides are within 4 mm of the size that the overhead camera read, and
  the center is within 15 mm of the place. Otherwise there is no look.

A read on 2026-12-29 ran this call on the recorded frames of both pilot runs, with the limits of
section 6.4 written down before. The start of each read had an error of 4 mm per axis and the size an
error of 1 mm per side (one standard deviation).

| Run | Reads | Path | Misses | Spread, mm | Bias, mm | Worst, mm | Heading spread, degrees |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wl1a` | 288 | frame | 0.014 | 0.63 | 0.33 | 6.88 | 1.8 |
| `wl1a` | 288 | chain | 0.024 | 0.82 | 0.46 | 6.79 | 1.7 |
| `wl1b` | 384 | frame | 0.031 | 0.71 | 0.46 | 9.58 | 2.5 |
| `wl1b` | 384 | chain | 0.036 | 0.95 | 0.54 | 11.05 | 2.7 |

All rows are inside the limits. More results of the same read:

- The size check causes 32 of the 37 misses. It does not stop every bad mask: two of the 656 finds on
  the frame path are 7 and 10 mm off, each a part of a brick with the gap beside it.
- A check for false finds did not pass as written. It took 100 places over 25 mm from the four
  bricks, and four gave a find. All four are real bricks beside the iPad, which the layout does not
  list. A second check, set after this result, took 200 places on the glass only. It gave one find, a
  black patch of a tag.
- The ten bricks of the rest look (section 6.2) lie at 0.17 to 0.21 m, about the range of a look in
  the heap. They gave one miss in 100 reads.
- A call takes 14.5 ms (median, 48 ms at most) on the desktop GPU.

A frame of this camera arrives 27 ms after its exposure (median over 142 moves of six runs, 10 to 35
ms from the 5th to the 95th percentile), counted when OpenCV returns it. The rig key
`wrist_latency_s` takes that value, because the arm moves while the client takes a look.

This read does not cover a look with the gripper over a heap, other parts than the 2x4 brick, or
parts that lie on other parts.

## 7. The wrist camera's USB link

The camera failed in two ways.

### 7.1 It leaves the bus in powered motion

This happened twice in nine passages of one wrist pose, and at no other pose. The pose is J3
49, J4 -28, J5 +13 and J6 +34 degrees. The kernel shows that the camera left the bus and came
back within 0.2 s. The records rule out four causes:

- The cable's reach. At both drops the camera was in the middle of the volume that the runs
  visit, and no fixed point makes both drops the far end of a cable.
- A pull on the wrist. Over 144 holds with J6 from -74 to +96 degrees, the holding torque of J6
  has no trend with the angle.
- The pose alone. With the torque off, the owner turned J6 by hand from -139 to +144 degrees,
  and the camera did not drop. The cable is taut only near the positive end of J6.
- A change of the cable between the runs. The owner did not touch it between a run with a drop
  and a run without one.

Two candidates are open: a contact that opens for a moment in powered motion, and noise from
the motor drive where the cable lies against a motor.

### 7.2 It refuses a stream after a pause

Four times the first stream after a pause failed with a protocol error, and a re-plug repaired
it. The device is under USB autosuspend, so a failed resume is a candidate. A stream of 13
minutes with the arm off, followed by a new stream, did not fail.

### 7.3 Work-arounds

The tools now work around both failures. One recording stays open for a whole session. The
capture tool opens the stream again after 15 failed reads in a row, through the device link
that follows a new device node. In a test, a forced drop cost a gap of 1.2 s. This path did not
meet a real drop yet. A rule that keeps the device out of autosuspend needs root.

Before all this, the camera through a USB-C hub gave the same protocol error at every stream.
It works on a port of the PC.

## 8. The overhead camera's place (a proposal, not measured)

The owner wants the iPhone on a tripod in front of the arm, not above it. A study with the
simulator's geometry gives this proposal:

- The lens is 0.90 to 1.00 m above the desk and 0.60 to 0.70 m ahead of the base axis, on the
  center line, and looks at the desk point 0.15 m ahead of the base. The view is then 25 to 30
  degrees off the vertical.
- At 0.65 m ahead and 0.95 m high, the range to the heap is 1.05 m, a depth cell on the desk is
  5.6 x 6.2 mm, and a depth error of 5 mm shifts a point by 2.2 mm on the desk.
- Three rules: the lens is 0.85 m high or more, which is out of the arm's reach (0.776 m). The
  tilt at the heap is 30 degrees or less. The range is 1.1 m or less.

Two consequences are known before any frame:

- The warp of the desk plane to the simulator's top-down view is wrong off the plane. A gripper
  0.12 m above the desk shifts by about 7 cm. So a policy run needs the simulator's camera at
  the measured pose.
- A tripod on the floor and an arm on a swaying shelf are two bodies. The tripod can stand on
  the shelf top, and reference tags on the shelf top, found again in every frame, measure what
  remains.

The field of view in the study is an estimate. The first `camera_info` of the real phone
replaces it.

### 8.1 The parts read from the tripod

A check on 2026-12-30 with drawn frames showed that the perception worker's `parts` call did not
hold its limits from this place. No real frame of the phone exists yet. There were two causes:

- The mask of a brick includes its near sides, as in section 6.2. They add about 5 mm to the
  footprint and move the center toward the phone.
- An error of 2 mm in the calibrated height of the camera, or in the depth, turns a 9.6 mm brick into
  a `tall` part. The limit is 11.6 mm.

The call now works like this:

- It reads the footprint with the rule of section 6.2.
- It levels every depth frame first. The median height of the bare desk, 3 to 13 cm ahead of the tray,
  must be the rig's `desk_z`. The difference counts as one bias of the depth, up to 40 mm, and comes
  off along each cell's ray. So nothing may lie on that strip of the desk.
- A depth cell belongs to the part whose mask its center is in. Before, each pixel took the nearest
  cell, which gave a part the floor's height along its edges.
- The height of a flat part is the median of the points on its top. Before, it was the 90th
  percentile of the whole mask, which 1 mm of depth noise lifts by more than 1 mm.
- A part is a slope when a 45-degree ramp up from one of its edges explains the points near that edge
  better than a flat top does, and clearly better than at the opposite edge. The edge is one end of
  the long side, or any edge of a square. No slope is taller than one brick. Before, the rule fitted
  one line over the whole length, so a 2x4 slope with its long flat top always read as a brick.
- A ramp that goes down away from the camera covers about one depth cell. Its edge is read on the
  floor, and it counts only if the outline then comes out square.

The table compares both versions on frames from an analytic drawing: the seven layouts of the iPad,
four draws each, 1 mm of depth noise per cell and 1.2 mm of error in the camera's height (both one
standard deviation). The masks are exact, so the model's own errors are not in it.

| Layouts | Version | Shift toward the phone, mm | Size error, mm | Heading error, degrees | Wrong class |
| --- | --- | --- | --- | --- | --- |
| five with 2x4 bricks at a distance or in a cluster | before | 1.1 to 1.2 | 4.7 | 1.7 to 2.6 | 0.27 to 0.30 |
| the same | now | -0.7 | 0.2 to 0.3 | 0.3 to 0.5 | 0.00 |
| two with four kinds of parts | before | 1.2 | 4.8 | 7.3 | 0.69 |
| the same | now | -0.7 | 0.4 | 0.6 | 0.00 |

A depth bias of 20 mm gives the same numbers. With 2 mm of depth noise the size error is at most
1.1 mm and the wrong class 0.02 to 0.13. The limits of the read are 4.0 mm for the size and 0.12 for
the class.

A second drawing holds 216 parts of 17 kinds at any yaw, with the phone up to 5 cm off its place.
Before, 118 of them were missed or got a wrong class. Now it is 32: 27 slopes that read as bricks,
and five 1x1 bricks that cover too few depth cells. No brick reads as a slope.

The phone's depth may be softer than the drawn one. With each cell averaged over its 3x3 neighbors,
15 mm on the desk, the 2x4 bricks keep their class and a size error of 2.5 mm. Slopes and the tall
1x2x2 then read as plain bricks, and some of the small parts are missed. No rule can bring back what
such a depth does not show. If the real frames look like that, the class of those parts must come
from the wrist camera.

These points stay open for the real frames:

- The masks here are exact. The model can take two bricks that touch for one part, and then the
  heading and the size are wrong.
- The drawing has no studs and no bias that changes over the image. How soft the phone's depth is has
  not been measured.
- The footprint rule takes every part to stand on the tray floor. A part on top of another one loses
  up to 5 mm on its near side. The old rule added about as much.

## 9. What these results change elsewhere

This report changes no code. These points need a change in a later pull request:

- The simulator's desk height (section 2) and the wrist camera's mount (section 5.6). The wrist
  views of every trained policy came from the simulator's mount.
- The zeros. The profile of maker-arm-rs has an offset per joint, and all are 0.0. The proposed
  first step is to apply the zeros where the angles are read for perception, and to leave the
  control as it is. The owner did not decide this yet.
- The look height of the MS5 plan (section 6.1).
- The session tools, which are in no repository.

The wall also matters for the sorting scene. The desk boxes need 0.35 m of free space on each
side that holds boxes, and the wall at 0.24 m cuts one side. A move of the arm to the long side
of the shelf is under discussion. After such a move, the fixed set of section 3 runs again.

## 10. Open items

- The registered wrist look, straight down over the part, after the new supply. It also tests
  the threshold of section 5.7.
- The cause of the play in the base post, and a repair. Until then every look depends on the
  model of the play.
- The model's error at single poses (look 02, and the four looks of section 5.6).
- The cause of the camera's drops in powered motion.
- The cause of the supply drops: the adapter, the e-stop box or the wiring.
- The burst at 4.65 Hz in a hold, and a direct measure of the shelf's sway.
- The overhead camera: mount it, then measure section 8.
