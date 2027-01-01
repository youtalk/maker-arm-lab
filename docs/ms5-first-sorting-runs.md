# MS5: the first sorting runs of a learned policy on the real arm

Date: 2027-01-01.

From 2026-12-30 to 2027-01-01 a π0.5 policy drove the real Maker Arm through the heap loop of
`core/loop.py`. It picked LEGO 2x4 bricks from a shelf and put them into a desk box. This report
records the eleven runs, what stopped or spoiled each one, and the change that followed. The policy
saw no real picture in its training.

These are single runs with two or three bricks, started and judged by a person. They show causes. They
show no success rate. Every rate in this report comes from the simulator and says so.

Terms used below:

- A run is one start of `scripts/real_eval_heap.py` on the real arm.
- A descent is one way down of the hand to a brick (section 3 has the rule of the count).
- A turn is the tip going back 15 mm or more on its way and then forward again.
- The rig's error is the standing difference between the commanded and the measured tip of this arm,
  which `--arm_error 1` gives to the simulated arm.

## 1. Lessons

1. The policy needed no real demonstration for this task. The causes that we found for its failed
   grips lay outside its weights: the gripper map, the perception and the arm's standing error.
2. The simulator hid them. Its arm goes where its command is, its perceived state knows no arm in the
   picture and no shadow, and its clock waits for the policy. With a model of the arm's error, serving
   that reads 94 of 100 there fell to 7 of 20, and it failed in the way the real arm did.
3. A smooth hand needs four things at once: forwards that do not stop the arm, rows that reach the
   daemon before it reads past them, a chunk that continues the path of the one before, and a
   teacher that does not stop at every leg.
4. The age of the picture behind a row sets how far the hand can go back in a carry. Two thirds of
   that age are the delay that the policy's forward needs.
5. A rehearsal on the simulated arm must go to the true end of a run. The one stop of run 9
   came from the empty shelf, which no rehearsal had reached.

## 2. Set-up

| Part | What |
| --- | --- |
| Arm | the first Maker Arm, on the long edge of a shelf. The shelf top is 33.7 mm under the base by the arm's model |
| Control | the serve daemon of maker-arm-rs at 200 Hz, torque caps at half of the SDK's profile (62 % on J2), rows at 15 Hz and half pace (`--dilation 0.5`) |
| Overhead camera | the kit's USB camera on the kit's stand at the arm's right, 1920 x 1080 at 30 Hz. Lens 0.62 m over the shelf, 44 degrees off the vertical |
| Wrist camera | the same model in the kit's holder, 640 x 480 at 30 Hz |
| Computer | a Jetson Thor for the daemon, the loop, the perception worker (SAM 2.1) and the policy server |
| Parts | red, orange and blue 2x4 bricks on the bare shelf, x 125 to 265 mm and y within 90 mm |
| Boxes | four black desk boxes, two on each side. The 2x4 belongs in one of them |

The picture is warped to the overhead view that the policy learned. In the simulator the same policy
put 548 of 600 parts into the right box in this set-up, and 556 in its own view.

Safety: a person stood at the e-stop from torque on to torque off. A run starts under 45 C at the
hottest motor and holds the arm at 60 C. These limits protect the printed housing, which softens at
57 C. `keep_in` bounds the hand, because a wall and a display stand near the arm.

## 3. The runs

| Run | Start | Policy and loop | In the right box | Descents | Hottest motor, C | How it ended |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 12-30 22:33 | adapted π0.5, stops at each forward | 0 of 3 | 1 | 41 | gripped a brick and never lifted it. A person stopped it |
| 2 | 12-30 22:59 | the gripper map corrected | 0 of 3 | 1 | 43 | `watchdog_frame`: the wrist camera's USB link broke |
| 3 | 12-30 23:16 | the same | - | 0 | 47 | refused to start over 45 C |
| 4 | 12-31 06:44 | the same | 1 of 2 | 2 | 33 | first pick and place. Then the arm went to empty places again and again, and a person stopped it |
| 5 | 12-31 07:01 | pieces of the arm dropped from the detections | 0 of 2 | 6 | 38 | missed one brick again and again, and the shelf shook. A person stopped it |
| 6 | 12-31 16:53 | shadows out of the sizes, rows limited, stand corrected | 2 of 2 | 2 | 42 | by itself, after 40 s |
| 7 | 12-31 18:59 | moves through the forward | 2 of 2 | 8 | 33 | by itself, with the last of four tries |
| 8 | 12-31 20:42 | waits over the brick for the measured tip | 2 of 2 | 2 | 42 | by itself. The hand went forward and back in the carry |
| 9 | 01-01 07:20 | the clockwise policy, short forward, glide | 2 of 2 | 2 | 38 | `watchdog_tick`, 2 s after the last release (section 6) |
| 10 | 01-01 08:45 | delay of 6 rows, no JPEG on the overhead path, ends on the empty shelf | 2 of 2 | 2, and 2 more on a shadow | 39 | a person stopped it: it went for a brick that was not there (section 7) |
| 11 | 01-01 09:33 | only the brick sizes that the rig names, the client loads before the walk, smooth jaws | 2 of 2 | 2 | 41 | by itself, 1.4 s after the last release |

A descent counts when the measured tip goes under 28 mm over the shelf, and again only after it was over
45 mm. The boxes were read from the films, because no grader sees them. One more start before run 6
ended with no camera frame, and a new plug of the cable repaired it.

## 4. Causes and changes

**The gripper map (run 1).** It read the jaw gap 2.2 mm too wide under the closing torque. The policy
lifts only when the gap reads at least 0.8 mm under the part's width, because the simulator's pads
sink into a part. The map has two corrections now (`scripts/real_steps/gripper.json`).

**Pieces of the arm read as bricks (run 4).** The segmenter took the arm in the overhead picture for
parts. Detections on the arm's outline are dropped (`real/arm_shape.py`), and a part that the arm
hides counts as unknown, not as gone.

**A shadow read as part of a brick (run 5).** A 2x4 read 44 mm long, and the jaws aimed 6 mm beside its
middle. The worker splits the shadow off by its tint and snaps the sides to sizes of the catalog.

**The camera stand bends (run 5).** The view moved by 8 px while the arm worked, which is 5 to 12 mm on
the shelf. Each look now takes the camera's place from edges that stand still (`real/stand.py`).

**The rows (run 5).** After a missed grip the policy jumped from one plan to another, and the daemon
read its plan past the last row 15 times a second. Rows are limited to 5 rad/s² a joint and come
40 ms earlier.

**The arm stands off its command (run 7).** At five failed closes the command was on the brick to 0.0 mm
and the tip 5 to 9 mm beside it. A finger has 4 mm of room, so it came down on top of the brick. With
this error in the simulator the policy put 7 of 20 parts into the right box. The hand now waits 10 mm
over the brick, corrects by the measured tip and goes down with the jaws open (`core/trim.py`): 48 of
54.

**Stops at each forward (run 6).** A forward took 0.36 to 0.41 s, and the arm stood still for 6 of
33 s. The forward runs in the background now, and the new chunk is guided along the rows that are
under way.

**Forward and back in the carry (run 8).** A chunk came from a picture 12 rows old, and the guidance
ended where the played rows began. If the arm began to move in between, the next chunk sent it back,
by up to 67 mm. Two changes took most of it away. The guidance reaches the played rows (`--eager`),
and a forward of 0.21 s leaves 7 rows of delay, not 12 (`--vision_autocast --num_steps 5`).

**The wrist's side (run 8).** The policy turned the wrist counter-clockwise in most grips, because its
teacher took the branch furthest from the joint stops. The camera cable has no slack there. A new
teacher keeps the wrist under 45 degrees on that side and does not stop between legs
(`--flow --wrist_max_deg 45`). 100 heaps of ten parts adapted the policy to it.

## 5. Run 9 beside run 8

Two bricks each, first brick / second brick. Jerk and turns are of the commanded tip.

| | run 8 | run 9 |
| --- | --- | --- |
| descents | 1 / 1 | 1 / 1 |
| turns in the carry | 2 / 2 | 0 / 0 |
| turns in the approach | 0 / 0 | 0 / 2 |
| tip jerk, rms, m/s³ | 14.5 | 4.8 |
| tip jerk, largest, m/s³ | 253 | 55 |
| from the start, or the release before, to the release, s | 11.2 / 21.5 | 11.1 / 15.1 |
| wrist roll at the grip, degrees | +58 / -97 | +4 / -45 |
| lowest measured tip over the shelf, mm | 4.8 / 2.6 | 6.6 / 5.6 |
| hottest motor, C | 42 | 38 |

Run 6, the last one that stopped at each forward, had a jerk of 33.9 m/s³ (rms), and run 7 had 16.2.

The two turns in run 9 are 28 and 22 mm back, 115 mm over the shelf. The wrist went to -99 degrees
there and came back to -45, where it gripped. Neither a look nor a late chunk was the cause: the
served heading was right the whole time. It is a habit of the policy. In the simulator with the rig's
error it turns the wrist more than 20 degrees past its later grip in 21 % of 201 tries.

The look at a release never shows the next brick whole. In all four such looks of runs 6 to 9 the hand
over the box hid the brick or cut it, by up to half of its length. The loop then keeps the place that
the look before gave.

In run 9 a played row came from a picture 0.73 s old at the first row of a chunk and 1.13 s at the last
(95th percentile). A forward took 281 ms in the median and 313 ms at most.

## 6. The stop at the end of run 9

Two seconds after the last release the run held the arm with `watchdog_tick`: one step had taken
244 ms, over the cap of 100 ms. No motor had a fault, and both bricks lay in their box.

The run was waiting for the arm to leave the picture, to confirm that the shelf was empty. Such a
put-off look still read the picture and corrected the camera's place from it, which takes 160 ms on
this computer. A put-off look now decides by the arm's joints and the last known place of the camera,
before any picture is read. That takes 13 ms. The cap did not change.

On the simulated arm with the rig's computer and cameras, and with the shelf emptied as in run 9, six
looks were put off one after another. The slowest step without a call to the worker took 70 ms, and
the run ended by itself.

Such a run still waits over the box for 12 to 14 s, until the arm no longer hides the shelf. Two more
changes take most of that away. The loop keeps the places that an earlier look saw empty. And the gap
between the open jaws counts as the hand, because the segmenter cut the bare shelf there out as a brick
in three runs. In a replay of the recorded looks of runs 6, 8 and 9 the run then ends at the first look,
0.3 to 0.9 s after the last release. In the four replayed runs no look called the shelf empty while a
brick still lay there. On the real arm run 11 ended 1.4 s after its last release, with one look.

## 7. Runs 10 and 11

Run 10 put both bricks into the box in 23 s. Then the hand went on to a third one that was not there. The
first look had read a bright strip beside a box's shadow as a brick of 80 x 32 mm. In every later look the
hand or its shadow lay over that place, so the loop kept the strip as a part that the arm hides. The rig
file now names the sizes of the bricks that may lie on the shelf (`parts`), and the loop drops every other
size. In a replay of the recorded looks run 10 then ends right after its second release, and no real whole
brick of runs 6 to 10 is lost.

Two more starts were refused before run 11. The operator had typed three bricks with two in reach, and a
box stood 3 mm outside its band. The number is now an option, and a box may stand 10 mm outside.

| | run 9 | run 10 | run 11 |
| --- | --- | --- | --- |
| open jaws to the first command, s | 19.6 | 18.7 | 4.9 |
| first command to release 1, release 1 to release 2, s | 9.8, 15.1 | 8.7, 14.7 | 8.9, 16.4 |
| the arm stands after release 1, s | 2.3 | 2.2 | 1.7 |
| turns in the approach, in the carry | 2, 0 | 1, 0 | 1, 0 |
| jerk of the commanded tip, rms and 99th percentile, m/s³ | 5.1, 21 | 4.8, 19 | 3.7, 16 |
| picture age at the first and the last row of a chunk, p95, s | 0.73, 1.13 | 0.61, 0.94 | 0.60, 0.94 |
| longest forward, ms | 313 | 356 | 364 |

The times and the jerk count from the first command that went out to the arm, and in section 5 from the
end of the first look. Each column is one run with two bricks, so a second more or less in a part of it says little.

The jaws opened in five steps before run 11, and each step overshot by 4 to 6 mm of gap. They now open
along one smooth curve (maker-arm-rs #65), with no overshoot and 0.54 N m at most.

The wait before the first motion was the step `look` (10 s) and the start of the client (7.5 s). The client
now loads while the arm rests, opens its cameras during the walk, and judges the shelf itself. Of the 4.9 s
that are left, the perception worker's first answer takes 2.0 s and the first look 1.0 s.

## 8. Reads in the simulator with the rig's error

200 parts each, four draws of 50, graded by the simulator's truth.

| Policy and serving | right box | turns in the carry, per try | wrist over +45 degrees at the grip |
| --- | --- | --- | --- |
| run 8's policy, 12 rows of delay, with `--eager` and `--glide` | 187 | 0.07 | 43 % |
| clockwise policy, the same serving | 177 | 0.04 | 1 % |
| clockwise policy, short forward, 7 rows of delay (run 9) | 184 | 0.10 | 1 % |
| trained further with frozen first rows, 12 rows of delay | 187 | 0.05 | 0 % |
| the same, short forward, 5 rows of delay | 163 | 0.38 | 0 % |

All but the last right-box count are too close to tell apart. The training with frozen first rows
(`--policy.rtc_training_max_delay` of LeRobot 0.7.1) was to allow a shorter delay with no guidance in the
forward. At 5 rows it reads clearly worse, so the rig keeps the policy of run 9.

A later read shows that the training is not the cause. The clockwise policy itself, with the short
forward, at other delays:

| Rows of delay | right box | turns in the carry, per try | steps per part | tries that ended with a part in the jaws |
| --- | --- | --- | --- | --- |
| 7 | 184 | 0.10 | 232 | 1 |
| 6 | 182 | 0.05 | 235 | 1 |
| 5 | 160 | 0.18 | 355 | 14 |
| 4, and 7 rows played from each chunk | 181 | 0.14 | 244 | 0 |
| 4, and 6 rows played from each chunk | 181 | 0.15 | 271 | 3 |

Without a number of its own a chunk plays as many rows as the delay has. The last two lines play more at a
shorter delay and lose no parts, so the 160 comes from the 5 played rows and not from the delay. The
rig serves a delay of 6 since run 10: the longest forward there took 356 ms, and 6 rows are 400 ms at half
pace.

## 9. Open items

- The rows are still played from pictures 0.6 to 0.9 s old. The policy's forward is the largest part.
- The arm stands 3 to 4 mm off its command, and the loop corrects only the last way down. The correction
  belongs in the controller of maker-arm-rs.
- `--look_ahead` and `--carry_limit` have not run on the real arm. The arm still stands over the box for
  1.2 s and more at each release.
- All runs had 2x4 bricks that lay alone. Other parts, touching parts and a full heap are not tried.
