# MS5: the first sorting runs of a learned policy on the real arm

Date: 2027-01-01.

From 2026-12-30 to 2027-01-01 a π0.5 policy drove the real Maker Arm through the heap loop of
`core/loop.py`. It picked LEGO 2x4 bricks from a shelf, later from a tray, and put them into a desk box.
This report records the twenty-three runs, what stopped or spoiled each one, and the change that
followed. The policy saw no real picture in its training.

These are single runs with two to eleven bricks, started and judged by a person. They show causes. They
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
6. The arm gets warm while it waits with the torque on, not while it works. So everything that can
   fail is checked before the torque is on.
7. A policy can stand still with a good grip. The loop has to end that by itself, and it has to believe
   the wrist camera when that finds nothing.
8. A place counts as empty only when a look sees it empty with the arm out of the way. Run 18 ended with a
   brick in reach, because its last look was taken with the hand over the box.

## 2. Set-up

| Part | What |
| --- | --- |
| Arm | the first Maker Arm, on the long edge of a shelf. The shelf top is 33.7 mm under the base by the arm's model |
| Control | the serve daemon of maker-arm-rs at 200 Hz, torque caps at half of the SDK's profile (62 % on J2), rows at 15 Hz and half pace (`--dilation 0.5`) |
| Overhead camera | the kit's USB camera on the kit's stand at the arm's right, 1920 x 1080 at 30 Hz. Lens 0.62 m over the shelf, 44 degrees off the vertical |
| Wrist camera | the same model in the kit's holder, 640 x 480 at 30 Hz |
| Computer | a Jetson Thor for the daemon, the loop, the perception worker (SAM 2.1) and the policy server |
| Parts | 2x4 bricks on the bare shelf, in runs 17 and 18 in a dark grey tray, from run 19 in a flat white one, x 125 to 265 mm and y within 90 mm |
| Boxes | four black desk boxes, two on each side. The 2x4 belongs in one of them |

The picture is warped to the overhead view that the policy learned. In the simulator the same policy
put 548 of 600 parts into the right box in this set-up, and 556 in its own view.

Safety: a person stood at the e-stop from torque on to torque off. Runs 1 to 13 started under 45 C at the
hottest motor and would have held the arm at 60 C. The limits protect the printed housing, which softens
at 57 C. Section 9 has the ones from run 14 on. `keep_in` bounds the hand, because a wall and a display
stand near the arm.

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
| 12 | 01-01 09:41 | the same | 2 of 2 | 2 | 44 | by itself, 1.4 s after the last release |
| 13 | 01-01 10:38 | the shelf is read once before the first motion | 4 of 4 | 4 | 43 | by itself, 1.5 s after the last release, with the last of four tries |
| 14 | 01-01 11:31 | both cameras checked before the torque, torque off by itself, a faster worker, eight tries | 5 of 6 | 6, and 5 more at an empty place | 44 | by itself, with the last of eight tries (section 10) |
| 15 | 01-01 11:59 | the hand goes on while the look after a release is read | 3 of 6 | 12 closes, 3 of them held | 45 | by itself, with the last of eight tries (section 11) |
| 16 | 01-01 14:40 | the rules of sections 10 and 11, and two more for a grip that stalls (section 12) | 2 of 6 | 2 closes, both held | 32 | by itself: it read no other brick in reach |
| 17 | 01-01 15:05 | the same, in a tray | 6 of 11 | the first close held for each of the six, and about 4 more on a seventh | 40 | by itself, with the last of eight tries |
| 18 | 01-01 17:47 | bricks with the underside up are read, 21 tries | 5 of 10 | 5 closes, all held | 38 | by itself, with a brick still in reach (section 12) |
| 19 | 01-01 21:28 | a flat white tray, a pose to look from | 8 of 11 | 8 closes, all held | 40 | by itself (section 13) |
| 20 | 01-01 21:36 | the policy trained on new looks | 8 of 10 | 8 closes, all held | 44 | by itself |
| 21 | 01-01 21:54 | as run 19, started from buttons in a viewer | 1 of 2 | 1 close, held | 44 | by itself |
| 22 | 01-01 22:11 | the same | 5 of 9 | 5 closes, all held | 44 | by itself |
| 23 | 01-01 22:34 | the same | 2 of 4 | 2 of 3 closes held | 43 | by itself |

A descent counts when the measured tip goes under 28 mm over the shelf, and again only after it was over
45 mm. The boxes were read from the films, because no grader sees them. One more start before run 6
ended with no camera frame, and a new plug of the cable repaired it. One before run 13 did too (section 9).
One before run 14 was refused: a box stood 7 mm outside its limit.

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

## 8. Runs 12 and 13

Both runs put every brick into the box at the first descent. Run 13 had four: pink, white, purple and
orange. It took one grip each and 53 s in all. The jaws let go at x 194 to 199 mm and y -180 to
-182 mm, so the four releases lie within 5 mm.

| | run 11 | run 12 | run 13 |
| --- | --- | --- | --- |
| bricks | 2 | 2 | 4 |
| open jaws to the first command, s | 4.9 | 4.8 | 3.0 |
| first command to release 1, then from release to release, s | 8.9, 16.4 | 11.1, 16.1 | 11.3, 15.5, 16.3, 14.4 |
| the arm stands after a release, s | 1.7 | 2.2 | 2.0, 2.2, 2.2 |
| tries with a turn in the approach, in the carry | 1, 0 | 1, 0 | 3, 0 |
| jerk of the commanded tip, rms, m/s³ | 3.7 | 4.8 | 3.8 |
| longest forward, ms | 364 | - | 315 |

The turns of run 13 are 48 and 24 mm back at the second brick, 17 mm at the third and 86 mm at the fourth.
They are the habit of the policy from section 5.

Run 13 used all of its four tries, because `arm.sh` gave `--heap_k 3`. With one missed grip a brick would
have stayed on the shelf. The steps give `--heap_k 6` now, which is eight tries.

## 9. Heat, and a camera that hung

A start at 10:16 did not begin. The overhead camera opened and gave no picture. The client found out with
the torque on, and motor 3 went from 36 to 47 C. A new plug of the whole USB adapter did not help. A new
plug of the camera alone did.

The daemon's telemetry of fifteen starts shows where the heat comes from:

| The arm | Motor 2, C a minute | Motor 3, C a minute |
| --- | --- | --- |
| lies at its rest, torque on | -1.5 | +4.8 |
| holds the start pose | +6 | +1.3 |

- In an episode of 27 to 43 s motor 3 warmed by 1 to 2 C.
- From `serve` to the peak the hottest motor warmed by 5 to 7 C in runs 11 to 13 (84 to 112 s with
  the torque on).
- With the torque off motor 3 falls to 33 C with a time constant of 18 minutes (16 readings, 1.4 C rms).

So the order of the steps changed. `serve` has the client load and wait for a picture of each camera, and
asks for the torque only then. After the way home the torque goes off by itself. The arm may now start up
to 45 C and not 38 C, and an episode ends at 55 C and not at 60 C. At 55 C the arm folds itself. Run 14
was the first with these steps and limits. It went from 37 to 44 C in 3 min 34 s with the torque on, and
the torque went off by itself.

## 10. Run 14: a brick that was gripped and not lifted

Six bricks lay on the shelf, and five of them came into the box. The first four went in one grip each.

| | run 13 | run 14, the first four |
| --- | --- | --- |
| first command to release 1, then from release to release, s | 11.3, 15.5, 16.3, 14.4 | 9.8, 15.7, 14.8, 16.3 |
| the arm stands after a release, s | 2.0 to 2.2 | 1.7 to 1.9 |
| jerk of the commanded tip, rms, m/s³ | 3.8 | 4.5 |
| turns in the carry | 0 | 0 |
| longest forward, ms | 315 | 366 |

The fifth was a white brick that lay upside down. The jaws closed 1 mm off its middle and held it. Then the
policy asked for no rise in 665 steps, which is 45 s. The hand crept by 13 mm and pushed the brick out of
the area that the loop picks from. The try ended on its budget of 800 steps.

Two later tries went to the brick's old place, which the loop kept from memory because the arm hid it in
the overhead picture. The wrist camera found nothing there six times, and no rule read that. In between, the
sixth brick went into the box.

The simulator has the same stall. In 1,052 tries of this policy a part was held for 45 steps with no rise
in 30, and each time the jaws had the right part. 16 of these tries stowed nothing. A normal rise begins
after 17 steps in the median and after 22 in the 90th percentile.

The look of this brick is the cause. The recorded inputs of the whole try went to the same policy server
again, row by row. Rows with no rise count from the close:

| The brick in the wrist camera's picture | the white brick of try 5 | two bricks that were lifted |
| --- | --- | --- |
| as it was | no rise in 195 rows | rise after 25 rows, 25 rows |
| tinted red | after 24 | 25, 25 |
| tinted to the shelf's colour | after 34 | 25, 26 |
| as it was, 8 draws of noise | after 27 to 107 | 22 to 30 |

So the policy does not know this brick, a white one with its hollow underside up. Its demonstrations had red,
blue, yellow and green parts. That the brick has nearly the colour of the shelf is not the reason: in the
shelf's colour it rises. The next adaptation needs white and clear bricks, and bricks that lie upside down.

Two rules follow:

- `--lift_limit 45`: a part that closed jaws hold for 3 s with no rise begun goes to the rig's own
  carry. Over the 15 tries of runs 10, 11, 13 and 14 the count came to 657 for this brick and to 22 at
  most for every other try.
- `RealPerceiver.forget`: when the wrist camera finds nothing at a place from memory, or where the jaws
  closed before, the try ends and the next look reads the whole shelf.

In the simulator the first one took over ten tries of 210, and all ten
ended in the right box (section 14). On the real arm they are on since run 16.

A rehearsal of both on the Jetson Thor, with the simulated arm, stopped on something older. The plan of a
hand-off took 704 ms, and the watchdog's 100 ms ended the run. The rig planned its carry from a hand that
leans straight ahead, while the policy carries with the tool toward the box. So the first point of the
path asked for another wrist than the arm had, and all 33 headings were refused before the fallback
answered. At 49 of 109 carry poses of the real runs it was so. The carry now starts at the lean that the
hand has, and no plan to the real box takes over 7 ms on the desktop. A tick that plans also has a look's
2 s now, because the arm stands on its last row there. No real run ended this way, but a hand that stopped
over its box in runs 11 to 15 would have.

## 11. Run 15: bricks on their long side

Three of the six bricks stood on their long side, with the studs to the side. Three came into the box.

| Brick | How it lay | The jaws at the first close |
| --- | --- | --- |
| blue | on its side | stopped at 10.2 mm, slid off at the rise, the brick tipped over. Held once it lay flat |
| pink | on its side | the same, and held once it lay flat |
| red | on its side | the same, and it stayed on the shelf |
| orange | flat | held |
| purple, white | at the far edge | never tried |

The close command for a 2x4 is 9.8 mm, which is 6 mm under its width. A flat brick stops the jaws at 12.1 mm,
and one on its side at 10.2 mm. The motor's torque is 0.19 N m for each mm between the two, so the good
grips had 0.5 to 1.0 N m and the three others 0.1 to 0.3. Two more tries went to places that the blue brick
had left.

The two bricks at the far edge were not seen as bricks of the rig. The middle of one lay outside the picking
area. The area's edge cut the other, so it read as another size. The look before the run named the other
four and did not say that two were left.

None of the version's own changes was the cause. The first try missed before any of them acted, and the
wrist looks at bricks that nobody had touched agree with the overhead camera to 1 or 2 mm. With
`--late_look` the arm stood 1.2 to 1.3 s over the box after a release, and 1.7 to 1.9 s without it in
run 14.

Two changes follow, on since run 16:

- `--close_on`: jaws that come to rest at their close command with nothing between them close on, 1 mm a
  step, until a part holds them 3.5 mm over the command.
- The look names the bricks at the far edge and says how far to pull them.

## 12. Runs 16 to 18: into a tray

The version of run 16 has the four rules of sections 10 and 11 and two more, both for a grip that the
policy does not finish. Each hands the part to the rig's own carry:

- `--grip_guard`: the policy opens the jaws on a held part before it is 50 mm up.
- `--up_limit 120`: a part is held low for 8 s and does not come up.

| | run 16 | run 17 | run 18 |
| --- | --- | --- | --- |
| where the bricks lay | shelf | tray | tray |
| bricks, taken as in reach by the first look | 6, 3 | 11, 6 | 10, 4 |
| right box, tries | 2, 2 | 6, 8 | 5, 5 |
| first command to release 1, then from release to release, s | 10.5, 13.8 | 10.0, 12.8, 13.4, 15.8, 14.3, 49.8 | 13.5, 15.2, 12.4, 15.3, 13.8 |
| the arm stands after a release, s | 1.2 | 1.1 to 1.3 | 1.1 to 1.5 |
| turns in the approach, bricks that came into the box | 1 | 4 | 4 |
| turns in the carry | 0 | 0 | 0 |
| jerk of the commanded tip, rms, m/s³ | 4.7 | 4.8 | 6.7 |
| longest forward, ms | 297 | 360 | 358 |
| daemon periods over 5.5 ms, the longest, ms | 0, 5.02 | 0, 5.19 | 0, 5.44 |
| hottest motor at the start, at most, C | 26, 32 | 32, 40 | 34, 38 |

All thirteen bricks that came into the box did so in their first try. The two tries that failed went to one
red brick of run 17, which lay with its underside up. Once the jaws held it for 2.9 s and lost it 47 mm
up. The 49.8 s of run 17 hold both of these tries.

**Run 16** left four bricks. Two lay at the far edge, outside the area. A purple one lay with its underside
up and read 27 x 11 mm, so the loop dropped it as no part of the rig. The worker splits a shadow off by
the part's tint, and in such a brick the dark hollow has the most tint. It took the pale rim off as
a shadow. Where the rig names its parts, the worker now tries weaker cuts until one leaves such a part.

**Run 17** was the first in a tray: dark grey, 200 x 150 mm inside, with a rim 58 mm high and two ribs on its
floor. One start before it was refused, because the tray's rim hid the foot of a box in the overhead
picture. The box went 25 mm outward. `--grip_guard` took over one brick that lay on its side, and it came
into the box. Five bricks stayed: the red one, two that were not read, one behind the tray's near wall and
one 4 mm outside the area.

**Run 18** put five of ten into the box. In its first try the hand stood for 3.5 s with the brick,
and `--lift_limit` took it over. In the third a brick on its side went to the rig 50 mm up. Then the run ended by
itself, and a blue brick still lay in reach. The last look was taken with the hand over the box, where
the arm hides 40 of the area's 49 points from the overhead camera. The loop counted them as
empty, because an earlier look had seen these places and had read no brick there.

With `--look_pose` the arm now has one pose to look from. There it hides nothing of the area from the overhead
camera, and the wrist camera has the whole tray in its picture. The first look is from there, and a run
ends only after a look from there. It has not run on the real arm yet.

The client does not record which rule took a part over. That of each try above is read from the height of the
hand and the command of the jaws.

## 13. Runs 19 to 23: a flat white tray

The tray of runs 17 and 18 has ribs on its floor and a rim that hides the bricks beside it. So a flat one was
printed: white PLA, a floor of 130 x 160 mm, walls of 12 mm that lean out by 45 degrees. The rig got
the look pose of section 12, and it hands over a part that is never released (`--carry_limit 450`).

| | run 19 | run 20 | run 21 | run 22 | run 23 |
| --- | --- | --- | --- | --- | --- |
| policy | run 9's | new looks (section 14) | run 9's | run 9's | run 9's |
| bricks laid | 11 | 10 | 2 | 9 | 4 |
| right box, tries | 8, 9 | 8, 8 | 1, 1 | 5, 5 | 2, 4 |
| closes that held | 8 of 8 | 8 of 8 | 1 of 1 | 5 of 5 | 2 of 3 |
| parts that the rig's own carry finished | 1 | 4 | 0 | 0 | 0 |
| time per brick put away, s | 14.0 | 14.3 | 9.7 | 12.0 | 12.1 |
| hottest motor, from and to, C | 33, 40 | 37, 44 | 39, 44 | 38, 44 | 38, 43 |
| daemon periods over 5.5 ms, the longest, ms | 2, 6.06 | 0, 5.39 | 3, 5.69 | 0, 5.06 | 0, 5.22 |

The time of runs 19 and 20 is the whole run divided by its bricks. That of the other three is the mean of
the tries that put a brick away. Two bricks that stayed in run 22 were laid again in run 23.

24 of 25 closes held, and each of these bricks came into the box. So the grip is not what leaves bricks in
the tray. Twelve stayed, ten of them because of the look from above:

- **White on white**, five, one in each run. The brick has no edge against the floor, and the mask takes its
  shadow along, so the size fits no part.
- **Bricks that touch**, two pairs, in runs 19 and 22. The segmenter reads them as one part of a size that the
  rig does not know.
- **A brick on its side read as upright**, in run 23. The jaws closed beside it for 20 s.
- **Out of the area**, two: one by 1 mm in run 20, because the tray had moved and its place was not read
  again, and one at the near edge in run 22. Its place is now read from a picture before each start.

Rules for each of these cases would still leave the other part kinds and the heap. So the next step is a
network that reads place, size, height, kind and state of every part from the picture
(`perception_stack/reader.py`).

## 14. Reads in the simulator with the rig's error

200 parts each, four draws of 50, graded by the simulator's truth.

| Policy and serving | right box | turns in the carry, per try | wrist over +45 degrees at the grip |
| --- | --- | --- | --- |
| run 8's policy, 12 rows of delay, with `--eager` and `--glide` | 187 | 0.06 | 43 % |
| clockwise policy, the same serving | 177 | 0.02 | 1 % |
| clockwise policy, short forward, 7 rows of delay (run 9) | 184 | 0.06 | 1 % |
| trained further with frozen first rows, 12 rows of delay | 187 | 0.01 | 0 % |
| the same, short forward, 5 rows of delay | 163 | 0.34 | 0 % |

All but the last right-box count are too close to tell apart. The training with frozen first rows
(`--policy.rtc_training_max_delay` of LeRobot 0.7.1) was to allow a shorter delay with no guidance in the
forward. At 5 rows it reads clearly worse, so the rig keeps the policy of run 9.

A later read shows that the training is not the cause. The clockwise policy itself, with the short
forward, at other delays:

| Rows of delay | right box | turns in the carry, per try | steps per part | tries that ended with a part in the jaws |
| --- | --- | --- | --- | --- |
| 7 | 184 | 0.06 | 232 | 1 |
| 6 | 182 | 0.04 | 235 | 1 |
| 5 | 160 | 0.16 | 355 | 14 |
| 4, and 7 rows played from each chunk | 181 | 0.11 | 244 | 0 |
| 4, and 6 rows played from each chunk | 181 | 0.08 | 271 | 3 |

Without a number of its own a chunk plays as many rows as the delay has. The last two lines play more at a
shorter delay and lose no parts, so the 160 comes from the 5 played rows and not from the delay. The
rig serves a delay of 6 since run 10: the longest forward there took 356 ms, and 6 rows are 400 ms at half
pace.

The turns in both tables were counted again on 2027-01-01. The first count took two tries for one now and
then, and the way back from the box for a turn. Every number fell, by 0.01 to 0.07.

With `--late_look` the policy plays on after a release while the worker reads the shelf. At a delay of 6
rows, with a wait of 18 steps:

| | right box | turns in the carry, per try | turns in the approach, per try |
| --- | --- | --- | --- |
| without | 182 | 0.04 | 0.67 |
| with | 189 | 0.04 | 0.36 |
| with, but not after a release that the rig made | 187 | 0.08 | 0.34 |

The hand is then on its way to the next brick when the new target comes, and it turns back half as often.

The two changes after runs 14 and 15, on the same parts and seeds as a read without them:

| | right box | tries | steps per part | how often it acted |
| --- | --- | --- | --- | --- |
| without | 187 | 205 | 250 | |
| `--lift_limit 45` | 189 | 210 | 255 | 10 tries, all in the right box |
| `--close_on` | 187 | 212 | 263 | 1 try |
| both, and the carry that starts at the hand's lean | 187 | 213 | 251 | 10 tries, 9 in the right box, 1 dropped |

The four counts are too close to tell apart. The simulator does not have the close that `--close_on` is for,
because its rows match its parts, and it has few bricks that the policy does not know. So the reads say
that the changes do no harm, and only the real arm can show their use.

White, clear and turned bricks have a read of their own. Its parts have the same seeds, with
`--part_looks` (white to grey, clear, any colour) and 40 % of them turned (`--sparse_turned 0.4`):

| | right box | tries | steps per part |
| --- | --- | --- | --- |
| old colours, turned | 193 | 208 | 251 |
| new looks, turned | 184 | 222 | 313 |
| the same, `--grip_guard` | 189 | 200 | 256 |
| the same, `--grip_guard --up_limit 120 --carry_limit 450` | 191 | 207 | - |

So the look of a brick costs this policy its time, and not the way the brick lies. All four have
`--lift_limit 45` and `--close_on`. In the last one the rules handed 58 parts to the rig, and 56 of them
ended in the right box.

In a flat tray of 200 x 216 mm with walls of 12 mm (`--flat_tray`), which this policy never learned, it put
38 of 40 parts into the right box from a tray near black and 40 of 40 from a white one.

The policy was then trained for 5,000 more steps on 1,992 cycles, half of them with the new looks. Both
policies read with the same rules and seeds:

| Right box | 200 parts, new looks | 200 parts, old colours | 40 in a white flat tray | 40 in one near black |
| --- | --- | --- | --- | --- |
| before | 191 | 189 | 40 | 38 |
| trained on the new looks | 187 | 191 | 40 | 40 |

The counts are too close to tell apart. On the new looks the rules handed over 13 parts at the grip in
place of 63, and that is what the training was for.

In each demonstration the teacher stands still over the box until the jaws are open, and the policy
learned that pause. With `--release_share` the jaws begin to open while the hand still walks. The
teacher on poured heaps of 20 parts, 14 heaps with the same seeds:

| | put away | steps per part |
| --- | --- | --- |
| `--release_steps 10` | 277 of 280 | 208 |
| `--release_steps 3 --release_share 0.2` | 280 of 280 | 189 |
| `--release_steps 4 --release_share 0.3` | 280 of 280 | 187 |

No policy has learned from it yet.

## 15. Open items

- The rows are still played from pictures 0.6 to 0.9 s old. The policy's forward is the largest part.
- The arm stands 3 to 4 mm off its command, and the loop corrects only the last way down. The correction
  belongs in the controller of maker-arm-rs.
- `--look_ahead` has not run on the real arm. The arm still stands over the box for more than a second at
  each release.
- A white brick in the white tray, touching bricks and a brick on its side are not read well enough.
- The daemon's periods came late 19 times in run 15, by 2.6 ms at most, and 3 times in run 14. Of the 19,
  17 came from a motor's reply that reached the loop up to 3.5 ms late. Since run 16 the rig's programs and
  the camera viewer keep off core 0, which has the USB interrupts of the cameras and of the CAN adapter. No
  period of runs 16 to 18 was over 5.5 ms, and five of runs 19 to 23 were, the longest
  6.06 ms. Late replies became fewer and did not go away.
- A start of 63 s with zero gains recorded three times for each reply (`serve --stamps`). Its two slow
  replies came from the motor on time and then waited 1.4 and 1.6 ms between the adapter and the kernel.
- The jerk of run 18 is higher than that of the two runs before. The cause is not known.
- All runs had 2x4 bricks only. Other parts and a full heap are not tried.
