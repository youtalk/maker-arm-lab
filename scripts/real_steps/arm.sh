#!/usr/bin/env bash
# The powered motion of a run, ONE step per call:  arm.sh STEP
#   check    the daemon's start-up test, no torque
#   serve    the client loads and looks through both cameras, then TORQUE ON: the arm holds its rest
#   walk     rest -> start pose, jaws shut         jaws   opens the jaws at the start pose
#   client   one episode, after a look at the boxes and the bricks
#   up       any pose -> start pose                back   start pose -> rest, jaws shut
#   release  torque off over 2 s, at the rest      stop   ends the released daemon
#   go [N]   walk, jaws, client, and home after a normal end, a refusal or a hot motor.
#            After Ctrl-C, halt or a watchdog the arm HOLDS
#   home     any pose -> start pose -> rest, also with warm motors (up to 58 C), then release, stop
#   look [N] the boxes and N bricks (no N: one or more) in one picture, moves nothing
#   status   the state, no command                 halt   ends the moving step, the arm HOLDS
# Ctrl-C does the same as halt. The e-stop cuts the power: the arm FALLS. A person is at the e-stop
# from serve to release. ARM_IF=sim rehearses every step on the simulated arm.
set -u
# When the person gave this command, in s, also for the steps that it starts
[ -n "${CHAIN:-}" ] || BEGAN=${EPOCHREALTIME/,/.}
export BEGAN
STEP=${1:-}
BRICKS=${2:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
LAB=$(cd "$HERE/../.." && pwd)

# ---- The arm's own files and settings. $ARM_DATA/arm.env overrides everything down to the line.
ARM_DATA=${ARM_DATA:-$HOME/data/maker-arm}
ARM_IF=${ARM_IF:-can0}
CLI=$HOME/opt/maker-arm-cli-pin/bin/maker-arm-cli
PYTHON=$LAB/.venv/bin/python
PROFILE=$ARM_DATA/profile.json  # of `maker-arm-cli export`, with J4's lower limit at -1.6 rad
DYNAMICS=$ARM_DATA/dynamics.json
RIG=$ARM_DATA/rig.json
SHEET=$ARM_DATA/sheet.json
GRIPPER=$HERE/gripper.json
SERVE_FLAGS=(--rt)
REST=0,-0.156,0.149,0,0,0
START=-0.22,-1.54,2.03,-1.385,-0.03,0.05  # robots.frames.LOOK_JOINT_POS less the first arm's joint_zeros
WORKER_PORT=${WORKER_PORT:-5611}
POLICY_PORT=${POLICY_PORT:-5555}
POLICY=${POLICY:-pi05_right}
CLIENT_FLAGS=(--heap_k 6 --dilation 0.5 --run_seed 20265100 --without lift,marker)
WRAP=("$HERE/film.py")  # programs that run the client and add to it
CORES=  # the client's, as taskset takes them, empty for all. `serve --rt` runs its loop on core 5
# shellcheck source=/dev/null
[ -f "$ARM_DATA/arm.env" ] && . "$ARM_DATA/arm.env"
# ----

# C at the hottest winding. The client ends an episode at 55 C, 2 C before the printed housing softens
SERVE_MAX_C=45
START_MAX_C=50  # for the walk and the jaws, as real.arm.START_TEMP_C for the client
HOME_MAX_C=58   # the way home is less load than holding: the limits above must not lock it
LOG=$ARM_DATA/runs
SOCKET=$LOG/$ARM_IF.sock
HALT=$LOG/$ARM_IF.halt
CALL=$LOG/$ARM_IF.call    # `go` calls the waiting client with it, and $CALL.arm starts the episode
WAITS=$LOG/$ARM_IF.waits  # that client's PID and the stem of its files
RIG_RUN=$LOG/rig.$ARM_IF.json  # the rig file with the jaw_open of the gripper map
AT_DAEMON=(--interface "$ARM_IF" --socket "$SOCKET")
mkdir -p "$LOG"

no() {
  echo "NO: $*"
  exit 1
}

# One line for people after the "|", before it the words that the steps ask for: where the arm is
# (none, rest, start, between, other) and the daemon's mode.
where() { "$CLI" status "${AT_DAEMON[@]}" 2> /dev/null | python3 "$HERE/where.py" "$REST" "$START"; }
told() { where | cut -d'|' -f2-; }
now() { read -r AT MODE _ <<< "$(where)"; }
holds() {
  now
  [ "$AT" != none ] || no "no daemon runs, serve comes first"
  [ "$MODE" = holding ] || no "the arm is $MODE, not holding"
}
stamp() { date +%H%M%S.%N; }

# run_plan NAME FLAGS...: the plan only holds, the motion is in the flags (--home, --park, --jaw)
run_plan() {
  local plan=$LOG/hold.json
  [ -f "$plan" ] || echo '[{"hold": 1.0}]' > "$plan"
  "$CLI" run "${AT_DAEMON[@]}" --plan "$plan" --profile "$PROFILE" \
    --marks "$LOG/$ARM_IF.$(stamp).$1.marks.json" --yes "${@:2}"
}
# move NAME PLACE FLAGS...: a motion that must end at PLACE
move() {
  ! halted || { # the last word before the arm moves
    echo "NOT STARTED $1: a halt came first"
    exit 1
  }
  run_plan "$1" "${@:3}" 2>&1 | grep -i "error\|warn"
  now
  if [ "$AT" = "$2" ] && [ "$MODE" = holding ]; then
    echo "GOOD $1: $(told)"
  else
    echo "STOPPED $1, the arm holds if its mode says so: $(told)"
    exit 1
  fi
}

# A chain of steps, each in a shell of its own, so that Ctrl-C ends the step and is seen here too.
step() { bash "$HERE/arm.sh" "$@"; }
chain() {
  export CHAIN=1
  CUT=
  trap 'CUT=1' INT
}
# A halt counts if its file is newer than the command that asks. No step deletes the file: that lost
# a halt between the start of `go` and its first line. 20 ms of grace, for the file's time comes from
# the kernel's ticks.
halted() {
  local at
  [ -z "${CUT:-}" ] || return 0
  at=$(stat -c %.6Y "$HALT" 2> /dev/null) || return 1
  awk "BEGIN {exit !($at > $BEGAN - 0.02)}"
}
stay() {
  echo ">>> THE ARM HOLDS, and its motors get warm: $(told)"
  echo ">>> Look at the arm, then type the step:  home"
  exit 3
}

# The hottest motor while no daemon runs, in C. 0: no motor answers.
hottest() {
  if [ "$ARM_IF" = sim ]; then
    echo "${SIM_TEMP_C:-35}"
  else
    timeout 20 "$CLI" scan --can "$ARM_IF" 2> /dev/null |
      awk '$3 ~ /^RS0/ && $7 + 0 > m {m = $7 + 0} END {print m + 0}'
  fi
}
# The cooling of the first arm's motor 3 with power and no torque, 16 readings of 2027-01-01: to 33 C
# with a time constant of 18 minutes, good to 1.4 C.
minutes_to_cool() { awk "BEGIN {printf \"%d\", 1 + 18 * log(($1 - 33) / ($SERVE_MAX_C - 33))}"; }

lab_python() {
  env -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="$LAB/source:$LAB/lerobot_stack" "$PYTHON" "$@"
}

# The client loads and opens its cameras before the torque is on: what it refuses costs the motors
# no heat, and the arm does not hold its start pose while it loads.
stand_by() {
  drop_client
  rm -f "${CALL:?}" "$CALL.arm"
  L=$LOG/$ARM_IF.$(stamp)
  # setsid: a Ctrl-C reaches the client through this script alone, and so does a lost ssh session
  FILM=$L.film setsid ${CORES:+taskset -c "$CORES"} env -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="$LAB/source:$LAB/lerobot_stack" "$PYTHON" \
    "${WRAP[@]}" "$LAB/scripts/real_eval_heap.py" --policy "$POLICY" --rig "$RIG_RUN" \
    --socket "$SOCKET" --model "$DYNAMICS" --sheet "$SHEET" \
    --server "tcp://127.0.0.1:$POLICY_PORT" --worker "tcp://127.0.0.1:$WORKER_PORT" \
    --out "$L.client.json" "${CLIENT_FLAGS[@]}" --wait_for "$CALL" \
    > "$L.client.log" 2>&1 < /dev/null &
  echo "$! $L" > "$WAITS"
}
waiting() {
  [ -f "$WAITS" ] && read -r PID L < "$WAITS" &&
    grep -qa -- --wait_for "/proc/$PID/cmdline" 2> /dev/null
}
# hears WORD: wait until the client says WORD. 1 if it gave up, with what it said.
hears() {
  read -r PID L < "$WAITS"
  until grep -qa "^$1" "$L.client.log"; do
    kill -0 "$PID" 2> /dev/null || {
      { grep -a "^EVAL_" "$L.client.log" || tail -3 "$L.client.log"; } | cut -c1-300
      rm -f "${WAITS:?}"
      return 1
    }
    sleep .05
  done
}
# The client ends its episode when the process of this PID is gone.
call() {
  waiting && [ ! -e "$CALL" ] || stand_by
  echo "$$ $BRICKS" > "$CALL.new"
  mv "$CALL.new" "$CALL"
}
drop_client() {
  waiting && kill "$PID"
  rm -f "${WAITS:?}"
}

case $STEP in
  serve | check | walk | jaws | back | client | go | home)
    # GMAP, OPEN and SHUT
    map=$(python3 "$HERE/gripper_map.py" "$GRIPPER" "$RIG" "$RIG_RUN") || no "no gripper map"
    eval "$map"
    DAEMON=(--profile "$PROFILE" --dynamics "$DYNAMICS" --gripper_map="$GMAP" "${SERVE_FLAGS[@]}")
    ;;
esac

case $STEP in
  check) "$CLI" serve --check --interface "$ARM_IF" "${DAEMON[@]}" ;;

  serve)
    now
    [ "$AT" = none ] || no "a daemon runs already"
    T=$(hottest)
    awk "BEGIN {exit !($T > 0)}" || no "no motor answers: is the e-stop released?"
    awk "BEGIN {exit !($T <= $SERVE_MAX_C)}" ||
      no "the hottest motor is at $T C, and $SERVE_MAX_C C is the limit: wait about $(minutes_to_cool "$T") minutes"
    trap 'drop_client; exit 130' INT
    echo "The client loads and looks through both cameras, no torque yet"
    stand_by
    hears CLIENT_WAITS || no "nothing started, the torque is off"
    read -r -p "Both cameras give pictures. Torque goes ON. Is a person at the e-stop, and is the shelf clear? Type yes: " ANSWER
    [ "$ANSWER" = yes ] || {
      drop_client
      no "nothing started"
    }
    trap - INT
    L=$LOG/$ARM_IF.$(stamp)
    [ "$ARM_IF" = sim ] && DAEMON+=(--persist)
    rm -f "${SOCKET:?}"
    # setsid and nohup: a lost ssh session sends SIGHUP, which ends the daemon, and then the arm falls
    setsid nohup "$CLI" serve "${AT_DAEMON[@]}" "${DAEMON[@]}" --telemetry "$L.jsonl" \
      > "$L.serve.log" 2>&1 < /dev/null &
    for _ in {1..100}; do
      grep -q "SERVE_READY\|SERVE_EXIT\|rror" "$L.serve.log" && break
      sleep .1
    done
    grep -q SERVE_READY "$L.serve.log" || {
      cat "$L.serve.log"
      drop_client
      no "the daemon did not start"
    }
    sleep 1
    setsid nohup python3 "$HERE/heat.py" "$CLI" "$ARM_IF" "$SOCKET" "$(tty)" \
      > "$L.heat.log" 2>&1 < /dev/null &
    echo "GOOD serve: $(told)"
    ;;

  walk)
    holds
    [ "$AT" = rest ] || no "the arm is not at its rest (it is: $AT)"
    move walk start --home "$REST" --park "$START" --jaw="$SHUT" --start-temp "$START_MAX_C"
    ;;

  jaws)
    holds
    [ "$AT" = start ] || no "the arm is not at the start pose (it is: $AT)"
    # a cli before maker-arm-rs #65 opens them in one jump, which drove them into their stop with 7.5 N m
    "$CLI" run --help | grep -q -- "--jaw.*smoothly" || no "$CLI is older than the lab's pin"
    move jaws start --jaw="$OPEN" --start-temp "$START_MAX_C"
    ;;

  up)
    holds
    [ "$AT" != rest ] || no "the arm is at its rest: walk"
    move up start --park "$START" --start-temp "$HOME_MAX_C"
    ;;

  back)
    holds
    [ "$AT" = start ] || [ "$AT" = between ] ||
      no "the arm is not on the way between rest and start pose (it is: $AT): up comes first"
    move back rest --park "$REST" --jaw="$SHUT" --start-temp "$HOME_MAX_C"
    ;;

  home)
    chain
    holds
    # A terminal that closes now must not leave the arm at its rest with the torque on. An echo to a
    # closed terminal fails and would end the step, so the words go through a tee that stays.
    trap '' HUP
    exec > >(tee -ai "$LOG/$ARM_IF.home.log") 2>&1
    TEE=$!
    trap 'exec >&- 2>&-; wait "$TEE"' EXIT
    halted && stay
    [ "$AT" = rest ] || {
      [ "$AT" = start ] || [ "$AT" = between ] || step up || stay
      halted && stay
      step back || stay
      halted && stay
    }
    echo "GOOD home: the arm is at its rest"
    # with torque on, motor 3 warms by 5 C a minute here
    step release || exit 1
    now
    [ "$AT" = none ] || step stop  # the simulated arm's daemon ends with its torque
    ;;

  look)
    lab_python "$HERE/look.py" --rig "$RIG" --out "$LOG/$ARM_IF.$(stamp).look.jpg" \
      --bricks "$BRICKS" --worker "tcp://127.0.0.1:$WORKER_PORT" ${LOOK_IMAGE:+--image "$LOOK_IMAGE"} 2>&1 | grep -v -i "warn\|numpy"
    exit "${PIPESTATUS[0]}"
    ;;

  client)
    chain
    holds
    [ "$AT" = start ] || no "the arm is not at the start pose (it is: $AT)"
    [ -n "${CALLED:-}" ] || call  # by `go`, before the walk
    read -r PID L < "$WAITS"
    halted && stay
    trap 'CUT=1; kill -INT "$PID" 2> /dev/null' INT HUP TERM
    touch "$CALL.arm"
    ! halted || kill -INT "$PID" 2> /dev/null
    # the client's own advice after its token is to release the arm: here that would drop it
    (
      trap '' INT
      tail --pid="$PID" -n +1 -f "$L.client.log" |
        grep --line-buffered -v "maker-arm-cli release\|Support the arm" | cut -c1-300
    ) &
    SHOWS=$!
    while kill -0 "$PID" 2> /dev/null; do
      wait "$SHOWS"  # a signal ends the wait, not the client
      sleep .05
    done
    wait "$SHOWS"
    trap 'CUT=1' INT
    trap - HUP TERM
    rm -f "${WAITS:?}"
    echo "ENDED client: $(told)"
    now
    case $(grep -a "^EVAL_" "$L.client.log" | tail -1) in
      EVAL_OK*)
        halted && stay
        echo ">>> The arm goes home in 3 s. Ctrl-C: it holds."
        sleep 3
        halted && stay
        step home
        ;;
      *'"watchdog_hot"'*)
        halted && stay
        echo ">>> A motor is at its limit. The arm goes home."
        step home
        exit 1
        ;;
      *'"watchdog'* | *'"interrupted"'* | "") stay ;;
      *)
        halted && stay
        [ "$AT" = start ] || stay
        echo ">>> The client refused to start. The arm goes home."
        step home
        exit 1
        ;;
    esac
    ;;

  go)
    chain
    holds
    [ "$AT" = rest ] || no "the arm is not at its rest (it is: $AT)"
    call
    export CALLED=1
    hears CLIENT_SEES || {
      halted && stay
      echo ">>> The client gave up, and nothing has moved."
      step home
      exit 1
    }
    halted && stay
    step walk || {
      now
      [ "$AT" = rest ] && ! halted && exit 1
      stay
    }
    halted && stay
    step jaws || {
      now
      halted && stay
      [ "$AT" = start ] && [ "$MODE" = holding ] || stay
      echo ">>> The jaws did not open. The arm goes home."
      step home
      exit 1
    }
    halted && stay
    step client
    ;;

  release)
    now
    [ "$AT" != none ] || no "no daemon runs"
    [ "$MODE" != released ] || no "released already"
    [ "$AT" = rest ] || [ "${FORCE:-}" = 1 ] ||
      no "the arm would fall (it is: $AT). First the step home. Or hold the arm by hand and set FORCE=1"
    drop_client
    "$CLI" release "${AT_DAEMON[@]}" --yes 2>&1 | grep -i "error\|refused\|failed"
    now
    [ "$MODE" = released ] || [ "$ARM_IF" = sim ] || no "NOT released: $(told)"
    echo "GOOD release: the motors are off"
    ;;

  stop)
    now
    [ "$AT" != none ] || no "no daemon runs"
    [ "$MODE" != holding ] || no "the arm still holds: release comes first"
    drop_client
    "$CLI" stop "${AT_DAEMON[@]}" 2>&1 | grep -i "error"
    now
    [ "$AT" = none ] || no "the daemon still runs, $(told)"
    echo "GOOD stop: no daemon runs"
    ;;

  status) told ;;

  halt)
    touch "$HALT"
    # The signal again and again, until no step has moved the arm for 0.6 s: one that was just
    # starting is met too. Both programs take a second signal well.
    HIT=
    QUIET=0
    for K in {0..59}; do
      if pkill -INT -f -- "maker-arm-cli run --interface $ARM_IF "; then
        HIT=1
        QUIET=0
      else
        [ $((K % 3)) != 0 ] || ! pkill -INT -f -- "real_eval_heap.py .*--socket $SOCKET" || HIT=1
        QUIET=$((QUIET + 1))
        [ "$QUIET" -lt 6 ] || break
      fi
      sleep .1
    done
    [ -n "$HIT" ] || echo "nothing moves the arm"
    told
    ;;

  *)
    sed -n 2,15p "$0"
    exit 2
    ;;
esac
