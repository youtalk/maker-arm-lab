#!/usr/bin/env bash
# One run on the arm through the serve daemon, from the daemon start to the session log
# (docs/ms5-foundations.md section 7.2).
#
#   bash scripts/real_daemon_session.sh NAME PLAN.json [PARAMS.json]
#
# It writes $MS5_CONTROL/logs/NAME.{jsonl,marks.json,serve.log,launch.log,session.log} and
# $MS5_CONTROL/h5/NAME.h5. On can0 the arm must lie in its folded rest, with a person at the
# e-stop: the daemon start turns the torque on. Whatever happens after that start, the
# script walks the arm to the park pose when the daemon still follows, runs go_home,
# releases the torque, stops the ROS stack and stops the daemon. It prints one SESSION_OK
# or SESSION_FAIL line last.
#
# Environment (defaults in parentheses):
#   MS5_CONTROL    the ledger directory (~/data/maker-arm-ms5/control); its ros.sh sets ROS up
#   MS5_DAEMON     the daemon's config directory (maker_arm_description's config/daemon)
#   MS5_INTERFACE  can0 or sim (can0); sim runs simarm.launch.py and no go_home
#   MS5_PROFILE    the profile file: a name in MS5_DAEMON or a path
#                  (real_profile_caps05.json; sim: sim_profile.json)
#   MS5_DYNAMICS   the dynamics file (MS5_DAEMON/dynamics_urdf.json)
#   MS5_PARK       the park pose, six angles ("0 -0.17 0.16 0 0 0": just inside the SRDF home)
#   MS5_GO_HOME    strict or near (strict); near accepts a go_home that stops just short
#   START_TEMP, STOP_TEMP  the run's temperature limits, C (45, 60)
set -u
if [ $# -lt 2 ]; then
  echo 'SESSION_FAIL {"reason": "usage: real_daemon_session.sh NAME PLAN.json [PARAMS.json]"}'
  exit 2
fi
NAME=$1 PLAN=$(realpath "$2") PARAMS=${3:+$(realpath "$3")}
LAB=$(cd "$(dirname "$0")/.." && pwd)
C=${MS5_CONTROL:-$HOME/data/maker-arm-ms5/control}
D=${MS5_DAEMON:-$HOME/src/maker_arm_ros2/install/maker_arm_description/share/maker_arm_description/config/daemon}
IF=${MS5_INTERFACE:-can0}
if [ "$IF" = sim ]; then
  PROFILE=${MS5_PROFILE:-sim_profile.json}
  launch=(ros2 launch maker_arm_bringup simarm.launch.py)
else
  PROFILE=${MS5_PROFILE:-real_profile_caps05.json}
  launch=(ros2 launch maker_arm_bringup real.launch.py auto_park:=false idle_home_s:=0.0)
fi
case "$PROFILE" in */*) PROFILE=$(realpath "$PROFILE") ;; *) PROFILE=$D/$PROFILE ;; esac
PARK=${MS5_PARK:-0 -0.17 0.16 0 0 0}
CLI=$HOME/.cargo/bin/maker-arm-cli  # the absolute path: a systemd unit does not get this PATH
PY=$LAB/.venv/bin/python
export PATH=$HOME/.cargo/bin:$PATH
cd "$C" || exit 1
mkdir -p logs h5
exec > >(tee "logs/$NAME.session.log") 2>&1
for taken in "logs/$NAME.jsonl" "logs/$NAME.marks.json" "h5/$NAME.h5"; do
  [ -e "$taken" ] && { echo "SESSION_FAIL {\"reason\": \"$taken exists\"}"; exit 1; }
done
[ -f "$PLAN" ] || { echo "SESSION_FAIL {\"reason\": \"no plan $PLAN\"}"; exit 1; }

say() { echo "[$(date +%H:%M:%S)] $*"; }
status() { "$CLI" status --interface "$IF" 2>&1 | cut -c1-400; }
lab_run() {  # PLAN MARKS START_TEMP STOP_TEMP: play a plan, end at the park pose
  # shellcheck disable=SC2086  # PARK is six words
  "$PY" "$LAB/scripts/real_daemon_run.py" --plan "$1" --profile "$PROFILE" --marks "$2" \
    --interface "$IF" --start_temp "$3" --stop_temp "$4" --park $PARK --yes
}
finish() {
  case "$(status)" in
    *'"mode": "following"'* | *'"mode": "holding"'*)
      # A release in a raised pose drops the arm: walk to the park pose first.
      echo '{"segments": [{"hold": 0.2}]}' > "logs/$NAME.park.json"
      say "park: $(lab_run "logs/$NAME.park.json" "logs/$NAME.park.marks.json" 70 70 2> /dev/null | tail -1)"
      [ "$IF" = sim ] || say "go_home: $(timeout 60 ros2 run maker_arm_bringup go_home 2>&1 | tail -1)"
      ;;
  esac
  say "release"
  "$CLI" release --interface "$IF" --yes 2>&1 | tail -2
  sleep 1
  say "after release: $(status | cut -c1-40)"
  systemctl --user stop ms5ctl-launch 2> /dev/null
  sleep 2
  "$CLI" stop --interface "$IF" 2>&1 | tail -1
  sleep 1
  if pgrep -f "maker-arm-cli serve --interface=$IF" > /dev/null; then
    say "WARNING: the daemon still runs (a fault hold?). The motors may hold torque: $(status)"
  fi
}
fail() {  # REASON: stop everything and print the token
  trap - EXIT
  finish
  echo "SESSION_FAIL {\"reason\": \"$1\", \"name\": \"$NAME\"}"
  exit 1
}

[ "$IF" = sim ] || say "scan: $("$CLI" scan --can "$IF" 2>&1 | awk 'NR>1 {printf "%s:%sC:%s ", $2, $7, $9}')"
DYNAMICS=${MS5_DYNAMICS:-$D/dynamics_urdf.json}
serve=("$CLI" serve "--interface=$IF" "--profile=$PROFILE" "--dynamics=$DYNAMICS"
  "--gripper_map=$(cat "$D/gripper_map.txt")" "--telemetry=$C/logs/$NAME.jsonl")
# The plugin connects only to a daemon with its own digest: give the launch the same files.
[ "$IF" = sim ] || launch+=("profile:=$PROFILE" "dynamics:=$DYNAMICS")
if [ -n "$PARAMS" ]; then
  serve+=("--params=$PARAMS")
  launch+=("params:=$PARAMS")
fi
say "daemon start (torque on): ${serve[*]}"
systemd-run --user --unit=ms5ctl-daemon --collect --quiet \
  bash -c "exec $(printf '%q ' "${serve[@]}") > $C/logs/$NAME.serve.log 2>&1"
sleep 4
if ! grep -q SERVE_READY "logs/$NAME.serve.log"; then
  cat "logs/$NAME.serve.log"
  fail "the daemon did not start"
fi
trap finish EXIT
set +u  # the ROS setup files read unset variables
source "$C/ros.sh"
set -u
say "launch"
systemd-run --user --unit=ms5ctl-launch --collect --quiet \
  bash -c "export MS5_DOMAIN=${MS5_DOMAIN:-}; source $C/ros.sh; exec $(printf '%q ' "${launch[@]}") > $C/logs/$NAME.launch.log 2>&1"
for _ in $(seq 30); do
  grep -q "Configured and activated arm_controller" "logs/$NAME.launch.log" 2> /dev/null && break
  sleep 1
done
grep -q "Configured and activated arm_controller" "logs/$NAME.launch.log" 2> /dev/null ||
  fail "no arm_controller (see logs/$NAME.launch.log)"
if [ "$IF" != sim ]; then
  home=$(timeout 60 ros2 run maker_arm_bringup go_home 2>&1 | tail -3)
  say "go_home: $home"
  case "$home" in
    *"the arm is at home"*) ;;
    *"from its goal"*"The arm holds there"*)
      # A profile under caps 0.5 sags past go_home's arrival band. The run walks from the
      # measured pose, so near home is enough when the caller says so.
      [ "${MS5_GO_HOME:-strict}" = near ] || fail "go_home"
      ;;
    *) fail "go_home" ;;
  esac
fi
say "run $PLAN"
token=$(lab_run "$PLAN" "logs/$NAME.marks.json" "${START_TEMP:-45}" "${STOP_TEMP:-60}" | tail -1)
say "$token"
say "end: $(status)"
trap - EXIT
finish
say "$("$PY" "$LAB/scripts/real_daemon_log.py" --telemetry "logs/$NAME.jsonl" \
  --marks "logs/$NAME.marks.json" --out "h5/$NAME.h5" 2>&1 | tail -1)"
case "$token" in
  DRUN_OK*) echo "SESSION_OK {\"name\": \"$NAME\", \"log\": \"$C/h5/$NAME.h5\"}" ;;
  *) echo "SESSION_FAIL {\"reason\": \"the run\", \"name\": \"$NAME\"}" ;;
esac
