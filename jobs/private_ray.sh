# A private Ray cluster per job (its own temp dir and free ports), sourced by the patched launcher in place of
# `ray stop --force` / `ray start --head`.
RAY_TMP=${RAY_TMP:-/tmp/ray_${SLURM_JOB_ID:-$$}_oprd}
# This job's cluster from an earlier launch (training before the tests): every Ray process has its session dir,
# $RAY_TMP/session_*, in its command line; other jobs' processes and the job's own shells do not.
if pkill -u "$USER" -f -- "$RAY_TMP/session_" 2>/dev/null; then
  sleep 5
  pkill -9 -u "$USER" -f -- "$RAY_TMP/session_" 2>/dev/null || true
fi

private_ray_start() {
  local p
  # Ray turns token authentication on by itself when ~/.ray/auth_token exists, except in a driver given an
  # explicit address (RAY_ADDRESS), which then sends no token and is refused. Set the mode for both sides.
  export RAY_AUTH_MODE=token
  p=($(python3 -c '
import socket
socks = [socket.socket() for _ in range(9)]
for s in socks:
    s.bind(("", 0))
print(" ".join(str(s.getsockname()[1]) for s in socks))'))
  # min/max worker port 0: workers bind to ports the OS picks, not to the shared default range 10002-19999.
  ray start --head --temp-dir="$RAY_TMP" --port="${p[0]}" --node-manager-port="${p[1]}" \
    --object-manager-port="${p[2]}" --ray-client-server-port="${p[3]}" --dashboard-agent-listen-port="${p[4]}" \
    --dashboard-agent-grpc-port="${p[5]}" --metrics-export-port="${p[6]}" --runtime-env-agent-port="${p[7]}" \
    --dashboard-port="${p[8]}" --include-dashboard=false --min-worker-port=0 --max-worker-port=0
  RAY_ADDRESS=$(cat "$RAY_TMP/ray_current_cluster")
  export RAY_ADDRESS
  echo "private Ray cluster at $RAY_ADDRESS, temp dir $RAY_TMP"
}
