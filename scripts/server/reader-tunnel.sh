#!/usr/bin/env bash
# Keep a foreground loopback forward alive for a resumable reader job.
# LATENTSELF_SSH_HOST=<bulk SSH route> scripts/server/reader-tunnel.sh [local-port]
set -eu
port=${1:-18003}
[[ $port =~ ^[0-9]{1,5}$ ]] && (( 10#$port >= 1 && 10#$port <= 65535 )) || exit 2
host=${LATENTSELF_SSH_HOST:?set the SSH host for bulk reader traffic}
child=
trap 'if [[ -n $child ]]; then kill "$child" 2>/dev/null || true; fi; exit 0' TERM INT HUP
delay=1
while true; do
    started=$SECONDS
    ssh -nNT -C -o BatchMode=yes -o ExitOnForwardFailure=yes -o ConnectTimeout=8 \
        -o ServerAliveInterval=15 -o ServerAliveCountMax=2 \
        -L "127.0.0.1:$port:127.0.0.1:8003" "$host" &
    child=$!
    status=0
    wait "$child" || status=$?
    child=
    if (( SECONDS - started >= 60 )); then delay=1; fi
    if (( delay > 16 )); then
        echo "$(date -u '+%FT%TZ') SSH reconnect attempts exhausted" >&2
        exit 1
    fi
    echo "$(date -u '+%FT%TZ') SSH exit $status, reconnecting in ${delay}s" >&2
    sleep "$delay"
    delay=$((delay * 2))
done
