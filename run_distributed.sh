#!/usr/bin/env bash
# Helper that boots 4 worker processes + 1 scheduler process for the
# distributed deployment mode. Run from the project root.
#
# After starting, in another terminal:
#   python -m server.http_load_test --users 200

set -e
cd "$(dirname "$0")"
export PYTHONPATH=.

NUM_WORKERS=${NUM_WORKERS:-4}
BASE_PORT=${BASE_PORT:-8100}
STRATEGY=${STRATEGY:-load_aware}

WORKER_URLS=()
for i in $(seq 0 $((NUM_WORKERS - 1))); do
    PORT=$((BASE_PORT + i))
    echo "Starting worker $i on port $PORT ..."
    python -m server.worker_server --id $i --port $PORT &
    WORKER_URLS+=("http://127.0.0.1:$PORT")
done

# Give workers a moment to bind their sockets.
sleep 2

echo "Starting scheduler with strategy=$STRATEGY ..."
python -m server.scheduler_server --strategy "$STRATEGY" --workers "${WORKER_URLS[@]}"
