#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$(pwd -P)
python="${STRATA_PYTHON:-terminal/.venv/bin/python}"
config=sm86/configs/strata-qwen4-gsq-iq3xxs-1xRTX3xxx-uncensored-ngiq4-ram.json
port=8080

case "${1-}" in
  '') [[ $# == 0 ]] || exit 2 ;;
  --stop) [[ $# == 1 ]] || exit 2 ;;
  *) echo "Usage: $0 [--stop]" >&2; exit 2 ;;
esac

# Match this checkout, config and port, including an instance started by hand.
pids=()
for pid in $(pgrep -f 'terminal/serve/server[.]py' || true); do
  [[ $(readlink "/proc/$pid/cwd") == "$root" ]] || continue
  mapfile -d '' -t argv < "/proc/$pid/cmdline" || continue
  [[ ${argv[*]:1} == "terminal/serve/server.py --engine strata --config $config --port $port" ]] || continue
  pids+=("$pid")
done

if [[ ${1-} == --stop ]]; then
  if [[ ${#pids[@]} == 0 ]]; then
    echo "Strata already stopped."
    exit 0
  fi
  for pid in "${pids[@]}"; do
    kill -TERM "$pid"
    timeout 60 tail --pid="$pid" -f /dev/null || { echo "Timed out waiting for PID $pid to stop." >&2; exit 1; }
  done
  echo "Strata stopped."
  exit 0
fi

if [[ ${#pids[@]} != 0 ]]; then
  echo "Strata already running (PID ${pids[0]}, port $port)."
  exit 0
fi

mkdir -p logs

echo "[sm86] as shipped, $config binds 0.0.0.0 with no API key: every device on this network can use the model." >&2
echo "[sm86] to restrict it, add \"api_key\" in the config or set \"host\": \"127.0.0.1\"." >&2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export STRATA_NO_ARENA_THP=1 STRATA_GDN_SPLIT=16 STRATA_MOE_SH9=0
exec "$python" terminal/serve/server.py --engine strata --config "$config" --port "$port"
