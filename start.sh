#!/usr/bin/env bash
# Start Ollama, open the audiobook menu, and stop what was started on exit.
# The Drama 3 server only starts with: DRAMA3=1 ./start.sh
set -eu
cd -- "$(dirname -- "$0")"
export PATH="$PWD/.runtime/whisper-build/bin:$PATH"
started=()
stop() { [ ${#started[@]} -eq 0 ] || kill "${started[@]}" 2>/dev/null || true; }
trap stop EXIT
up() { curl -fsS --max-time 2 "$1" >/dev/null 2>&1; }
wait_for() {
  for _ in {1..30}; do up "$1" && return; sleep 1; done
  echo "$2 did not start. See $3." >&2; exit 1
}
if [ -n "${DRAMA3:-}" ] && up http://127.0.0.1:8000/v1/models; then
  echo "The Higgs server is running and uses most of the GPU. Stop it before using Drama 3." >&2
  sleep 3
fi
# setsid keeps Ctrl+C in the menu from reaching the servers.
if ! up http://127.0.0.1:11434/api/tags; then
  OLLAMA_MODELS="$PWD/models/ollama" setsid .runtime/bin/ollama serve > .runtime/ollama.log 2>&1 &
  started+=($!)
fi
if [ -n "${DRAMA3:-}" ] && ! up http://127.0.0.1:8001/health; then
  setsid .runtime/start-drama3.sh > .runtime/drama3-server.log 2>&1 &
  started+=($!)
fi
wait_for http://127.0.0.1:11434/api/tags Ollama .runtime/ollama.log
[ -z "${DRAMA3:-}" ] || wait_for http://127.0.0.1:8001/health "The Drama 3 server" .runtime/drama3-server.log
.runtime/app-env/bin/python -m audiobook_ai "$@"
