#!/usr/bin/env bash
# serve-qwen4.sh -- the daily server: Qwen4-35B-A3B UD-IQ4_XS, 2 slots, 192 K context,
# the DFlash2 drafter, fast compaction, the conversation store and the request trace.
# The paths are relative to the repository root, whatever directory this runs from.
#
#   scripts/serve-qwen4.sh                 serve on 127.0.0.1:18096
#   scripts/serve-qwen4.sh -c 32768 -p 18097   extra arguments go to qwenium-server after
#                                          these ones, so they override them (the last one wins)
#
# The binary is $QWENIUM_SERVER, else build-metal/bin/qwenium-server, else
# build/bin/qwenium-server. The log is appended to ~/qwenium-traces/server.log
# ($QWENIUM_SERVER_LOG overrides the path). Stop it with Ctrl-C or SIGTERM.
# A build from before the 192 K ceiling (December 25, 2026) refuses the context: add -c 131072.
# QWENIUM_SHORT_LIST= (empty) starts without --short-list, for a build that does not know it.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

server="${QWENIUM_SERVER:-}"
if [[ -z "$server" ]]; then
    for candidate in build-metal/bin/qwenium-server build/bin/qwenium-server; do
        if [[ -x "$candidate" ]]; then server="$candidate"; break; fi
    done
fi
if [[ -z "$server" || ! -x "$server" ]]; then
    echo "serve-qwen4.sh: expected an executable qwenium-server (QWENIUM_SERVER, build-metal/bin or build/bin), actual: none under $root" >&2
    exit 1
fi

model="models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
drafter="models/Qwen4-35B-A3B-DFlash2/dari-agent/dari-agent-Q8_0-tap.gguf"
# The small copy of the model's output matrix (make-short-list, about 3 % faster writing). Made for this model file only.
short_list="${QWENIUM_SHORT_LIST-models/Qwen4-35B-A3B/UD-IQ4_XS/short-list-768.gguf}"
for file in "$model" "$drafter" ${short_list:+"$short_list"}; do
    if [[ ! -f "$file" ]]; then
        echo "serve-qwen4.sh: expected the file $root/$file, actual: not found" >&2
        exit 1
    fi
done

# The weights are read from the model file's own pages, so macOS can take the memory while the server is idle.
# A build from before December 25, 2026 does not know the flag and starts without it.
mapped=""
help="$("$server" --help 2>&1 || true)"
if [[ "$help" == *"--mmap-weights"* ]]; then mapped=1; fi

traces="$HOME/qwenium-traces"
log="${QWENIUM_SERVER_LOG:-$traces/server.log}"
mkdir -p "$traces" "$HOME/qwenium-cache/conv-store" "$(dirname "$log")"

echo "serve-qwen4.sh: $server, log $log" >&2
exec "$server" \
    -m "$model" -c 196608 -s 2 \
    --draft-model "$drafter" \
    ${short_list:+--short-list "$short_list"} \
    ${mapped:+--mmap-weights} \
    --fast-compaction \
    --conv-store "$HOME/qwenium-cache/conv-store" --conv-store-max-gb 50 \
    --request-trace "$traces/requests.jsonl" \
    --host 127.0.0.1 -p 18096 \
    "$@" >>"$log" 2>&1
