# Qwen HTTP Inference Server

Minimal HTTP server for serving Qwen inference with OpenAI-compatible API.

## Architecture

```
┌─────────────────┐         ┌──────────────────┐
│  HTTP Handlers  │────────▶│   RequestQueue   │
│  (cpp-httplib)  │         │  (thread-safe)   │
└────────┬────────┘         └────────┬─────────┘
         │                           │
         │ blocks on                 │ pops requests
         │ TokenQueue                ▼
         │                  ┌──────────────────┐
         │◀─────────────────│ Inference Thread │
         │  pushes tokens   │  (owns model)    │
         └──────────────────└──────────────────┘
```

## Files

```
src/server/
├── inference_server.h   # Core server: queues, slots, InferenceServer class
├── slot_checkpoints.h   # Per-slot recurrent-checkpoint set (--tune slot-checkpoints=N): placement, cap, eviction
├── prefill_plan.h      # The engine calls of one text prefill, as data (interleaved prefill)
└── http_server.cpp      # HTTP routes, main(), model integration

tests/integration/
└── test_http_server.cpp # Integration tests with mock backend
```

## Integration Steps

### 1. Add Dependencies

**cpp-httplib** (header-only):
```bash
# Clone or download httplib.h
wget https://raw.githubusercontent.com/yhirose/cpp-httplib/master/httplib.h
```

**nlohmann/json** (header-only):
```bash
# Clone or download json.hpp
wget https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp
mv json.hpp nlohmann/json.hpp
```

Or use CMake FetchContent (see CMakeLists_server.txt).

### 2. Wire Up Your Forward Pass

Edit `http_server.cpp` `QweniumServerIntegration` class to match your API:

```cpp
int run_prefill(int slot_id, const std::vector<int32_t>& tokens, int start_pos) {
    // Your existing prefill code
    // Need to add slot_id parameter to build_graph if using per-slot KV cache
    ggml_cgraph* gf = forward_pass_->build_graph(tokens, start_pos, slot_id);
    // ... execute, sample first token ...
    return first_token;
}

std::vector<int> run_batched_decode(const std::vector<int32_t>& tokens,
                                    const std::vector<int>& slot_ids) {
    // Your existing batched decode
    ggml_cgraph* gf = forward_pass_->build_decoding_graph(tokens, slot_ids);
    // ... execute, sample per-slot ...
    return next_tokens;
}
```

### 3. Build

Add to your CMakeLists.txt:
```cmake
add_executable(http_server src/server/http_server.cpp)
target_link_libraries(qwenium-server PRIVATE
    your_qwen_lib
    httplib::httplib  # or just include the header
    nlohmann_json::nlohmann_json
    Threads::Threads
)
```

## Usage

### Start Server

```bash
./qwenium-server --port 8080 --model ./qwen2.5-coder-14b-instruct-q4_0.gguf
```

### API Endpoints

**Health Check**
```bash
curl http://localhost:8080/health
```
```json
{"status": "ok", "active_slots": 2, "queue_depth": 0, "requests_received": 157, "requests_completed": 147, "requests_cancelled": 5, "requests_timed_out": 4, "requests_repetition": 2, "requests_failed": 1, "tokens_generated": 1234}
```

`requests_received` always equals `requests_completed + requests_cancelled + requests_timed_out + requests_repetition + requests_failed`: every accepted request ends under exactly one outcome. `requests_failed` counts requests that were accepted but ended in a named error (rejected before a slot ran, failed at shutdown, decode compute failure). `requests_repetition` counts generations the runaway guard ended (see below).

**When the server cannot answer.** After a fatal failure `/health` answers HTTP 503:
```json
{"status": "failed", "error": "the GPU backend failed: decode_step: ...; restart the server", "active_slots": 0, "...": "the counters as above"}
```
This covers a GPU command-buffer failure (usually out-of-memory; the Metal backend stays failed until the process restarts) and an inference loop that stopped on an exception (`"the inference loop stopped: ...; restart the server"`). Requests in flight, queued or sent later end with the same message and status 503 (a stream already open gets it as an `error` event). One failed request does not change the status. A GPU failure is noticed at the compute after the failing one, so `/health` can say `ok` until the next request, and the failed step's output can reach a client or the conversation store. After a GPU failure, delete the `.node` files written around it before you restart (docs/architecture.md §6); SIGTERM still exits cleanly. An `--embed` server's `/health` does not report this.

**Runaway guard.** On by default. A generation whose most recent tokens are one block of up to 512 tokens repeated at least 8 times over at least 2048 tokens (checked every 64 generated tokens, generated tokens only) is ended early instead of running to `max_tokens` or the request timeout. Clients see `finish_reason: "length"`; the log line is `[server-stop] ... reason=repetition` and `--request-trace` records `"finish":"repetition"`. `--no-repetition-guard` turns it off.

**Defaults and `--tune` (2026-12-22).** The chat prefix cache is on for every model (`--no-chat-prefix-cache` turns it off; `--chat-prefix-cache` is accepted and changes nothing). The persistent decode graph is on for Qwen4 only (`--no-persistent-graph` turns it off; `--persistent-graph` turns it on elsewhere, where it is token-stable, not bit-identical). `--short-list FILE` (Qwen4 with guesses; 2026-12-25) scores only the few thousand words a small copy of the output matrix picks, about 2 % faster writing with the same draws; with `--draft-model` the drafter picks its words by it too, about 1 % more; the file is made for one model file by `make-short-list`. `--draft-model FILE` alone means `--speculative dflash`. The tuning knobs are `--tune name=value`, repeatable: `pld-ngram`, `pld-max-draft`, `suffix-max-match`, `suffix-min-match`, `suffix-max-draft`, `suffix-max-indexed`, `suffix-length`, `mtp-max-draft`, `prefill-decode-steps`, `slot-checkpoints`, `slot-room` (with a value) and `no-multi-speculation`, `no-prefill-interleave`, `no-slot-fork` (switches, no value). The old flag of each is refused and names its `--tune` replacement. `--conversational`, `conversation_id` and `/v1/conversations` are gone (a request with `conversation_id` is a 400): the chat prefix cache reuses a conversation's KV when the request sends its history.

**Guessing ahead (`--speculative`, `--draft-model`; off by default).** `suffix` copies from earlier text; `pld` is a simpler lookup (not on Qwen4).

- `--draft-model FILE` (Qwen4) is `suffix` plus a DFlash2 drafter for the steps copying has nothing for: about 0.45 GB plus 57 MB per slot. On recorded coding chats it was about 1.12× faster than `suffix` alone, about 1.2× on short tasks (2026-12). It drafts only while one reply is decoding.
- `--speculative mtp` on Qwen4 is `suffix` plus the model's own draft head (the NextN block in the GGUF). Memory: about 3 KB per token of context plus 128 MB per slot, about 0.4 GB per slot at 128 K. Prefill takes about 6 % longer, because the head sees every token. It drafts only while one reply is decoding. `--tune mtp-max-draft=K` is its depth (default 2 on Qwen4, 1 on Qwen 3.6). A `--conv-store` written with `mtp` and one written without it are separate: neither reads the other's nodes.
- `--draft-sampling match|sampled` (default `match`; with `dflash`, or with `mtp` on Qwen4): `match` keeps a guess when the sampler draws it; `sampled` lets the drafter draw its guess from its own distribution and keeps it with probability min(1, p/q). Both give the output distribution of plain decoding, but the same seed gives different text. A request with a `seed` repeats its text on a fresh server while it is the only one decoding; a repeat that takes the warm cached-prefix path can differ, with `match` too. At temperature 0 and for copied text nothing changes.

**Slot room (`--tune slot-room=N`, default 16384; Qwen4; 2026-12-25).** A slot starts with K/V memory for N tokens and grows by N as its conversation does, up to `-c` (~22.5 KB per token); a new, shorter conversation gives it back. The log names every change (`[slot-room] slot=0 16384 -> 49152 tokens, ...`). If the Mac cannot spare the memory, that one request fails with the numbers and the others go on. 0 = all of `-c` in every slot from the start: more memory, but none is missing later.

**Weights from the file (`--mmap-weights`, off by default; 2026-12-25).** The GPU reads the weights from the model file's own pages instead of a copy. Replies and speed are the same, and the server is ready in 1–3 s instead of 10–16 s (Qwen4, M5 Pro). The gain comes when it is idle: 3 minutes after the last request the GPU lets go of the memory, and macOS can then drop the model for other programs without writing anything to swap. The next request reads back what is missing: about 2 s if all of the 19 GB is gone, nothing you notice if nobody needed the memory. While it works the server needs as much memory as before. Do not change, replace or delete the model file while the server runs. Metal only; not with `--expert-cache-gb` or `--embed`.

**Slot fork.** With the chat prefix cache (on by default), a request that forks a conversation whose slot is still decoding (same history, different tail) copies that slot's state up to a safe boundary into a free slot and prefills only the rest, instead of a cold prefill. On by default; `--tune no-slot-fork` turns it off. It logs `[chat-cache] FORK slot=D from slot=S at pos=c, prefilled N suffix` and traces `route: "fork"`. Hybrid models (Qwen 3.5/3.6/4) fork at one of the source slot's saved recurrent checkpoints (next paragraph); Gemma needs none.

**Conversation store (`--conv-store DIR`, `--conv-store-max-gb N`, default 20; 2026-12-14).** With the chat prefix cache on a Qwen4 model. Slot state (attention and indexer rows, recurrent state, token ids) is saved to disk, so a conversation that lost its slot, or a server restart, costs a disk read (0.2 s for 25 K tokens on an M5 Pro) instead of a prefill (25 s). It is used only when it reaches at least 2048 tokens further than memory does; the request trace route is `disk-restore`, the log line `[conv-store] RESTORE`, and `/health` has a `conv_store` object (nodes, bytes, restores, skipped and damaged counts). The files hold token ids, which are the client's text: the directory is created 0700. The cap evicts least recently used first. A node is copied about every 4096 prefilled tokens and at the end of each request; one that adds fewer than 4096 tokens over the last written node waits in host RAM (at most ~190 MB per slot) and is replaced by the next turn's, or written after the slot has been idle for 30 s, when another conversation takes the slot, or at shutdown. So a normal shutdown (Ctrl-C, SIGTERM) loses nothing, and a crash loses at most the last 4095 tokens of a slot that was busy or idle under 30 s. A written node is one 66 MB state plus ~26 KB per token. A damaged file is logged, removed, and that request prefills as usual. See docs/architecture.md §6.

**Slot checkpoints (`--tune slot-checkpoints=N`, default 8; 2026-12-11).** With the chat prefix cache, a hybrid model (Qwen 3.5/3.6/4) can rewind a slot only to a position whose recurrent state was saved, so each slot keeps a set of saved states: the end of the system prompt (just after the first stop token, if that is at least 1024 tokens in), one every 16384 tokens, the end of each prompt (4 tokens before it), and the point a warm request started its suffix (the reuse boundary). A request whose longest common prefix with a slot is L restores the deepest saved state at or below L, cuts the KV back there and prefills the rest; a fork copies from one the same way. This is what keeps a compressed or edited history from prefilling cold: the system prompt and tools survive, and so does any 16384-token boundary the edit did not reach. When a slot holds more than N, the state whose loss costs the fewest tokens goes first (the one closest to its predecessor); the system-end state, the newest prompt end and the newest reuse boundary are never dropped. `--slot-checkpoints 1` (or 2) is the previous behaviour exactly: the last prompt end plus the reuse boundary, nothing else. Each state costs host RAM, about 63 MB per checkpoint on Qwen4 (20 MB on Qwen 3.5-0.8B), so the default is up to 8 per slot: the startup line `Recurrent checkpoint: ... up to N per slot x S slots = M MiB host RAM` gives the total. Gemma (no recurrent state) keeps only the prompt-end position whatever N is. The trace route stays `warm-rewind`; the `[chat-cache] HIT` line names the kind of state restored (`prompt-end`, `system-end`, `periodic`, `reuse-boundary`). A prefill that saves several states runs as several `feed_tokens` calls split at those positions, so the compute graph widths differ from an unsplit prefill: a Metal prefill split at different positions is not bit-identical to an unsplit one (the same caveat the prompt-end split always had).

**Prefill interleaved with decode (`--tune no-prefill-interleave` turns it off; 2026-12-11).** A text prompt is prefilled in chunks of at most 2048 tokens (4096 for Qwen4 with `--expert-cache-gb`), with up to K batched decode steps for the decoding slots after each chunk (`--tune prefill-decode-steps=K`, 1-64, default 4; fewer when nothing is decoding; refused with `--embed`). Concurrent prefills run shortest-remaining-first (the one assigned earlier on a tie), so a short request is never stuck behind a long prefill; the trade-off is that a long prefill waits while shorter ones keep arriving, bounded in practice by the slot count. A 60 K cold prompt therefore no longer freezes every other slot's decode for its whole length, and a small request is not stuck behind a big one. The chunks are the ones the monolithic prefill made, so output is identical with the flag on and off. A request cancelled or timed out during its prefill stops at the next chunk boundary and is counted `cancelled` / `timed_out`; `/health` `active_slots` counts a prefilling slot. Image prefill, `--prefix-cache` and everything under `--speculative` stay in one piece (the startup line says so); a model that does not chunk its prefill (the Gemma recipes) is served correctly but gains nothing. `--tune no-prefill-interleave` restores the one-piece prefill; it is refused with `--embed`.

**Sampling defaults.** A chat or completions request that leaves a sampling field out gets, per field and in this order: its own value, then the model's recommended value from the GGUF (`general.sampling.temp`, `general.sampling.top_k`, `general.sampling.top_p`, `general.sampling.min_p`, optional keys), then the built-in (temperature 0 = greedy, top_k 40, top_p 0.95, min_p 0.05). An explicit `temperature: 0` is always greedy. A model with none of those keys keeps greedy decoding for a request without `temperature`. `min_p` (keep tokens with p >= min_p x the top token's p; 0 switches it off) and `repetition_penalty` (default 1 = off; acts only on the first generated token, because the decode loop keeps no token history) are accepted request fields. A bad value (e.g. `min_p` 1.5) is a 400 naming the parameter, the expected range and the actual value. The startup log shows the result, e.g. `Sampling defaults: source=gguf temp=1.0 top_k=20 top_p=0.95 min_p=0.05`, and `--request-trace` records the temperature, top_k, top_p and min_p each request really used. `--no-gguf-sampling` ignores the GGUF's keys and drops the built-in min_p to 0: an absent temperature is greedy again, exactly as before this feature. A GGUF key of the wrong type fails the load. With `--speculative`, accepted draft tokens are checked against the model's argmax, so a sampled request is only sampled at the first token of each speculative step.

**Request timeout.** Measured in time the machine was awake (`CLOCK_UPTIME_RAW` on macOS, `CLOCK_MONOTONIC` on Linux), so a laptop that sleeps with requests in flight does not time them out on wake. The `[server-stop]` line prints `elapsed` (wall) and `awake` (what the timeout used).

**Non-Streaming Completion**
```bash
curl -X POST http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Write a hello world in Python:", "max_tokens": 100}'
```
```json
{
  "choices": [{"text": "print(\"Hello, World!\")", "finish_reason": "stop"}],
  "usage": {"completion_tokens": 15}
}
```

**Streaming Completion (SSE)**
```bash
curl -X POST http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Count to 5:", "max_tokens": 50, "stream": true}'
```
```
data: {"choices": [{"text": "1"}]}

data: {"choices": [{"text": ","}]}

data: {"choices": [{"text": " "}]}

data: {"choices": [{"text": "2"}]}

...

data: [DONE]
```

**MoE models bigger than RAM (`--expert-cache-gb N`, off by default; 2026-12-20).** The experts stay on the SSD and `N` GB (2^30 bytes) of GPU memory hold a per-layer expert cache (the same number of experts for every layer) and two whole-layer buffers; the rest of the model is resident as before. Metal and MoE models only (served and measured on Qwen4; Qwen 3.6 and Gemma 4 26B are gated at the engine level only); the logits are bit-identical to the resident run, so the answers are, and conversations saved with the flag on restore with it off and the reverse. The server refuses at start, before any weights load and with the numbers: a dense model, `--speculative mtp` and `dflash`, `--draft-model`, `--mmproj`, `--embed`, a budget too small for the two buffers and 16 experts a layer, and a total (weights + KV of every slot + experts) over 65% of RAM or over what macOS has available less 6 GB. There is no flag to raise that limit. After the slots, the scheduler reserves, the `--persistent-graph` scheduler and the copy-drafting buffers exist, the real total is checked again and the server does not serve if it is over. One cache serves all slots: a batched step loads the union of what its slots need, so two slots decoding different work share the hit rate. While another slot is busy a prefill does not refill the cache from its chunks (it would replace the experts that slot is decoding with); a prefill alone does, so the next turn starts warm. Copy drafting (`--speculative suffix`) works and pays (a request that copies code: 69 tok/s against 15 without drafting at 40% of the experts cached). The startup log has one `Expert streaming ON` line (experts per layer, memory) and the `[expert-cache]` counters (stops, ids, experts read, hit rate, whole layers read, short-path stops, fill copies, MB read) are printed at the start of every request and at exit. A failed read of expert weights (a truncated or vanished file) fails the running requests with the named error, `/health` answers 503 `failed` with the cause (`an expert read failed: expert_store: layer 39: ...; restart the server`), and nothing from the failed pass is sent, stored in the conversation store or kept as a checkpoint; the failure is permanent for the process. Design and numbers: `plan-expert-streaming.md` (local), `docs/architecture.md` section 5.

**List Models**
```bash
curl http://localhost:8080/v1/models
```

## Configuration

In `http_server.cpp` main():

```cpp
qwenium::InferenceServer::Config config;
config.max_slots = 10;           // Max concurrent generations
config.max_queue_depth = 100;    // Reject requests if queue exceeds this
config.request_timeout = 120s;   // Kill requests after this much awake time
config.repetition_guard = true;  // End verbatim-loop generations early (--no-repetition-guard)
config.system_prompt_len = 0;    // If using prefix caching
```

## Key Design Decisions

1. **Single inference thread**: All model operations happen on one thread. HTTP threads block on per-request `TokenQueue`. This avoids ggml synchronization complexity.

2. **Callback-based integration**: `InferenceServer` doesn't depend on your model types. Wire up via `set_prefill()`, `set_batched_decode()`, etc.

3. **Static batching**: All active slots decode together. Simpler than continuous batching, sufficient for 10 concurrent users.

4. **Request rejection**: When queue is full, return 503. Client can retry. Better than unbounded queuing.

## Running Tests

```bash
# Build with tests enabled
cmake -B build -DBUILD_TESTING=ON
cmake --build build

# Run tests
cd build && ctest --output-on-failure
```

Tests use a mock backend - no GPU/model required.

## TODO for Production

- [ ] Request ID tracking for logging
- [ ] Prometheus metrics endpoint
- [ ] Graceful drain on shutdown
- [ ] Rate limiting per client
- [ ] Authentication (API key header)
- [ ] CORS headers for browser access