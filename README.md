# Qwenium

**A local inference engine for a few model families, done well on a Mac.**

Qwenium runs Qwen and Gemma models on Apple Silicon. It is written in C++ on
[ggml](https://github.com/ggml-org/ggml) and Metal, and ships as an
OpenAI-compatible server, a CLI and a library. It is built for two jobs:

- **A local backend for coding agents.** Qwen 4 35B-A3B with up to 192K tokens
  of context on a 48 GB MacBook, with tool calling, and with conversations that
  stay warm in memory and on disk, so a turn reads only what is new.
- **Answers you can check.** Attention, expert routing and token choices can be
  read from the forward pass itself, and a greedy run can be repeated.

## Quick start

```bash
cmake -B build -DGGML_USE_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/bin/qwenium-server -m model.gguf -c 8192 -s 2     # http://localhost:8080/v1
./build/bin/qwenium model.gguf --chat                     # or chat in the terminal
```

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Explain quicksort"}], "max_tokens": 300}'
```

`-c` is the context per slot (default 2048) and `-s` the number of concurrent
requests (1–10, default 10). Both cost memory; on Qwen4 a slot takes it as its
conversation grows. `--help` on either binary lists every flag.

> The server has no authentication and listens on every network your machine is
> on. Add `--host 127.0.0.1` to keep it to this machine.

### As a coding-agent backend

```bash
./build/bin/qwenium-server -m Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf \
  -c 131072 -s 3 --fast-compaction --speculative suffix \
  --conv-store ~/.cache/qwenium --host 127.0.0.1
```

The chat prefix cache is on by default, and so is the persistent decode graph on
Qwen 4. `scripts/serve-qwen4.sh` holds the whole daily command (Qwen 4 IQ4_XS, two
slots, 192K, the drafter below, the conversation store, the request trace);
arguments after it override its own, and `--help` lists every flag.

Point any OpenAI-compatible agent at `http://localhost:8080/v1`. Developed
against [Qwen Code](https://github.com/QwenLM/qwen-code), which has been its
daily load since December 2026. One working morning, with the drafter below on:
231 requests, prompts up to 98K tokens, none failed, 94% of the prompt tokens
reused, and half of the prompts read in under 1.5 seconds.

## Models

| Model | Design | Images | Tools | Memory (quant) |
|---|---|:-:|:-:|---|
| **Qwen 4** 35B-A3B | DeltaNet + sparse attention + MoE, 192K context | – | ✓ | ~16 GB (Q2_K_XL) ¹ |
| **Qwen 3.6** 35B-A3B | DeltaNet + attention + MoE | ✓ | ✓ | 13–16 GB (Q2–Q3) |
| **Qwen 3.5 / 3.8** 0.8B–27B | DeltaNet + attention | ✓ | ✓ | 1.4–14 GB |
| **Qwen 2.5 / 3** | Transformer | – | Qwen 3 | 0.6–9 GB |
| **Gemma 4** 12B, 26B-A4B | Transformer, dense or MoE | ✓ | ✓ | 10–16 GB |
| **Gemma 1 / 2 / 3** | Transformer | Gemma 3 | – | 1.5–6 GB |
| **EmbeddingGemma 2** | Encoder: text and image embeddings | ✓ | – | < 1 GB |

Memory is weights only; context comes on top. Apart from Qwen 4, the engine is
designed for contexts up to about 10K.

¹ Plus an 11.5 GB table that is read in place from the file, not copied to the GPU.

**Bigger than memory.** `--expert-cache-gb N` (MoE models, Metal) leaves the
experts on the SSD and keeps N GB of them cached on the GPU; the whole process
stays within 65% of RAM. Qwen 4 at Q8_0 (38 GB plus a 22 GB table) runs on a
48 GB Mac at 25–32 tok/s with a 17–18 GB cache; prefill is about 800 tok/s,
limited by the SSD. Not with images.

## What it does

**Serving**
- `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings` (`--embed`),
  with streaming, batched decoding and per-request sampling.
- Tool calling, streamed or not, in each model's own format. `tool_choice`
  `required` or a named function is enforced by a grammar.
- On Qwen 3.5 and later, long prompts are read in chunks, so other replies keep
  moving meanwhile.
- `grammar`: constrain the output with GBNF.
- Images as `image_url`, or `--image` in the CLI, with a `--mmproj` file.

**Not reading the same text twice**

| Flag | Keeps |
|---|---|
| (on by default; `--no-chat-prefix-cache` turns it off) | Each conversation's state in its slot, with checkpoints to rewind to and copies for forks. A client resends its history; no handle is needed |
| `--conv-store DIR` | Conversations on disk, across evictions and restarts (Qwen 4; default cap 20 GB, 3 days) |
| `--fast-compaction` | Qwen Code's summary requests answered from the conversation in the slot, without a think block (Qwen 4; needs the chat prefix cache) |
| `--prefix-cache DIR` | A recurring system prompt on disk |
| `--image-embed-cache DIR` | Encoded images |

The cache directories hold your conversations and images in a recoverable form.
Treat them as private.

**Speed options**
- `--speculative suffix` copies ahead when the model repeats earlier text, as
  it does when editing code. `pld` is a simpler lookup (not on Qwen 4), and
  `mtp` uses Qwen 3.6's trained draft head (experimental).
- `--draft-model FILE` (Qwen 4, server only; alone it means `--speculative dflash`) is `suffix`
  plus a small DFlash2 drafter model for the steps copying has nothing for. On
  recorded coding chats it was about 1.12× faster than `suffix` alone, about
  1.2× on short tasks. It takes about 0.45 GB of memory plus 57 MB per slot, and drafts
  only while one reply is decoding. The drafter GGUF must carry
  `dflash.target_feature_tap`.
- `--speculative mtp` on Qwen 4 is `suffix` plus the model's own trained
  draft head (the NextN block in the GGUF) for the steps copying has nothing
  for. It needs no extra file. Memory: the head's cache and residual ring,
  about 3 KB per token of context plus 128 MB per slot (about 0.4 GB per slot
  at 128 K). Prefill takes about 6% longer (the head sees every token), and
  it drafts only while one reply is decoding. `--tune mtp-max-draft=K` is its depth
  (default 2 on Qwen 4, 1 on Qwen 3.6). Saved conversations (`--conv-store`)
  then also hold the head's rows, so a store written with `mtp` and one
  written without it are separate (neither reads the other's nodes).
- `--draft-sampling match|sampled` (default `match`; with `--speculative dflash`
  or, on Qwen 4, `mtp`): `match` keeps a guess when the sampler draws it;
  `sampled` lets the drafter draw its guess from its own distribution and keeps
  it with probability min(1, p/q). Both give the output distribution of plain
  decoding; with `sampled` the same seed gives different text than `match`
  (a request with a `seed` repeats its text on a fresh server while it is the only
  one decoding: the drafter's draws have a generator per slot, seeded from it. A
  repeat that takes the warm cached-prefix path can differ, with `match` too).
  At temperature 0 and for copied text nothing changes.
- `--persistent-graph` reuses the decode graph between steps. On by default on
  Qwen 4 (`--no-persistent-graph` turns it off); opt-in on Qwen 3.5 and later and
  Gemma 3, where it is token-stable, not bit-identical.
- `--flash-attn` fuses attention into one kernel: 5–32% faster decode depending
  on the model. Not for Qwen 4, whose sparse attention is already fused.
- `--kv-f16` halves the attention cache. Qwen 4 always uses it.

**Operations**
- `/health` reports counters, and answers 503 when the engine can no longer
  serve.
- `--request-trace FILE` logs timings and cache use per request, without text.
- `--mmap-weights` reads the weights from the model file's own pages instead of a
  copy: ready in seconds, and after 3 idle minutes macOS can use the memory for
  other programs. The next request brings the model back in about 2 s.
- `--tune NAME[=VALUE]` (repeatable) holds the knobs that help to find a bug and
  that nobody needs daily: `pld-ngram`, `pld-max-draft`, `suffix-max-match`,
  `suffix-min-match`, `suffix-max-draft`, `suffix-max-indexed`, `suffix-length`,
  `mtp-max-draft`, `no-multi-speculation`, `prefill-decode-steps`,
  `no-prefill-interleave`, `no-slot-fork`, `slot-room`, `slot-checkpoints` and `guess-profile`
  (what checking guesses costs on your setup, measured by `make-guess-profile`). Before December
  22, 2026 each was a flag of its own; the old flag is refused and names its
  replacement.
- `--conversational`, the `conversation_id` field and `/v1/conversations` were
  removed on the same day. A request that sends `conversation_id` gets a 400.
- The CLI can save a session and resume it later (`--save-session`,
  `--load-session`; not on Qwen 4).

## Answers you can check

- **Where it looked.** The attention rows of any layer and head are readable
  from the same forward pass, on every generative model except Qwen 4.
- **What decided it.** Greedy decoding of a single request is repeatable, so
  you can remove a line of the input, run again and see what changed. MoE
  expert choices can be captured and replayed.
- **Proof.** A snapshot names the model, quant and kernel path that made it, and
  refuses to load on any mismatch. The model check covers the file's header and
  tensor table, not the weight data, so a fine-tune can pass as its base.

Programs that link the engine use one API for this,
[`engine/readout`](src/engine/readout.h). Turning these signals into citations
or verdicts is the client's job.

## Performance

Qwen 4 35B-A3B (UD-Q2_K_XL) on a MacBook Pro M5 Pro, 48 GB, December 2026:

| | tok/s |
|---|---|
| Decode, one request, 1K / 32K context | 61 / 55 |
| Decode, 2 / 3 requests at 8K, total | 78 / 88 |
| Prefill, 6K–27K prompts | 1,080–1,160 |

- **Speculation comes on top** and depends on the text. Live coding sessions
  averaged 65–70 tok/s for a reply decoding alone, and about 40 tok/s each when
  several ran at once.
- **llama.cpp is faster on raw speed.** In side-by-side runs its prefill was
  about 1.1× faster. Its decode was 1.24–1.29× faster on 11 December; Qwenium's
  decode has improved by roughly 20% at 1K since, and the comparison has not
  been repeated.
- **Batching depends on the model:** ten requests at once give about 4× the
  throughput of one on a dense 14B, but at most about 1.6× on Qwen 3.6
  ([details](docs/note-batch-scaling-cross-family.md)).

## Working on the code

```
src/
├── layers/        one module per layer type (attention, DeltaNet, MoE, QSA, ...)
├── models/        one recipe per model, composed from those layers
├── state/         KV cache and recurrent state
├── graph_inputs/  typed inputs: tokens, positions, masks, images
├── engine/        the loaded model, one step over it, the readout API
├── sampling/      sampling, grammars, speculative decoding
├── session/       snapshots and the on-disk caches
├── loader/        GGUF, tokenizers, chat templates, tool formats
├── vision/        image encoders
├── image/         image decoding and resizing
├── server/        the HTTP server
└── cli/           the terminal client
```

Adding a model means adding a recipe. An interface counts as done only once it
hosts both a Qwen and a Gemma model. Start with
[`docs/architecture.md`](docs/architecture.md), the map of the system as built;
[`CLAUDE.md`](CLAUDE.md) has the short list of rules.

```bash
cmake -B build -DQWEN3_BUILD_TESTS=ON -DGGML_USE_METAL=ON
cmake --build build -j
./build/bin/unit-tests          # most modules; needs no model
ctest --test-dir build          # everything; model tests read *_MODEL_PATH
```

A module `src/<dir>/<module>.cpp` has its test in
`tests/unit/test_<module>.cpp`. Issues and PRs are welcome; please keep the
codebase small and modular.

## Credits

Built on [ggml](https://github.com/ggml-org/ggml) and concepts from
[llama.cpp](https://github.com/ggml-org/llama.cpp), by Georgi Gerganov and the
ggml community. Also uses
[cpp-httplib](https://github.com/yhirose/cpp-httplib),
[nlohmann/json](https://github.com/nlohmann/json), stb and
[GoogleTest](https://github.com/google/googletest). CMake fetches what is not
vendored.

[MIT](LICENSE)
