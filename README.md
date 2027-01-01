# Qwenium

**Run a serious coding agent on your MacBook. No cloud, no API key.**

Qwenium is an inference engine for Qwen, Gemma and Muse models on Apple Silicon.
It does a few models and does them well, instead of running everything. You get an
OpenAI-compatible server, a terminal chat and a C++ library.

- **Long conversations stay quick.** Qwen 4 35B-A3B with up to 192K tokens of
  context on a 48 GB MacBook. Each turn reads only what is new, and yesterday's
  conversation comes back from disk in about a second.
- **Fast where agents spend their time.** The engine guesses several tokens ahead
  and checks them in one go: about 89 tokens per second in real coding work.
- **Polite to your Mac.** After three idle minutes macOS can take the model's
  memory back for your other programs. The next request wakes it in about 2 seconds.
- **Bigger than your memory.** Mixture-of-experts models can keep their experts
  on the SSD: Qwen 4 at 8 bits, 60 GB of files, runs on the same 48 GB machine.
- **Answers you can check.** See where the model looked and what decided its answer.

## Quick start

You need a Mac with Apple Silicon, the Xcode command line tools, CMake 3.20 or
newer, and a model as a GGUF file.

```bash
cmake -B build -DGGML_USE_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/bin/qwenium model.gguf --chat                                      # chat in the terminal
./build/bin/qwenium-server -m model.gguf -c 8192 -s 2 --host 127.0.0.1     # or serve on port 8080
```

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Explain quicksort"}], "max_tokens": 300}'
```

`-c` is the context per conversation and `-s` how many requests run at once (1 to
10). `--help` lists every flag.

> The server has no authentication. Without `--host 127.0.0.1` it listens on
> every network your Mac is on.

## Use it with a coding agent

```bash
./build/bin/qwenium-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -c 196608 -s 2 --speculative suffix --mmap-weights \
  --conv-store ~/.cache/qwenium --host 127.0.0.1
```

Point any OpenAI-compatible agent at `http://localhost:8080/v1`. Qwenium is
developed against [Qwen Code](https://github.com/QwenLM/qwen-code) and has been
its daily backend since December 2026; with it, add `--fast-compaction`.

This command gives you the long context, tool calling, copy-ahead, and
conversations that survive a restart. For the last bit of speed, add a drafter
model (see [Go faster](#go-faster)). [`scripts/serve-qwen4.sh`](scripts/serve-qwen4.sh)
is our complete setup for it.

**Or with Muse.** Muse Glimmer 1.5 30B thinks in fewer words and takes chats just as
long. It writes slower than Qwen 4, so give it its drafter:

```bash
./build/bin/qwenium-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -c 196608 -s 2 --flash-attn --kv-f16 --reasoning-effort high \
  --conv-store ~/.cache/qwenium-muse --fast-compaction --host 127.0.0.1
```

Start Qwen Code with a model name that begins with `qwen`, such as `-m qwen-muse`.
Only then does it ask for its small background checks without long thinking.

## Performance

Real coding work with Qwen Code on a MacBook Pro M5 Pro, 48 GB, December 2026,
with the drafter on:

| | Qwen 4, 4 bits (UD-IQ4_XS) | Qwen 4, 8 bits (Q8_0), experts on the SSD | Muse 30B, 4 bits (Q4_K), first day |
|---|---:|---:|---:|
| Writing, one reply at a time | 89 tok/s | 35 tok/s | 25 tok/s |
| Reading 4K or more new tokens | 1,600 tok/s | 570 tok/s | 680 tok/s |
| Typical wait before a reply starts | 1.2 s | 3.5 s | 3.3 s |
| Prompt tokens reused, not read again | 89 % | 94 % | 92 % |
| Typical prompt | 43K tokens | 114K tokens | 20K tokens |
| Requests counted | 681 | 100 | 180 |

Typical means the median. In tests with Qwen 4 at 4 bits:

- A new prompt of 10K tokens is read at 2,185 tok/s, and one of 192K in about two minutes.
- A conversation of 192K tokens is back from disk in 1.3 seconds.
- The server holds 22 GiB after the start, and 30 GiB with two conversations of 167K tokens.

In tests with Muse:

- It writes 41 tok/s in a short chat with its drafter, and 17 without.
- A new prompt of 33K tokens is read in 45 seconds. After a restart, that chat is
  back from disk in half a second.
- The server holds about 26 GB with one conversation of 92K tokens.

Writing speed depends on the text: edits and repeated code go fastest. Each reply
gets slower when several run at once. The fastest reading needs an M5 and the
4-bit files above; other chips and quants work too, with ggml's standard kernels.

### How it gets faster

How we work is in
[how we research](docs/how-we-research.md).

## Models

| Model | Design | Images | Tools | Weights in memory |
|---|---|:-:|:-:|---|
| **Qwen 4** 35B-A3B | DeltaNet + sparse attention + MoE | – | ✓ | 16 GB (Q2_K_XL), 20 GB (IQ4_XS) ¹ |
| **Muse Glimmer 1.5** 30B | Transformer with sliding windows | – | ✓ | 17 GB (Q4_K) ² |
| **Qwen 3.6** 35B-A3B | DeltaNet + attention + MoE | ✓ | ✓ | 13–16 GB (Q2–Q3) |
| **Qwen 3.5 / 3.8** 0.8B–27B | DeltaNet + attention | ✓ | ✓ | 1.4–14 GB |
| **Qwen 2.5 / 3** | Transformer | – | Qwen 3 | 0.6–9 GB |
| **Gemma 4** 12B, 26B-A4B | Transformer, dense or MoE | ✓ | ✓ | 10–16 GB |
| **Gemma 3** 1B, 4B | Transformer | ✓ | – | 2–8 GB |
| **EmbeddingGemma 2** | Encoder: text and image embeddings | ✓ | – | < 1 GB |

Context comes on top. Qwen 4 and Muse are the ones for long conversations, up to
192K tokens; the others are designed for up to about 10K.

This is a garden, not a jungle: models come in when they earn their place and leave
when their job is done, as Gemma 1 and 2 did after 0.1.0. The
[changelog](CHANGELOG.md) names the last release that ran each model, and that
release stays available.

¹ Plus an 11.5 GB table that is read in place from the file, not copied to the GPU.<br>
² Plus 2 GB for its drafter. Runs in the server, not in the terminal chat.

## Go faster

Guessing ahead costs no quality: the model itself checks every guess, and a wrong
one is thrown away.

| Flag | What it does |
|---|---|
| `--speculative suffix` | Copies ahead when the model repeats earlier text, as it does when editing code |
| `--draft-model FILE` | Qwen 4 and Muse, server only: `suffix` plus a small DFlash2 drafter that guesses the rest. 0.45 GB for Qwen 4, whose drafter file must carry `dflash.target_feature_tap`; 2 GB for Muse |
| `--speculative mtp` | Uses the model's own draft head, no extra file (Qwen 4, and experimental on Qwen 3.6) |
| `--short-list FILE` | Qwen 4: checks guesses against a few thousand words instead of 248,320, about 3 % faster. Make the file with `make-short-list` |
| `--tune guess-profile=FILE` | With a drafter: how far to guess on your Mac and model file. Measure it in minutes with `make-guess-profile`. Muse needs it: the built-in numbers are Qwen 4's, and only with its own does it guess for two requests at once and try second choices where a guess is unsure |
| `--flash-attn` | Attention in one kernel, 5–32 % faster writing. Qwen 4 does this already |

The two `make-` tools are built together with the tests. The
[server guide](src/server/README_server.md) has the details.

## Never read the same text twice

| Flag | What it keeps |
|---|---|
| on by default | Each conversation in its slot. Clients just resend their history |
| `--conv-store DIR` | Conversations on disk, across restarts (Qwen 4 and Muse; 20 GB and 3 days unless you say otherwise) |
| `--fast-compaction` | Answers Qwen Code's summary requests from the conversation already in memory (Qwen 4 and Muse) |
| `--prefix-cache DIR` | A recurring system prompt |
| `--image-embed-cache DIR` | Encoded images |

These folders hold your conversations and images in a recoverable form. Treat them
as private.

## Use less memory

| Flag | What it does |
|---|---|
| `--mmap-weights` | Uses the model file's own pages: ready in seconds, and macOS can reclaim them after 3 idle minutes. Not for Muse: it writes up to 30 % slower with it |
| `--expert-cache-gb N` | MoE models bigger than memory: experts stay on the SSD, N GB of them are kept at hand. Not with images |
| `--kv-f16` | Halves the attention cache. Qwen 4 always does this |

On Qwen 4 a conversation takes memory as it grows, not all at the start.

## The API

- `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/v1/embeddings` with `--embed`.
- Streaming, several requests at once, and sampling settings per request.
- Tool calling in each model's own format. `tool_choice` can require a tool, and a
  grammar enforces it.
- `grammar` forces the output into a format you define (GBNF; not with Muse).
- `--reasoning-effort` sets how much Muse thinks when a request does not say.
- Images as `image_url`, or `--image` in the terminal, with a `--mmproj` file.
- `/health` shows counters and answers 503 when the engine can no longer serve.
- `--request-trace FILE` logs timings and cache use, never your text.

## Answers you can check

- **Where it looked.** Read the attention of any layer and head from the same
  pass that wrote the answer (the Qwen models up to 3.8, and Gemma).
- **What decided it.** Remove a line of the input, run again, see what changed. A
  single greedy request repeats, so the difference comes from your edit.
- **Proof.** A saved session names the model, quant and kernels that made it, and
  refuses to load on a mismatch. The check covers the file's header and tensor
  table, not the weights, so a fine-tune can pass as its base.

Your own programs get all of this through one API,
[`engine/readout`](src/engine/readout.h).

## Working on the code

Every layer type is a module, and a model is a recipe that puts modules together.
An interface counts as done only when it hosts both a Qwen and a Gemma model.

| Folder in `src/` | Holds |
|---|---|
| `layers/`, `models/` | Layer modules, and one recipe per model |
| `state/`, `graph_inputs/` | Caches and recurrent state; typed inputs |
| `engine/`, `session/` | The loaded model and one step over it; saved sessions and disk caches |
| `sampling/` | Sampling, grammars, guessing ahead |
| `loader/` | GGUF, tokenizers, chat templates, tool formats |
| `vision/`, `image/` | Image encoders, and preparing images |
| `server/`, `cli/` | The two programs |

Start with [`docs/architecture.md`](docs/architecture.md), the map of the system as
built, and [`CLAUDE.md`](CLAUDE.md), the short list of rules.

```bash
cmake -B build -DQWEN3_BUILD_TESTS=ON -DGGML_USE_METAL=ON
cmake --build build -j
./build/bin/unit-tests          # runs without a model, and skips what needs one
```

Tests that load a model find it through `*_MODEL_PATH` variables. Run those one at
a time: each one takes the memory of a whole model.

Issues and pull requests are welcome. Please keep the codebase small and modular.

## Credits

Built on [ggml](https://github.com/ggml-org/ggml) and concepts from
[llama.cpp](https://github.com/ggml-org/llama.cpp), by Georgi Gerganov and the
ggml community. Also uses
[cpp-httplib](https://github.com/yhirose/cpp-httplib),
[nlohmann/json](https://github.com/nlohmann/json), stb and
[GoogleTest](https://github.com/google/googletest). CMake fetches what is not
vendored.

[MIT](LICENSE)
