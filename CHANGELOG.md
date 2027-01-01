# Changelog

Qwenium hosts a few models, each with a job. Models come in when they earn their
place and leave when their job is done. The last release that ran them stays
available, and is named here.

## Unreleased

- Muse Glimmer 1.5 30B (Meta, dense) comes in: the same next words as llama.cpp,
  and chat with thinking and tool calls through the server. Two kernels of its own
  read 33K tokens in 45 seconds instead of 125 (M5 Pro) and need 3.5 GB less memory
  on the way. With its drafter it writes 41 tokens a second in a short test chat
  instead of 17, and 25 on its first day of real coding work, where the text is harder to
  guess and requests share the GPU. Three of four layers keep only the last 2,048 tokens:
  a 64K chat takes 1 GB instead of 3.3, one of 192K 2.7 instead of 10. The terminal
  chat does not run it.
- `--conv-store` keeps Muse's chats on disk too. A 33K chat is back in half a second
  after a restart, instead of 48 seconds of reading. With it, Muse is not told the date.
- `--fast-compaction` works with Muse: Qwen Code's summary request reads a few hundred
  tokens instead of the whole chat again.
- Forced tool calls and grammars no longer build a tree of the vocabulary per request:
  1.1 GB less with Muse, 1.6 GB with Qwen 4, for each slot that uses one.
- `--reasoning-effort` sets how much Muse thinks when a request does not say. A forced
  tool call with thinking off is answered at once.
- Muse writes about 10 % faster: its 4-bit matrices are written out at the start with their
  scales ready to use. The numbers stay the same, the scales are rounded by less than a
  thousandth. It takes 1.8 GB more memory; `--mmap-weights` keeps the file as it is.
- Muse writes faster again on Macs with an M5: 27 % on the words of two coding tasks (35 to
  44 tokens a second), 15 to 20 % on new text, and each of two chats at once 22 %. A kernel of
  its own checks up to 16 guessed words with one pass over the weights. Measure a new profile
  with `make-guess-profile` to get all of it. The kernel tests itself at every start, and
  ggml's take over if the chip computes differently.
- Where Muse's drafter is unsure it now offers other words for the same place, and one check
  tries them all: about 8 % faster on the words of two coding tasks (39 to 42 tokens a second,
  M5 Pro). Needs a profile from the new `make-guess-profile`, which also counts how often the
  second and third choices are right.
- When two requests write at once, Muse checks guesses for both in one go: each writes about
  38 % faster (14 to 20 tokens a second). It needs a profile from the new `make-guess-profile`.
- Muse sometimes calls a tool by a doubled name (`glob.glob`). The server reads it as `glob`
  when only that exists, and logs it; before, the client refused the call.
- `make-guess-profile` measures any model that checks guesses, not only Qwen 4.
- Qwen4 with its experts on the SSD (`--expert-cache-gb`) reads long prompts 1.7 times as
  fast: 25K tokens in 20 seconds instead of 33 (8-bit file, M5 Pro). It reads 4,096 tokens
  at a time instead of 2,048, for 0.6 GB more memory. The replies stay the same.
- Gemma 1 and Gemma 2 are gone. 0.1.0 is the last release that runs them; a newer
  build refuses their files by name.

## 0.1.0 (2026-12-28)

The first release: nine months of work, from one Qwen model in a terminal to a
daily backend for a coding agent.

**Last release with Gemma 1 and Gemma 2.** They leave after this one. They taught
the engine to host a second model family; what they brought in (sliding windows,
sandwich norms) lives on in Gemma 3 and 4. If you need them, stay on 0.1.0.

### What it runs

- **Qwen 4** 35B-A3B, with up to 192K tokens of context on a 48 GB Mac
- **Qwen 3.5, 3.6, 3.8**, with images and tool calling
- **Qwen 2.5 and 3**
- **Gemma 4** (dense and mixture of experts) and **Gemma 3**, with images
- **Gemma 1 and 2**, text only
- **EmbeddingGemma 2**, for text and images

### What it does

- An OpenAI-compatible server, a terminal chat and a C++ library.
- Guesses several tokens ahead and checks them in one go: by copying earlier
  text, with a small drafter model, or with the model's own draft head.
- Keeps conversations in memory and on disk, so a turn reads only what is new.
- Runs mixture-of-experts models bigger than memory, with the experts on the SSD.
- Gives the model's memory back to macOS after three idle minutes.
- Calls tools in each model's own format, and holds the output to a grammar.
- Shows where the model looked and what decided its answer.

### How fast

Qwen 4 35B-A3B on a MacBook Pro M5 Pro, 48 GB, in real coding work with Qwen Code
and a drafter (medians, December 2026):

| | 4 bits (UD-IQ4_XS) | 8 bits (Q8_0), experts on the SSD |
|---|---:|---:|
| Writing, one reply at a time | 89 tok/s | 35 tok/s |
| Reading 4K or more new tokens | 1,600 tok/s | 570 tok/s |

### Good to know

- Apple Silicon only, and you build it yourself: there are no ready-made programs
  in this release.
- The fastest reading needs an M5 and the 4-bit file above.
- The server has no authentication. Start it with `--host 127.0.0.1` unless your
  network is meant to reach it.
- After a failed GPU command the server cannot go on. `/health` then answers 503;
  restart it.
- Flags and the C++ API may still change between 0.x releases.
