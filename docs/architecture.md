# Qwenium Architecture

This is the **as-built map** of Qwenium: what exists, where it lives, and how a
request flows through it. It is the companion to two other documents:

- [`CLAUDE.md`](../CLAUDE.md) — the *rules* (collaboration invariants, workload
  envelope, ggml constraints). Short, load-bearing, always current.
- [`modular-layer-architecture.md`](modular-layer-architecture.md) — the
  *blueprint* (why the layer-module design was chosen, the refactor phasing).

This document deliberately stays at the map level. Detail that changes often —
exact signatures, line numbers, flag defaults — lives in the code and its
co-located tests; this doc names the file and the concept so you know where to
look. If a section here contradicts the code, the code is right and this doc
has rotted: fix it in the same PR.

---

## 1. What Qwenium is

A C++ inference engine for Qwen- and Gemma-family LLMs, and Meta's Muse Glimmer
(GGUF format, K-quant weights) on Apple Silicon, using [ggml](https://github.com/ggml-org/ggml) as
the tensor library and Metal as the GPU backend. It ships two front ends over
one engine:

- a **CLI** (`qwenium` binary, CMake target `qwenium-cli`): single-user
  chat/completion, with vision,
  grammar-constrained output, speculative decoding, an opt-in persistent
  decode graph (`--persistent-graph`, §5; on by default on Qwen 4), opt-in flash attention
  (`--flash-attn`, §5), a
  selectable KV element type (`--kv-type f32|f16|q8_0|q4_0`, §9), opt-in
  mmap-backed weights (`--mmap-weights`, §5), session snapshots, and text
  embeddings from an embedding model (`--embed`, §6 *Text embeddings*);
- an **HTTP server** (`qwenium-server` binary, CMake target `qwenium-server`;
  `main()` in `src/server/http_server.cpp`, which keeps the generic file name):
  OpenAI-compatible `/v1/completions` and
  `/v1/chat/completions`, serving up to ~10 concurrent requests by batching
  them into one forward pass; opt-in `--persistent-graph` reuses the batched
  decode graph across steps (§5). Started with `--embed` on an embedding model it
  is instead an embeddings server: `/v1/embeddings` only (§6 *Text embeddings*).

**"~10 concurrent" is a slot count, not a throughput promise, and what it buys
is family-dependent (measured 2026-08-30).** Batching B requests into one pass
returns between ~1.6× and ~9.6× the tokens/wall of running them serially,
depending entirely on the recipe:

| recipe | cost of one extra lane, as a fraction of a B=1 step | what batching buys |
|---|---|---|
| `gemma4` dense 12B-it Q8_0 | **0.25** (and only **~0.02** above B=8) | **9.60× at B=32, still flat** |
| `qwen35` 9B Q4_K_M | **0.52** | ceiling **1.91×** |
| `qwen35moe` 35B-A3B Q2_K_XL | **0.63** | ceiling **1.59×** *as currently built* |

*As currently built* is load-bearing: the hybrid figures are set by two pieces
of software, not by the hardware — `DeltaNetLayer::build_decode` builds a full
chain per slot (`src/layers/deltanet.cpp`), and ggml-metal's `MUL_MAT_ID` has
no small-batch kernel and does not reach `mul_mm_id` below `ne21 = 32`, so the
**entire ≤10-slot envelope sits below the MoE batched-kernel threshold**.
A further consequence worth knowing before tuning the server: **8 slots is in
the trough between two ggml-metal kernel regimes** — past the `mul_mv_ext`
small-batch path (B≤8, and B≤5 before its rows-per-threadgroup table halves)
and below the `mul_mm` crossover (`ne11_mm_min = 8`, engaged only *above* 8).
On Gemma 4 both **B=5 and B=16 are materially better than B=8**. Provenance:
[`note-batch-scaling-cross-family.md`](note-batch-scaling-cross-family.md).

> **CORRECTED 2026-08-31 — replication does not support acting on the B=5
> claim.** Replicated on the same Gemma 4-12B-it Q8_0 leg, speedup vs serial:
>
> | B | plain | server-realistic (per-lane logits readback + argmax) |
> |---|---:|---:|
> | 5 | 2.89× | 2.64× |
> | 8 | 2.96× | 2.48× |
> | 16 | 5.16× | 4.54× |
>
> In **plain** mode B=5 is *not* materially better than B=8 — a wash, arguably
> a slight edge to B=8. Under **server-realistic** per-lane work B=8 does drop
> below B=5, so B=8 is a genuine local bad spot there — but B=5 is still not an
> actionable improvement over it, it's just less bad. B=16 robustly beats B=8
> in both modes, and always did, but it sits outside the declared ≤10-slot
> envelope and past the qwen36 DeltaNet node-count abort (§12: confirmed abort
> at B=11). **Net: do not act on slot-count guidance from this paragraph.**
> Full replication, including the structural confirmations behind the
> above-B=8 marginal-cost collapse and the caveat that none of this is
> established for any Qwen or K-quant model:
> [`note-batch-scaling-cross-family.md`](note-batch-scaling-cross-family.md).

The **workload envelope** is load-bearing and explains many "missing" features:
≤10 concurrent slots, ≤10K context, ~12 GB quantized models on unified memory.
KV-cache *memory* is not the constraint in this regime — which is why KV
compression (TurboQuant) and KV eviction (SnapKV) were built, measured, and
then deleted. Decode-time *latency* is the constraint, so the optimization
surface is kernel launches, grammar-step cost, and prefill reuse (caching).

The context ceiling was **raised from 4K to 10K on 2026-08-24**. The old figure
described order-management text prompts and predated any image whose token
count scales with resolution: Gemma 3 vision is always 256 soft tokens and
Gemma 4 is 40–280, but a Qwen-VL-class encoder emits 2K–8K for a document page,
which did not fit. 10K is the smallest ceiling that holds one high-resolution
document plus its prompt and answer. Two consequences worth stating plainly:
KV bytes scale as **ctx × slots**, so this is a 2.4× multiplier on the very
axis the TurboQuant/SnapKV deletion declared non-binding — that rationale now
rests on a measurement taken at 4K and should be re-checked rather than assumed
if a 10-slot host runs tight (`--kv-f16` is the first lever). And the measured
figures elsewhere in this document that name "ctx 4096" (§KV element type) are
historical measurements, not envelope statements; they stay as recorded until
re-measured.

**Receipts are built from engine primitives (2026-07-19; client split
2026-10-03).** Beyond serving answers, the engine exposes its own computation —
*"where it looked, what decided it, and proof it happened"*: **attention**
(materialized decode rows, tappable by name, `kq_soft.<il>`, §12), **determinism**
(byte-reproducible greedy decode with forkable state; see §12 for the one
known exception, repeated prefills inside one process) and **integrity**
(weights-hash, version-gated snapshots, fail-loud replay). Calibrating those rows
into citations, coverage and verdicts is a client's job: the Qemmi-Lens server
(`qemmi-lens-server`, a separate repo since 2026-10-03, §6). The engine's
obligation to such clients is the **client contract** in §11 — read it before
optimizing anything on these paths.

Supported architectures (registered in
[`src/models/model_registry.cpp`](../src/models/model_registry.cpp)):
`qwen2`, `qwen3` (pure transformer), `qwen35` (DeltaNet + attention hybrid —
hosts both the Qwen 3.5 and Qwen 3.8 releases; layer counts and the DeltaNet
V:K head ratio come from metadata, and a trailing NextN/MTP head block is held
out of the decode stack when present),
`qwen35moe` (Qwen 3.6: DeltaNet + attention + MoE hybrid),
`gemma3`, `gemma4` (dense and MoE variants; both with vision),
`qwen4exp` (Qwen4-35B-A3B, 2026-12-05 — see below),
`muse-glimmer` (Muse Glimmer 1.5 30B, 2026-12-29 — see below), and
`gemma-embedding2` (EmbeddingGemma-2, 2026-10-07): the one **encoder** — a
bidirectional pass that produces a text embedding, not tokens; no KV cache, no
decode, no chat (§6, *Text embeddings*). `gemma` and `gemma2` (Gemma 1 and 2)
left after 0.1.0, the last release that runs them (`CHANGELOG.md`).
**Muse Glimmer (`muse-glimmer`, `src/models/muse_glimmer`, 2026-12-29).** A
dense model of 52 equal layers, the first family here that is neither Qwen nor
Gemma. The recipe composes its layer from the shared `norm`, `attention` and
`ffn` modules. What it does in the
recipe: a sigmoid gate on the attention output, taken from the same normed input
as Q, K and V; the norms after each half with their own epsilon (1e-8); a norm
without weight on the embeddings. Three layers in four see the last 2,048 tokens,
every fourth sees everything (`sliding_window_pattern`), and **only the window
layers rotate Q and K**: the others carry no positions. RoPE is in Meta's layout
(neighbouring dims are a pair, ggml's `NORMAL`), not NEOX like every other recipe.
One `build_block` serves prefill and decode. The only shared code that grew is
`ForwardPassBase::build_output_head`: an optional `logit_scale` (1 = off). The window
layers keep their rows in a window memory (`WindowKvCache`, §9). Checked against llama.cpp
6a1e889f7 on the Q4_K file over 6,542 tokens of code: same first word at all 18
places, KL at most 7e-5 (ggml's own kernels). Long prompts are read in chunks of 2,048.

Muse reads with **two kernels of its own**, on where the backend can (asked once, at
load: matrix units; no flag) and off for a pass that reads intermediates:
- *Matrices unpacked once per pass* (`layers/rotated_matrix`, `RotatedRows::OnTheWay`,
  `patches/0020`), from 129 tokens on. The product is Qwen4's (rotated 8-bit whole numbers,
  §5), but nothing is kept twice: copies of a dense 30B would be 28 GB. The rows are
  made from the 4-bit matrix for one product and forgotten, 133 MB of scratch in the
  compute buffer; only their scales stay (13 MB, counted on the GPU at load, 0.2 s).
  `build_ffn_swiglu` takes the three matrices as an optional pointer (`RotatedFfn`).
- *Attention by a rule instead of a mask* (`build_causal_attention`, `patches/0021`),
  with F16 K/V rows and at least 128 of them. 16 query heads share a K/V head and read its
  rows together; causal order and window are counted in the kernel. Prompt chunks have
  no masks then (3.5 GB less at the peak of a 33 K prompt, context 64 K). A single slot
  that writes uses it as well. F32 rows and short histories take masks. Slots that write
  together each attend their own rows, one after the other (`build_slot_attention`): nothing
  is gathered over the slots, whose windows begin at different positions.

**Ready scales** (`engine/ready_scales`, 2026-12-29; `register_ready_scales` in the registry, today Muse
alone). Its 417 Q4_K matrices and its drafter's are written out as **Q4_1 while they load**: the same 4-bit
numbers, but scale and offset of every 32 stand ready as F16 instead of as 6 bits times a shared
factor. With few tokens at once, unpacking those sets the pace, not the memory: a check of 8 tokens 90 -> 80 ms,
4 + 4 for two chats 91 -> 81, the drafter 15.3 -> 14.3. Where the memory sets it, it costs: one token alone 57 -> 64 ms
(a request that may not guess), 1.6 GB more for the model and 0.2 for the drafter. Through the server at temperature 1:
two chats at once +10 %, one alone +14 % (three replies; the same given words in the engine +9 %). Reading is unchanged
(`patches/0022`: the rows also from Q4_1), the load too (about 3 s). Weights 7e-4 apart (rms); over 25 texts of 1,024
tokens the surprise of the true word moves by +0.0002 +- 0.0003. Only on a GPU whose matrix units read prompts from Q4_1;
`--mmap-weights` keeps the file's own bytes and so the old speeds. `Model::set_ready_scales` overrides the registry.

**Checks read the weights once** (`patches/0023`, 2027-01-01; any Q4_1 matrix with a multiple of 128 columns, so after the
ready scales all of Muse's and its drafter's). ggml's kernels read them once for every 3 to 5 tokens, and from 9 tokens on work
on tiles of 32. This one keeps tiles of 16 tokens x 32 rows x 16 weights in registers; the idea is that of MLX's
`affine_qmv_nax`. A check of 8 tokens 79 -> 69 ms, **of 16 tokens 140 -> 76**, so the jump at 9 is gone and longer copies pay;
the same 6,248 words Muse wrote in two of our tasks 34.6 -> 44.0 tok/s, each way with its own profile (M5 Pro, High Power Mode
off); through the server on new text 22.8 -> 26.3 tok/s, two chats at once 15.3 -> 18.6 each. The profile must be measured again (`make-guess-profile`), or the server goes on guessing by the old prices. One token
alone stays with ggml's kernel. The sums are off by 5e-4 (rms); over 23 texts the scores differ by KL 1e-6 and no first word of
2,944 changes, at single sensitive words of agent chats by up to 2e-2. **The kernel counts on where the chip keeps the numbers of
a tile, which Apple leaves open**: the device multiplies whole numbers once at the start and falls back to ggml's kernels if one
sum is off (`has mul_mat few` in the log, `ggml_backend_metal_has_mul_mat_few`). `GGML_METAL_MUL_MAT_FEW_DISABLE=1` in the
environment switches it off. Test: `test_mul_mat_few.cpp`.

Whole numbers round: against ggml's kernels KL 0.0008 to 0.0009, same first word in
99 % (8 K tokens of prose and code, and code behind 14 K), average surprise unchanged within two
standard errors; over the 25 texts +0.0002 +- 0.0003. Single passages move more: word by word behind a prompt read this way
KL 0.001 to 0.024 on four passages, another first word in 13 of 584, no direction in the surprise. Attention alone is off by 1e-7 in KL. M5 Pro, High Power Mode: a cold
prompt of 33 K tokens 263 -> 735 tok/s, a step of 750 tokens in it 3.7 -> 1.3 s, writing there
15 -> 16.5 tok/s. Neither module knows Muse: `causal_attention_supported` takes heads of 128
(Qwen3-32B's 64/8 fit, Gemma's heads of 256 do not), OnTheWay any Q4_K or Q4_1 matrix with a
multiple of 512 columns.

Muse writes with **guesses** (`--draft-model`, §5: copy speculation and a DFlash2 drafter,
the rule that chooses between them is Qwen4's). A check is a prompt pass that scores every
position (`verify_tokens`, at most 16 tokens, as many as the kernel of `0023` takes at once), the
commit moves the K/V position back to the last right word; there is no other state, and any other
pass on that slot before the commit is refused. No short list, no kept graphs. **Two slots share one
check** (`verify_batch`, 2026-12-29): a decode pass whose slots bring several tokens each, 16 in all;
every slot attends its own rows, so there is nothing to stage, and the commit moves two positions.
The drafter reads the **layer inputs** of layers 2, 14, 26, 38 and 50 (`IFeatureTaps`,
`LayerInput`). Its prices are not Qwen4's: give the server a profile (`--tune guess-profile`, made
by `make-guess-profile`; without one it says at the start that the built-in prices are for another
model). M5 Pro, High Power Mode: a plain step 57 ms, a check of 8 tokens 90, of 16 tokens 144, the
drafter 15.3. On words Muse wrote in two of our own agent tasks: 7 guesses every round 33.0 tok/s,
the rule with copying 37.8; plain 17. Through the server 41 tok/s in a short chat and 48 at 35 K
tokens; greedy replies the same with and without guesses (823 tokens). The drafter's guesses
match llama.cpp's: the same number right in 159 of 161 rounds.

**Second options** (2027-01-01; `sampling/guess_tree.h`, `patches/0024`). Where the drafter is unsure, a check holds
two to four of its words for the same place instead of guesses further ahead: the guesses most likely to be reached and right,
best first, 7 at most, so the chooser cuts them like a row (§5). On when the guess profile has `option_odds` and the slot holds
128 rows or more (`can_verify_branches`); a copied draft stays a row. Each token sees the rows before the check, itself and the
guesses it follows (16 bits a token in `causal_attn`, no mask); two options have the same position for RoPE and the window but
rows of their own. `VerifyRequest::parent` says which token follows which, `commit_paths` which ones stay: their rows are copied
side by side in both K/V tables and in the feature ring, 0.06 ms. Two slots in one check may both have them. The step loop goes on
along the branch the request's own sampler draws, so the output distribution is that of plain decode. The same 6,791 words of two
of our tasks: **39.2 -> 42.2 tok/s**, 3.70 -> 4.04 words a round, each task with odds learned on the other (M5 Pro, High Power Mode
off). 11 guesses bring no more: on a warm machine the tokens of a check from the ninth on cost three times as much. Through
the server on new text: one chat 27.9 -> 29.9 tok/s, one of 17 K tokens 33.7 -> 36.8, two at once 18.9 -> 19.3 each (one run each);
greedy replies the same.

Its **chat and tool format** (`loader/tool_format`, dialect `atem`) is unlike the
others: a reply is several messages, each with a recipient — `to=self` is
reasoning, `to=commentary` and `to=user` are content, any other name is a tool
call — with tools and without. So the server renders and parses every Muse chat
through the format (`ToolFormat::plain_chats`), a chat without tools as one that
declares none. Text is kept as the model wrote it, untrimmed, so the next turn's
history matches what is already read. The prompt states a date: the day the
**server started** (`ToolChat::current_date`), because at midnight today's date
would make every open conversation be read again from its first token. With
`--conv-store` the date line stays out (`IRouteModel::dates_prompts`): it stands at the top,
and no chat on disk would be found again after a restart on another day. A free reply
always thinks: `enable_thinking: false` is served as the lowest effort. A forced tool call
with thinking off starts at the call's header (`MuseToolFormat::grammar`, no gate): Qwen
Code's safety check of a command allows 256 tokens, and thinking first took up to all of
them. On 26 made-up commands in its real prompt all were judged right, with 46 tokens each
(lowest effort: all right too, 63 to 206 tokens). A request that says nothing about thinking
gets `--reasoning-effort`, else the template's own level, xhigh (`IRouteModel::default_reasoning_effort`;
refused for models whose chats do not all take a level). Qwen Code says something only for
model names that begin with `qwen`.
A client `grammar` is refused. The terminal chat refuses the model
(`ChatTemplate::appends_turns`): it appends turns, and every Muse render starts
with its own system turn. Checkpoints, forks and the conversation store (§6) work as on
Qwen4, fast compaction too. Not there: `--prefix-cache` and session files, whose one-slot
format knows no window (`snapshot_kv_cache` is not offered, so they are refused by name).

**Qwen4 (`qwen4exp`, `src/models/qwen4`).** The Qwen 3.6 blocks — DeltaNet
(with a sigmoid output gate, `DeltaNetOutGate::Sigmoid`), gated attention,
routed MoE — run through `qwen35_family`'s mixer/FFN builders, but the
recipe owns a different residual: **hyper-connections** (`layers/hyper_connection`,
4 parallel streams; a learned low-rank mixer replaces every norm, a learned
scatter every residual add, and the last mixer is the output norm), plus an
**n-gram hash embedding** at layer 1 (`layers/ngram_embedding` +
`graph_inputs/ngram_rows_input`: 16 rows per token of an 11.5 GB table that is
**host-mapped**, §5, and a dilated conv whose 9-token history is a per-slot
conv row). The full layers are **QSA sparse attention** (`layers/qsa`,
2026-12-06): a lightning indexer scores blocks of 4 KV rows, each query keeps
the top 512 blocks (2048 tokens) plus its own partial block, and
`ggml_flash_attn_ext_rows` attends exactly those rows of an **F16** KV cache. A
prompt chunk of 32 tokens or more reads them with `ggml_qsa_attn` instead
(**shared reading**, 2026-12-24, below and §10), and one of 256 tokens or more
runs its routed experts as one `ggml_moe_swiglu` (**one visit per expert**,
2026-12-24, below and §10). A chunk of 32 tokens or more also mixes its streams
with one `ggml_hc_mix` per mixer and carries them as **F16** from the n-gram layer on
(**one-trip streams**, 2026-12-24, below and §10), and one of 128 tokens or more
multiplies the input projections of its layers and the shared expert in **8-bit whole
numbers** (`layers/rotated_matrix`, 2026-12-24, below and §10).
The indexer cache is a second `simple_kv_cache`, **F16** and **K-only** (`n_embd_v` = 0,
2026-12-25): one row per token holds its raw key, and a block's last row the block's
pooled key, written over that token's raw key. A raw key is only read to complete its own
block, and the block's last token always arrives in the step that does so; the rows in
front of a cut keep their raw keys, so a rewind, a fork or a restore into a complete block
needs nothing more (`test_qsa`, `ARewindIntoACompleteBlockLeavesNoTrace`). Until then the
two kinds had a table each, 640 instead of 320 MB per 128 K slot, three quarters of the
second never written. Per-step block tables come from
`graph_inputs/qsa_plan_input`. **One slot's pooled keys are scored where they lie**
(2026-12-26): they are every fourth row of the table, so the indexer gets a view of it
(`QsaStepPlan::pool_first`) instead of a copy of all of them (§10). A step of several slots,
and spare blocks that would reach past the table's end, still name their rows
(`qsa_pool_rep`) and gather them. A graph that is run again refuses a step whose keys lie
elsewhere than it reads them. `ggml_get_rows` returns F32 whatever the source
type, and the indexer's kernel turns its keys into half precision either way, so the pooling
sees F32 as before and only blocks with nearly equal scores can change places; rows written while the cache was F32 are
never read as F16, because the caches' `path_tag()` — indexer included — is part
of `CompatHeader::build_path_tag`, which names the conversation store's
namespace (§6); a K-only cache has a tag of its own, so the rows of the two tables
are not read as today's either. Against F32 on the real model (UD-IQ4_XS, M5 Pro, one program,
public text): the text's negative log-likelihood moves by +0.0028 ± 0.0037 per
token after 8 K, −0.0053 ± 0.0039 after 27 K and +0.0068 ± 0.0048 after 60 K, KL
0.014–0.015, as large as a change of rounding (§10); same speed; half the
memory (local: `~/qwenium-traces/indexer-f16`).
Context up to **192 K per slot** (`kMaxContext`; 128 K until 2026-12-25, below). Its decode step is cut to fewer kernel
dispatches (2026-12-11, §10): the DeltaNet layer writes its state as a fusable
view (every DeltaNet recipe), the recipe passes the merged projection tensors
its GGUF stores (`DeltaNetShape`), and `qsa` builds its selection mask with the
fewest ops. Verified on UD-Q2_K_XL (M5 Pro) against
llama.cpp b13015: greedy text identical at 1.8 K, 7.5 K and 15 K tokens; at
3.6 K, 33 K, 64 K and 124 K the answers agree and the texts split only at
measured near-ties (e.g. 0.404 vs 0.401) — at 33 K and 124 K the top-5
next-token sets are the same with the same leader; tokenizer identical over
124,194 tokens; needle retrieval exact at 25 % and 75 % depth of 124 K;
3 concurrent server slots = solo. Prefill ~850 tok/s at 124 K (llama.cpp ~900),
decode 38–48 tok/s (llama.cpp 64), peak footprint 27 GB at 124 K. `--persistent-graph` reuses its decode graph at exact width (bit-identical, +4–5 % on one stream; §5, §10).

**192 K per slot (2026-12-25).** The ceiling is memory and one kernel: the reading
attention (`patches/0013`) marks a slot's rows in threadgroup memory, a bit a row, 24 of
32 KB at 192 K, and `supports_op` refuses it just below 256 K. Measured (M5 Pro 48 GB, AC,
UD-IQ4_XS, DFlash2, `-c 196608 -s 2 --mmap-weights`, public text): a cold prompt of
192,254 tokens is read in 122 s (1,572 tok/s), written after at 35 ms a round; from the
conversation store the same slot is back in 1.3 s (7.6 GB). The server holds 22.8 GiB after
the start and 30.4 at most with two conversations of 167 K; swap did not grow. Facts hidden
at 2, 27 and 98 % of 166,762 tokens: 3 of 3 with thinking on. Without thinking the model
takes such a question for a prompt injection, at 53 K and 107 K too. The K/V tag carries
the context size, so conversations saved under another `-c` are read again. Local data:
`~/qwenium-traces/ctx192`.

**Chunked prefill (2026-12-06, E2).** `ForwardPassBase::run_prefill` splits a
prompt longer than one chunk (`prefill_chunk()`: `kPrefillChunk` = 2048, and 4096 on
Qwen4 with streamed experts, below) into head-less `feed_tokens` chunks
plus a final chunk with the head, for recipes that opt in
(`supports_chunked_prefill`; Qwen4, the `qwen35` recipe since 2026-12-07, and
`qwen35moe` / Qwen 3.6 35B since 2026-12-08). Prompts within one chunk take the
single-graph path, and recipes that do not opt in are untouched (every Gemma).
Right before a chunk with another one behind it, both loops (and the server's
interleaved job, across its checkpoint saves) call the virtual
`announce_next_chunk(tokens, slot, pos)`: a hint about the tokens the slot reads
next, a no-op by default, overridden only by Qwen4 (n-gram table page-in). It
never changes a result and nothing may rely on it.
A caller that needs every position from one graph — hidden-state or routing
capture, all-position logits, armed attention taps — is not chunked by
`run_prefill`. An image span must not straddle a boundary: `qwen35` and
`qwen35moe` opt out while embeddings are armed, so the multimodal
orchestrator's image batch stays one graph and the text around it chunks. The
Qwen 3.6 MTP head takes no part: `mtp_draft` runs its own one-token graph, and
a session with the MTP hidden output armed still chunks its prompt (that
prefill takes no `hidden_out`). `qwen35` and `qwen35moe` also build **one**
attention mask per prefill graph, shared by the attention layers
(`build_gated_attention`'s `shared_mask`):
masks are graph leafs, all live at once, so a mask per layer cost
4 bytes × layers × rows × batch — 33 bytes × n² on a cold 8-attention-layer
Qwen 3.8-9B, past 48 GB near 30 K tokens. Measured after (M5 Pro, flash,
`-c 131072 -s 2 --kv-f16`): peak over idle +1.4 GB at 24 K, +8.4 GB at 64 K,
+8.5 GB at 124 K. It levels off, but the step above 24 K is larger than the
mask accounts for (6 bytes × rows × 2048) and is not yet explained (these are
Qwen 3.8-9B numbers; the 35B has not been measured). Without
flash the materialized KQ matrix also grows with rows (heads × 4 × rows ×
2048), so long contexts want `--flash-attn`. `feed_tokens` chunks the same
way, and the server's text prefill goes through `run_prefill` (until
2026-12-06 it built its own single graph, so a 60 K Qwen4 request aborted on
the graph's node budget). Inside a QSA layer a chunk's attention is one
`ggml_qsa_attn` (`patches/0013`): the 8 query heads of a K/V head and 4
neighbouring tokens make one tile of the GPU's matrix units and read their rows
together, straight from the cache, so the row lists, their masks and the
per-128-query calls below are not built. `Qwen4ForwardPass` asks the Metal
backend once, at load, whether it can run the op (`qsa_shared_reading_supported`;
the `[qwen4]` start line then says "shared reading"). One list per token stays the
way for everything else: chunks under 32 tokens, decode steps, verify passes and
kept check graphs, the MTP head, GPUs without matrix units (before the M5),
`--kv-type q8_0`, CPU-only runs. There a long chunk runs 128 queries at a time:
Metal's row-list kernel gathers each query's K/V rows into scratch (~4.7 MB per
query here). The **routed experts** of a chunk of 256 tokens or more are one
`ggml_moe_swiglu` (`patches/0014`, `MoELayer::Hparams::one_visit`): the (token,
expert) pairs are sorted by expert once, an expert is opened once per 128 of its
tokens for gate and up together, the way back follows in the same order, and the
weighted outputs are added up at the end. `Qwen4ForwardPass` asks once, at load,
whether the Metal backend can run it for every trunk layer
(`moe_one_visit_supported`: matrix units, IQ4_XS gate and up, Q4_K down; the start
line then says "one-visit experts"). Three `ggml_mul_mat_id` stay the way for
everything else: shorter chunks, decode steps, verify passes and kept check graphs,
the MTP head, other quants, expert banks (`MoELayer` refuses the combination), passes
that read intermediates (the op has no `moe_exp_*` tensors), and every other recipe.
Each of the 80 **stream mixers** of a chunk of 32 tokens or more is one `ggml_hc_mix`
(`patches/0015`, `build_hc_mix(..., one_trip)`): it reads the four streams where they
lie and writes neither the normed streams nor the gates, each as large as the streams.
The n-gram layer still adds to F32 streams; right after it the recipe casts them to F16,
and `build_hc_combine` keeps that type (`ggml_dsv4_hc_post` with an F16 residual). The
feature ring of the MTP head and the final mixer get F32 back. Asked once, at load
(`hc_one_trip_supported`: matrix units, 4 streams, Q8_0 `down_inject`, Q6_K `up`; the
start line then says "one-trip streams"). The separate steps on F32 streams stay the way
for everything else, as with the experts; expert banks do not matter here.
The **input projections** of a chunk of 128 tokens or more (DeltaNet qkv and Z gate, QSA q,
k and v) and its shared expert run as `ggml_mul_mat_rot` (`patches/0018`,
`layers/rotated_matrix`): W·x = (W·H)·(H·x) with the Hadamard matrix H, both sides rounded
to 8 bits. `RotatedMatrices` holds W·H as a **second copy of those weights** (I8, 1.07 GB,
made from the loaded tensors in ~0.4 s when the recipe is constructed); matrices of the same
x are stacked, so x is rotated once per layer half. The layer modules take the copies as
optional pointers (`DeltaNetShape::qkvz_rotated`, `QsaAttnWeights::qkv_rotated`, two trailing
arguments of `MoELayer`, handed through `Qwen35LayerCommon::rotated`), null for every other
recipe. **The output projections are left out on purpose**: `ssm_out` and `attn_output` come
out 4 to 7 % off that way. Asked once, at load (`rotated_matrix_supported`: matrix units,
512 or 2,048 columns; the start line then says "whole-number matrices"); no copies when the
experts are streamed, because memory is short then. Everything else keeps the file's
matrices: shorter chunks, decode steps, verify passes and kept check graphs, the MTP head,
passes that read intermediates.

**Gemma 4 global-layer RoPE (2026-12-08).** Gemma 4's global layers use
proportional RoPE: the full 512-dim head, with `rope_freqs.weight` (one tensor
for all global layers, required by `validate_gemma4_inventory`) as ggml's RoPE
frequency factors — 1 for the first 64 pairs, 1e30 (unrotated) for the other
192. The recipe used to rotate every pair, which left short prompts readable
but broke long-range attention past ~2 K tokens (the model called a clean
document "corrupted" at 3.2 K and answered nothing at 6.6 K). Now the answers
match llama.cpp's at 1.9 K–6.6 K, flash on and off (12B-it Q8_0, M5 Pro).
`gemma_embedding2`'s GGUF carries no `rope_freqs` and is unchanged; whether its
512-dim global heads need the same factors is unchecked.

**Gemma prefill masks (2026-12-08).** `gemma3` and `gemma4` build one prefill mask
per distinct sliding window, not one per layer
(`ForwardPassBase::build_prefill_layer_masks`, handed to `build_attention` /
`build_transformer_layer` as the optional `shared_mask`): two
(global + local), each cast to F16 once under flash. The
image bidi span is the same on every layer of a graph, so it adds no mask.
Same mask values: prefill logits are byte-identical to the per-layer build
(3.5 K tokens, all four families, materialized and flash). Gemma still prefills
in one graph. Measured on `gemma4` dense 12B-it Q8_0 (M5 Pro, CLI): peak
footprint at 4 K tokens (`-c 4096`) 20.6 → 17.8 GB; 8 K (`-c 8192`) 21.4 GB.

Gemma is not a courtesy port — it is the designated **cross-family forcing
function**: every forward-pass interface must be proven against at least one
Qwen and one Gemma recipe before it counts as done.

---

## 2. Bird's-eye view

```
                       ┌──────────────────────────────────────────────┐
                       │                 front ends                   │
                       │  src/cli/ (chat, complete, session_mode)     │
                       │  src/server/ (routes → inference_server)     │
                       └──────────────┬───────────────────────────────┘
                                      │ callbacks: prefill / batched_decode /
                                      │ clear_slot / tokenize / ... (slot_id + tokens)
                       ┌──────────────▼───────────────────────────────┐
                       │              engine core                     │
                       │  src/engine/model.{h,cpp} — owns weights,    │
                       │    backend, scheduler, the forward pass      │
                       │  src/engine/decode_plan / decode_step        │
                       │  src/engine/multimodal_prefill               │
                       │  src/engine/readout (client read-back step)  │
                       └──────┬───────────────┬───────────────────────┘
                              │               │
              ┌───────────────▼──┐   ┌────────▼─────────────────────┐
              │ recipes           │   │ decode-time algorithms       │
              │ src/models/       │   │ src/sampling/                │
              │ qwen3/35/36,      │   │ samplers, GBNF grammar +     │
              │ gemma3/4          │   │ token-trie, speculative (PLD)│
              └──────┬────────────┘   └──────────────────────────────┘
                     │ composes
              ┌──────▼────────────┐   ┌──────────────────────────────┐
              │ layer modules      │   │ typed graph inputs           │
              │ src/layers/        │   │ src/graph_inputs/            │
              │ attention, ffn,    │   │ tokens, positions, attn mask,│
              │ moe, deltanet,     │   │ sparse head, image embeds    │
              │ norm, ple, block   │   └──────────────────────────────┘
              └──────┬────────────┘
                     │ reads/writes
              ┌──────▼────────────────────────────────────────────────┐
              │ state: src/state/                                     │
              │ KV cache (append) ≠ recurrent state (overwrite)       │
              └───────────────────────────────────────────────────────┘

  side pipelines:  src/vision/  (image → soft tokens, joins at one seam)
                   src/session/ (portable snapshots, warm-KV caches:
                                format + slot_snapshot/prefix_library/
                                conv_store/image-embedding caches)
  foundation:      ggml (pinned, patched via patches/), Metal + CPU backends
```

A **model is a recipe**: a file in `src/models/` that owns the residual stream
and composes layer modules in order. Layer modules are graph-building
functions — they append nodes to a shared `ggml_cgraph`, they don't execute
anything. Family differences are parameters at the same call site (sliding
window, softcap, GEGLU-vs-SwiGLU, partial RoPE), not forked module copies. A
genuinely different signal flow (per-layer embeddings, DeltaNet) gets its own
module. That parameterize-vs-split judgment is made case by case and flagged
explicitly when it comes up — both "model zoo of near-identical modules" and
"one fat function of orthogonal knobs" are failure modes.

---

## 3. The ggml foundation (read this before touching any graph code)

ggml is **lazy and two-phase**. Phase one builds a graph: every `ggml_*` call
creates a *node* describing an operation; nothing computes. Phase two hands the
graph to a `ggml_backend_sched`, which allocates scratch memory, assigns each
node to Metal or CPU, and runs it. A `ggml_tensor*` is a plan node, not a
buffer of numbers.

Rules that follow from this (violations are the classic bug sources):

- **One context, one graph.** All layer modules build into the same
  `ggml_context`/`ggml_cgraph` per forward pass. Prefill and decode use
  *separate* graphs so the allocator sees one consistent shape each time.
- **Views are free; `ggml_cont` is not.** Reshape/permute/view just relabel
  strides. `ggml_cont`/`ggml_cpy` materialize data and *pin scratch memory* —
  only call them when an op genuinely requires contiguous input.
- **Side-effect nodes need explicit roots.** KV-cache writes (`ggml_cpy` into a
  view of the cache) feed nothing downstream; register them with
  `ggml_build_forward_expand` or the allocator prunes them.
- **The scheduler's CPU fallback is silent.** If Metal's `supports_op` table
  rejects a node (wrong type, non-contiguous, custom op), that node quietly
  runs on CPU, splitting the graph. This is why `ggml_custom_op` is banned
  (Metal has no case for it at all) and why a stray BF16 tensor can silently
  cost an order of magnitude (see the vision im2col story, §7).
- **Quantized matmul is transparent.** `ggml_mul_mat` accepts a quantized
  weight and dequantizes inside the kernel; there is no dequantize node.
- **A scheduler can be stopped between nodes, and ggml hides a failure there
  (2026-12-20).** `ggml_backend_sched_set_eval_callback` makes the scheduler
  compute up to a node it asks about, synchronise, and call back; the CPU may
  then read and write that node's data in place (compute buffers on Metal are
  shared memory). Stopping at every layer changes no bit (measured). A callback
  that returns `false` ends the nodes of that split, and the compute still
  reports `GGML_STATUS_SUCCESS`; nothing may throw through ggml. `ExpertStore`
  is the only user (expert streaming below, §5): it never returns `false`, it
  latches the error and `require_compute_success` throws it.

ggml itself is pinned to a fixed revision and extended via **build-time
patches** ([`patches/`](../patches/), applied idempotently by `apply-all.sh`):
fused DeltaNet kernels, each landed as a CPU + Metal pair so they can be
differentially tested against each other, and one backend change: `0001` is a
sentinel, `0002`/`0003` add `deltanet_post_state` (CPU, Metal), `0004`/`0005`
add `deltanet_pre_state` (CPU, Metal), `0006` caches ggml-metal's graph reorder
(§10), `0007`/`0008` add `deltanet_gates` and the sigmoid form of
`deltanet_post_state` (CPU, Metal; Qwen4, §10), `0009` adds a per-backend
**node hook** to ggml-metal (below, and the expert streaming stop, §5), `0010`
adds two Metal kernel variants for expert matrices, `0011` opens an expert
that several rows picked only once (both §10; no new op), `0012` makes the
Metal top-k write its picks in column order (§5, kept check graphs) and `0013`
adds `qsa_attn`, the attention of a prompt chunk whose tokens read their rows
together, `0014` `moe_swiglu`, the routed experts of a prompt chunk in one
visit per expert, `0015` `hc_mix`, a hyper-connection mixer in one op, with F16
streams in `dsv4_hc_post` (all three CPU, Metal; Qwen4, §10), `0016` lets
`moe_swiglu` add up in F16 on Metal, `0017` runs `GATED_DELTA_NET` in blocks of
tokens on Metal for long passes of every DeltaNet recipe (both no new op, §10),
`0018` adds `mul_mat_rot`, a matrix product in rotated 8-bit whole numbers (CPU, Metal;
used by Qwen4, §10), and `0019` `mul_mat_rows`, a product with listed rows of a matrix,
every token with rows of its own (CPU, Metal for Q6_K; the short list, §5), `0020`
lets `mul_mat_rot` rotate in blocks and adds `rot_rows`, its rows made from the matrix for
one product (CPU, Metal for Q4_K and, with `0022`, Q4_1), and `0021` adds `causal_attn`, attention by a rule instead of
a mask for heads that share their K/V rows (CPU, Metal; both Muse, §1), and `0023` multiplies a
Q4_1 matrix by 2 to 16 tokens with one visit to the weights (Metal with matrix units, no new op; Muse, §1), and `0024`
lets tokens of a `causal_attn` pass be alternatives that do not see each other (CPU, Metal; Muse's second options, §1).
Patch-not-fork was a
deliberate call: reproducible builds, no merge treadmill, upstream optional.

**Pinned at `b13175`** (`757b728aa`, bumped 2026-12-12 from `b12541`; upstream
has no tag for that build number, so `GIT_TAG` is the full SHA;
`~/qwenium-traces/ggml-bump-b13175.md`, local). The five patches of that time (`0001`–`0005`) were re-ported
with their added lines unchanged except the `GGML_OP_COUNT` asserts. DeltaNet
calls `ggml_gated_delta_net_ext` with upstream's pending-token replay off (the
old `ggml_gated_delta_net` is deprecated). The bump is **not bit-identical for
any DeltaNet recipe**: upstream's Metal softplus, which forms the recurrence's
decay gate, changed from `log(1 + exp(x))` to `log1p(precise::exp(x))`.
Non-DeltaNet recipes are not byte-identical either (decode moves ~1e-5). The
whole bump is **token-stable + logits-close** against `b12541`, not
byte-identical, accepted on the user's call (2026-12-12), together with the
slower Qwen4 decode below. Upstream's "internal ops" are not used.
Old-vs-new gate (M5 Pro, teacher-forced, one token per step unless said):
Qwen3.5-0.8B, Qwen 3.6-35B-A3B and Gemma 4 (12B, 26B-A4B) agree on the top
token at all 768 positions, max |logit diff| 2e-5 to 8e-3; 40 greedy decode
steps agree on the top token on every recipe tested, Qwen4 included.
Qwen3-1.7B and gemma-3-1b are byte-identical on 2048 multi-row positions, but
their decode steps are not (max 8e-6). Qwen4's greedy CLI text is identical at
~1 K tokens and splits at generated token 50 at ~24 K. **Multi-row prefill is
looser on both pins**: a 256-token chunk disagrees with the same build's
one-token results by up to ~19 logits on Gemma 4 26B and ~4 on Qwen 3.6, so
old-vs-new on chunked logits is just as far apart; that is the batch-shape
fork (§11), not the bump. Two identical prefills in one process can also differ
by ~1e-5 on both pins (§12).
Qwen4 A/B (M5 Pro): cold prefill flat; decode 1–2 % slower (56.1 → 55.5 tok/s
at 1 K, 52.2 → 51.3 at 31 K; equal with `--persistent-graph` at 1 K), cause not
established.

---

## 4. Codemap

Every directory in `src/` is concept-named; each module's unit test lives at
`tests/unit/test_<module>.cpp`, always.

| Directory | Concept | Key files |
|---|---|---|
| `src/layers/` | Layer modules — graph-building ML primitives | `attention` (GQA, QK-norm, RoPE/p-RoPE — p-RoPE takes optional frequency factors, softcap, sliding-window mask; `build_causal_attention`: the window as a rule, no mask), `ffn` (SwiGLU/GEGLU; SwiGLU optionally in whole numbers), `rotated_matrix` (products in rotated whole numbers, rows kept or made on the way), `moe` (top-k routing, 3× `mul_mat_id` or, for a prompt chunk on request, one `moe_swiglu`; shared expert), `deltanet` (gated delta rule; the state write-back is the plain view the backend fuses into `GATED_DELTA_NET`, for every recipe; `DeltaNetShape` carries the merged qkv+z and beta+alpha tensors when the GGUF stores them merged — Qwen4 only — for one matmul each on one-token passes), `norm` (RMSNorm; Gemma too, its GGUFs store the weight as 1 + w), `ple` (per-layer embeddings: the once-per-pass per-layer inputs and the post-FFN gated injection — the real Gemma 4-family flow, first hosted by `gemma_embedding2`; rewritten 2026-10-07, the earlier block-entry `build_ple` matched no real model), `transformer_block` (standard block assembly), `hyper_connection` (Qwen4's 4-stream residual: the gated low-rank mixer before a block and the 2·sigmoid scatter after it, on ggml's fused `dsv4_hc_pre_gated`/`dsv4_hc_post`; for a prompt chunk on request one `hc_mix` on F16 streams), `qsa` (Qwen4's sparse attention: gated-attention prologue, KV + indexer-cache writes by absolute row, block pooling, lightning-indexer top-k selection; `qsa_attn` for a prompt chunk, where the backend has it, else `flash_attn_ext_rows` in 128-query chunks; `write_weights`: the attention weights as `kq_soft.<il>`, computed beside it when a client taps the layer), `short_list_head` (the output matrix for a few thousand words that a small copy of it picks; §5), `rotated_matrix` (matrices kept a second time as rotated 8-bit whole numbers for `mul_mat_rot`; owns the copies, knows no model; `deltanet`, `qsa` and `moe` take them as optional pointers — Qwen4's prompt chunks only, §10), `expert_banks` (the interface `IExpertBanks` — the one thing the MoE builders know of expert streaming: which tensor stands in for a layer's expert weights in a pass; implemented by `engine/expert_store`, `layers/` does not depend on `engine/`; `moe` adds `moe_build_slot_idx` / `moe_expert_operand`, §5), `ngram_embedding` (Qwen4's n-gram table gather + key/query gate + dilated depthwise conv into the residual — not Gemma's `ple`; the conv history is passed in and returned); `deltanet` takes a `DeltaNetOutGate` (Silu / Sigmoid for Qwen4) and `DeltaNetShape::fused_gates` (Qwen4: the decay and beta gates, and the sigmoid output gate with its norm, as one patched op each — same bits as the plain chain; off when the pass reads intermediates, §10) |
| `src/models/` | Recipes + registry | one file per family (`qwen3`, `qwen35`, `qwen36`, `qwen4`, `gemma3`, `gemma4`, `muse_glimmer`, and the encoder `gemma_embedding2`), `i_embedding_output` (the embedding capability: build per-token vectors, report the pooling — §6), `i_feature_taps` (the capability a drafter needs: write chosen layers' hidden features per position; Qwen4 only) + `i_mtp_head` (Qwen4's own MTP head as a drafter: a stateful seam beside `i_mtp_draftable`, §5) + `mtp_head_drafter` (its logits → a guess, match or drawn) + `draft_guess` (the guess type both drafters return) + `dflash2_drafter` (the DFlash2 drafter GGUF: load and refuse, project features to its K/V, one 8-row block pass, selector walk; never a target, not in the registry, §5), `model_registry` (GGUF arch string → factory + tensor-inventory validator), `forward_pass_base` (the recipe interface plus the graph scaffolding recipes share: embed, output head, the Seam B image splice, decode masks and Gemma's per-window prefill masks — each of which builds nodes *and* declares the typed input they consume; per-step arming lives here too. Context and run-time policy were extracted out to `graph_arena` / `decode_policy`), `i_image_embeddable` (Seam B, §7 — implemented by `gemma3`, `gemma4`, `qwen36`, `qwen35`, and the encoder `gemma_embedding2`), `graph_arena` (the per-pass ggml context + metadata buffer, held not inherited; counts its resets as a `generation()`), `decode_shape_key` (the recipe-supplied persistent-decode shape key, a plain integer list, §5), `kept_graphs` (a few finished graphs, each with its own arena, inputs and scheduler, run again by shape key; Qwen4's one-slot verify passes, §5), `i_short_list` (the capability of a check to score a short list of words; Qwen4 only, §5) + `short_list_file` (the small copy of the output matrix from its own GGUF, refused with any other matrix), `decode_policy` (the pass's run-time policy as one value; its defaults are the byte-reproducible path), `qwen35_family` (what the two Qwen 3.5-family hybrids share: typed-input declarations and the layer body, with the FFN as a parameter. Since 2026-12-05 (D1) its two blocks are public on their own, without the residual wiring — `build_qwen35_mixer_{prefill,decode}` (DeltaNet or gated attention) and `build_qwen35_ffn` — so a recipe that wires the residual differently, Qwen4's hyper-connections, runs the same blocks; the plain layer calls them in the same node order, gated byte-identical on Qwen 3.5-0.8B, Qwen 3.6 35B-A3B and gemma-3-1b), `i_mtp_draftable` (MTP/NextN draft capability — qwen36 only; see §5; qwen35 binds NextN weights when the GGUF carries a head, e.g. Qwen 3.8, but does not yet draft from it) |
| `src/graph_inputs/` | Typed graph inputs — named tensors a recipe declares and a setter fills at run time | `tokens`, `positions`, `replay_rows` (the words a kept check replays first, §5), `feature_tap_rows` (where a step's rows go in the feature ring), `mrope_positions` (4 components/token, component-major — Qwen 3.5 family), `attn_mask` (causal/sliding/bidi-span), `bidirectional_mask` (an encoder's: open, or a band |q − k| ≤ radius), `sparse_head`, `output_ids`, `image_embeddings`, `gather_indices`, `qsa_plan` (Qwen4: the per-step QSA block tables — absolute rows, blocks to pool, visible-block mask, tail rows; row lists padded to 256; the tail mask is F32. Prefill carries its plan; decode **recomputes** it from the step on every `set_input`, which is what lets a retained decode graph be refilled. `make_qsa_plan_shape` gives the plan's sizes alone — the persistent graph's key. `spare_step` gives a plan room to grow, masked, same bits — the kept check graphs, §5), `ngram_rows` (Qwen4: records the step's tokens at their KV rows in a per-slot `NgramHistory`, then hashes each token with its two predecessors into 16 table rows — llama.cpp's rule; `plan_ngram_rows` gives the same rows without recording, for a caller that knows the tokens before the graph is built), `ngram_row_prefetch` (a pool of 16 threads that touches the pages of those rows in the host-mapped table, so a cold table's faults overlap instead of stalling the 4-thread CPU gather one after another; read-only, the gather reads the same bytes; it times its own touches and stands down while the table is warm — two jobs under 8 µs a row, then 15 offers skipped and one probe — because touching resident pages only competes with the gather for cores: −3..−5 % warm prefill when it did not) |
| `src/state/` | What persists across tokens | `kv_cache_simple` (append semantics, O(1) truncate, per-slot batch axis, cross-layer KV sharing, `move_rows`: slots with room of their own; `copy_row`: a landed second option takes its place), `slot_rows` (where each slot's rows lie in the tables, §9), `feature_ring` (a drafter's per-slot ring of the target's features, position-addressed, never saved, §9), `recurrent_state` + `deltanet_state` (overwrite semantics, checkpoint/restore), `kv_cache_window` (the rows of layers that see only a window, §9), `checkpointed_state.h` (what the checkpoint set saves: DeltaNet states, window rows) and `kv_row_store.h` (rows by position for the conversation store), both interfaces only, `token_sequence_section` |
| `src/sampling/` | Decode-time algorithms | `sampling` (greedy/temperature+top-k/top-p/min-p/rep-penalty, sparse variants), `score_rows.h` (a check's scores, of every word or of a short list, and the test whether a list holds; §5), `sampling_defaults` (request > GGUF `general.sampling.*` > built-in fallback, pure; §6), `grammar_vocab` (GBNF engine, §8), `token-trie` (candidate narrowing), `speculative` (the verify/rewind loop, `copy_step` and `copy_step_batch`, §5) + `draft_source` (draft-source seam: `IDraftSource`) + `prompt_lookup` (PLD) + `suffix_decoding` (SuffixDecoding: session-scoped, adaptive-length lookup, §5) + `suffix_path_draft` (copy drafting: a scored single path over this stream and a store of earlier outputs, Qwen4) + `draft_value` (how long that draft should be: region tracker, verify-cost and acceptance tables, and the joint choice over several slots — pure, 2026-12-13) + `guess_tree` (guesses with second options from a drafter's candidates, best first, §5; header-only) + `hybrid_draft` (`--speculative dflash|mtp`: copy first, a drafter when copy is poor, §5) + `token_dist` (a distribution over a few tokens and the keep-or-replace step of sampled guesses: keep a drawn guess with probability min(1, p/q), else draw from max(0, p − q); header-only) + `draft_config` (the `--suffix-*` flags onto either suffix source, shared by both front ends), `sampling_snapshot` |
| `src/loader/` | GGUF → live model | `gguf_loader` (mmap + metadata; `tensor_file_location` says which file and byte offset a tensor sits at, for the expert store; reads **split GGUFs** — a first shard declaring `split.count` N pulls in its `-0000i-of-N` siblings and merges their tensor tables, `TensorMetadata::split_idx` saying which file, 2026-12-05; and the four fail-loud gates: tensor **type** — is every ggml type id one this build knows, checked at parse because `ggml_type_size`'s own bounds check is a plain `assert` that Release removes; **architecture** — is `general.architecture` in the registry allow-list; **inventory** — does the file carry every tensor the recipe needs, correctly shaped; **weight rotation** — is any metadata key starting `prism.hadamard.` present, which means the weights are Hadamard-rotated and a run would have to mirror that on activations (checked on every GGUF, first shard or sibling)), `tokenizer` (a `gemma4` vocabulary merges by **rank** in its merges list, as llama.cpp does — every Gemma 4 score is -1000; until 2026-10-07 it merged by score and mis-split common words, " result" → " re"+"su"+"lt"; a `qwen4` pre-tokenizer is Qwen 3.5 segmentation plus llama.cpp's `ignore_merges` — a pre-token that is already a vocab entry is one id, no BPE; an `inkling2` one, Muse's, is GPT-4o's segmentation — words also split by case, digits in threes — plus `ignore_merges`), `chat_template` (per-family prompt rendering; Qwen4 has its own, `Qwen4ChatTemplate` — the effort system turn and a generation prompt that opens `<think>`, so `opens_reasoning()` tells the server the reply starts inside its reasoning), `tool_format` (a tool request rendered in the checkpoint's own trained format. There are four dialects: hermes-json for Qwen3, qwen-xml for Qwen3.5/3.6/3.8 and Qwen4, gemma4, and atem for Muse Glimmer (§1). Qwen4 keeps qwen-xml's call body — so its parser and grammar — but not the turn structure, so it is its own renderer, `Qwen4ToolFormat`, 2026-12-06. The format is chosen by the sha256 of the GGUF's chat template; only the 10 measured templates have one, each gated byte for byte against Hugging Face's renderer. It also parses the model's reply back into calls, typing Qwen-XML values by the schema and checking each call against the schema's top level; a failure throws `ToolCallError`. These are P1 and P2 of `docs/plan-tool-calling.md`, and P3 wired both into the chat route, §6. It is the reason `qinf-loader` links nlohmann_json), `channel_filter` (Gemma 4 thought/answer channel split), `multimodal_check`, `gguf_value` (generic GGUF scalar/array KV bag), `platform` (mmap wrapper) |
| `src/engine/` | The loaded model, and the orchestration of one step over it | `model` (owns weights/backend/scheduler; the load path), `mapped_weights` (`--mmap-weights`: which stretches of the mapped files become GPU buffers; pure, §5), `ready_scales` (Q4_K matrices written out as Q4_1 at load, for recipes that register it; Muse, §1), `decode_plan`/`decode_step` (batched decode orchestration), `decode_graph_cache` (opt-in persistent decode graph — reuse one built+allocated graph across steps on a dedicated scheduler while {slot set, the recipe's `decode_shape_key`, arena generation} hold, §5), `multimodal_prefill`, `readout` (one prefill or decode step with what a client reads back — taps, logits, MoE routing — every override scoped to the call; the client seam, §6), `worst_case_reserve` (size the scheduler once for the deepest decode batch and the largest prefill — one copy for every server; `reserve_worst_decode` / `reserve_decode_headroom` are its decode half, used for the persistent graph's dedicated scheduler), `embed` (one embedding: frame BOS/EOS, run an `IEmbeddingOutput` recipe, pool, L2-normalise; an `EmbedInput` can carry one image span armed through Seam B — §6), `graph_compute` (the one place a compute status is checked — fail-loud on backend failure; also throws a latched expert read error), `backend_latch.h` (the process-wide "backend is dead" record that a `GGML_STATUS_FAILED` sets, §6), and expert streaming (`--expert-cache-gb`, CLI and server, §5): `expert_streaming` (what both front ends share: prepare + refusals, the real-total check, the start line and the end report), `expert_store` (owns the GPU memory of the per-layer expert caches and the whole-layer buffers, the open GGUF shards, the eval callback and the node hook that serves the cache path, the plan of what N buys and the memory limits), `expert_lru` (which expert is in which cache place; pure), `expert_stop_rule.h` (spin or sleep while the signal stop waits for the GPU; pure, 2026-12-20), `read_pool` (8 threads for the SSD reads, `pread` with `F_NOCACHE`, and a second pool of 2 for the memcpy of the cache fill; a batch can be started and waited for later, a job can be a memcpy), `expert_read_latch.h` (the process-wide "an expert read failed" record) |
| `src/vision/` | Image → soft tokens (§7) | `i_vision_encoder` (Seam A), `siglip_encoder` (Gemma 3, 27-layer ViT), `gemma4uv_encoder` (Gemma 4, blockless), `qwen3vl_encoder` (Qwen 3.5 family, ViT + 2×2 merger, in-ViT M-RoPE), `gemma4v_encoder` (EmbeddingGemma-2's ViT: Gemma blocks, 2-D learned positions + 2-D RoPE, 3×3 pool), `vision_profile` (projector → encoder+recipe dispatch), `image_preprocess` (preprocessing recipes; a `resample` parameter: align-corners bilinear by default, Pillow bicubic for gemma4v), `vision_loader` (4 projectors: `gemma3`, `gemma4uv`, `gemma4v` — vision tensors only, its audio tower is never loaded — and `qwen3vl_merger`), `vision_model`, `bitmap` |
| `src/session/` | Persisting and reusing session state | The **format**: `snapshot_io`, `session_manifest`, `compat_header`, `section_ids` — versioned, sectioned, fail-loud on mismatch (built as `qinf-session`, deliberately dependency-free so it unit-tests in isolation). The **services** on top of it: `slot_snapshot` (extract/restore a slot, and `capture_span` / `load_span`: the rows of a token range plus the recurrent state), `prefix_library` (disk warm-KV blobs, hash-keyed, version-gated), `conv_store` (the conversation store's tree of nodes on disk, §6; pure std, in `qinf-session`), `image_embedding_cache` + `persistent_image_embedding_store`. The services that need `models/`/`graph_inputs/` build into `qinf-engine` or `qinf-snapshot` rather than into `qinf-session` — directory is the concept, target is the layering (see `session/CMakeLists.txt`). As of 2026-08-30 every one of them has exactly one home: `image_embedding_cache` is pure std so it joined `qinf-session`; `slot_snapshot` needs the model, so it is `qinf-snapshot`. |
| `src/server/` | HTTP serving (§6) | `guess_profile` (the prices and tables of guessing for one setup, from a file, refused for any other; §5), `sampled_verify.h` (a slot's sampler and snapshot opener as the verifier's distribution, draws and per-token hook under `--draft-sampling sampled`, 2026-12-19), **the scheduler** (static library `inference_server`, engine-agnostic: it sees the model only through callbacks): `inference_server.{h,cpp}` (queue, inference loop, placement carry-out, warm paths, decode steps; `end_request` is the one place a request ends), `inference_request.h` (request, queues, slot, counters), `slot_choice.{h,cpp}` (the pure picks and `place`, which decides a request's route and slot), `slot_store.{h,cpp}` (`--conv-store`: held nodes, saves, restore), `request_trace.{h,cpp}` (the `--request-trace` and `--token-log` lines), `slot_checkpoints.h` (the per-slot recurrent-checkpoint set: placement, cap, eviction — pure, 2026-12-11), `fast_compaction.h` (`--fast-compaction`: is a request a client's compaction, which slot holds its history, what to append — pure, 2026-12-17), `prefill_plan.h` (the engine-call list of one text prefill, for interleaved prefill — pure, 2026-12-11), `http_server.cpp` (`main()` only: options, load, wire, run), `engine_adapter.{h,cpp}` (the model adapter `QweniumServerIntegration`: load, prefill, decode, checkpoints; `--expert-cache-gb`: the model-dependent refusals, the real-total check, the fill rule and the counters in the log, §5), `speculation_setup.cpp` (the adapter's members that build the drafter from the options), `routes` (the generation endpoints and the non-streamed replies; they see the model only through `IRouteModel`, so `tests/integration/test_http_server.cpp` serves the real routes over a fake model, 2026-12-21), `chat_request.{h,cpp}` (a POST body to an `InferenceRequest`: the one copy of the JSON, stop and sampling handling, and `--fast-compaction`'s only hook outside the scheduler), `reply_stream.{h,cpp}` (both endpoints' SSE over one stream loop); the last three are library `qinf-routes`. The `--embed` routes are in `embedding_service.cpp`. `server_options` (the command line as one flag table: range, help text, needs, excludes, allowed with `--embed`; a second table for the 13 `--tune` knobs; the removed and moved flags refused with their replacement; library `qinf-server-options`, §6), `scripts/serve-qwen4.sh` (the daily Qwen4 command, not code), `health.h` (the status half of `/health`: 200 `ok`, or 503 `failed` with the cause, §6), `server_vision` (image input on chat; its accessors also serve the lens server's image verdict), `embedding_service` (`/v1/embeddings` under `--embed`, §6), `image_data_uri` and `tool_request` (both in `qinf-server`. `image_data_uri` was the library's only source after the lens and the image verdict moved to qemmi-lens-server on 2026-10-03. `tool_request` holds the chat request's tool contract: tool requests parsed into a `ToolChat`, every unserved field refused by name, the reply message and the tool_choice check, §6; `tool_stream` (2026-12-06) streams a tool reply: reasoning and content live, calls whole after the parse, §6), `reply_end.h` (how an ended reply is told to the client: the `/v1/completions` stream tail and the cut-off note — pure, 2026-12-13), `stream_heartbeat.h` (the chunk a silent stream sends and the wait that sends it and notices a departed client, §6 — model-free, 2026-12-13) |
| `src/image/` | Host-side image pipeline (IO, not encoding) | `image_loader` (decode/resample/normalize → `Bitmap`; the encoder is content-blind, and the preprocessing *recipe* it applies lives in `vision/image_preprocess`), `image_prompt` (token-level marker expansion → the soft-token span). Both front ends consume these, which is why they are not in `cli/`. |
| `src/cli/` | Terminal front end | `main` (flag parsing, wiring), `chat`/`complete`, `session_mode`, `speculative-bridge`, `expert_cache_cli` (`--expert-cache-gb`: maps the CLI flags onto `engine/expert_streaming`; the server does the same in `http_server.cpp`) |
| `src/qinf_error.h` | The fail-loud error contract: errors name the slot/parameter, expected, then actual | `QINF_ASSERT`. The format is the rule, not the macro — most errors are written by hand, e.g. `assign_tensor_pointers`' `require()` |

Test tiers under `tests/`: `unit/` (co-located per module, includes bitwise
recipe gates), `integration/`, `smoke/` (end-to-end shell gates against real
models — server caching, image coherence), `perf/`,
`grammar/`, `diff/` (differential fixtures, e.g. captured llama.cpp tensors).

Read the co-location invariant (`src/<m>.cpp` ⇒ `tests/unit/test_<m>.cpp`) as
the rule for *modules*, not recipes. Recipes and the front ends are covered by
**aspect** tests instead — `test_qwen35_forward_attn`, `test_gemma3_config`,
`test_qwen36_hparams`, `test_gemma_batched_decode` — which is better testing
than one file per recipe would be, but it means "no `test_qwen35.cpp`" does not
mean "qwen35 is untested". Model-file tests self-skip when their model is
absent (`QWEN3_MODEL_PATH` and friends), so a green run with skips is normal;
check the reported total, not only the failure list.

> **Directory admission — settled and still open.** `src/core/` was a flagged
> smell: a concept-free name hosting the engine owner, decode orchestration and
> four persistence facilities, with `loader/` depending on it while it *was* the
> load path. **Settled 2026-08-29:** `gguf_value` + `platform` → `loader/`, the
> four persistence services → `session/`, the remainder renamed `engine/` (build
> target `core` → `qinf-engine`), and the host-side image pipeline moved out of
> `cli/` into its own `image/` (both front ends consume it — the server compiles
> it directly). `engine/` and `image/` are in the CLAUDE.md allowlist.
>
> Also settled the same day: `session/` and `vision/` joined the allowlist, and
> three directories left the tree entirely. `metal/` and `quant/` held nothing but
> a comment-only CMakeLists reserving space for a Phase 4 whose measured ceiling
> (≤1.13×, [`phase4-investigation.md`](phase4-investigation.md)) killed it — a
> directory is admitted when it holds code, not in advance. `telemetry/` was one
> 17-line header with a single-field struct, feeding `layers/moe_residency`,
> which had **no production caller at all**; both went. The allowlist is now what
> the tree is.

---

## 5. Dataflow 1 — a text generation, end to end

**Load.** `gguf_loader` mmaps the file and reads metadata; `model_registry`
maps the GGUF `general.architecture` string to a recipe factory and a tensor
*inventory validator* — the load fails loudly if a tensor the recipe needs is
missing or mis-shaped, before any graph is built. `engine/model` then allocates
one backend buffer for all weights and copies them in (the copy is the SSD
read; unified memory removes the PCIe hop, not the disk), and **then releases
the mapping** (`release_file_mapping`). That release is load-bearing, not
tidiness: the copy faults in every page, so holding the mapping open keeps a
second full copy of the weights resident for the process lifetime — measured
5.31 → 1.75 GB steady-state RSS on Qwen3.5-0.8B (9B: ~10.4 → 5.83 GB), and
~13 GB of avoidable residency on a 27B. After it, the loader's tensor-data
accessors throw rather than dereference a released mapping. `vision_loader`
has always done the equivalent (`unload_model`) for the projector.

This fixes *steady-state* residency, not the **load-time peak**: the copy
still needs the source mapping and the destination buffer live at the same
instant, so peak stays ≈ 2× model size for any model large enough that the
copy dominates (measured: 9B peak unchanged at ~10.6 GB). Capacity-plan
loading against 2× and serving against 1× on the default path.

**An MTP head nobody asked for stays in the file (2026-12-25).** Every recipe holds the
trailing NextN blocks out of its stack, and only `--speculative mtp` reads them.
`Model::set_load_mtp_head(false)`, set by the server and the CLI in every other mode before
the load, leaves those blocks' tensors out of the weights buffer and of
`resident_weight_bytes()` (Qwen4 UD-IQ4_XS: 566 MiB; the log names it). The default is to
load them, so tools and tests that enable the head themselves need no change. The CPU-only
load path has no filter and loads everything. Turning the head on without its weights is
refused by tensor name.

**Host-mapped tensors are never copied (2026-12-05).** A recipe can name
tensors that stay in the mapped file (`register_host_mapped_tensors` in
`model_registry`; `Model::set_host_mapped_tensors` overrides it per model).
Each gets a CPU backend buffer over its own bytes (`ggml_backend_cpu_buffer_from_ptr`)
instead of a slot in the Metal weights buffer, and its file's mapping is
pinned through `release_file_mapping`. Metal's `supports_buft` claims only
Metal buffer types, so the scheduler runs ops that read such a tensor on the
CPU, and only the pages a step touches are ever read from disk. It exists
for Qwen4's 11.5 GB n-gram embedding table, of which a step gathers 16 rows
per token; no other recipe registers any. The recipe starts the page-in of a
step's rows (`graph_inputs/ngram_row_prefetch`) as soon as its tokens are known —
the verify draft before its graph is built, a prefill chunk when its graph is
built, any other step when its inputs are set — and the gather finds the pages
mapped. A prompt's **next chunk** is paged in while the chunk before it is on the
GPU: the chunk loops name it with `ForwardPassBase::announce_next_chunk` (§1,
2026-12-24), and `start_ahead` runs it behind the current chunk's own rows. On a
warm table the page-in stands down, but only for the small jobs of decode and
verify steps: until 2026-12-24 their warm steps switched it off for up to 15
prompt chunks. A cold table cost +5 ms per verify round and 575 ms per 2,048-token
chunk at 4 gather threads; with 16 touch threads the same rows take 0.6 ms and
194 ms (microbenchmark, M5 Pro, `~/qwenium-traces/verify-round-cpu/`). **Byte-identical**: Qwen 3.6
35B-A3B with `token_embd` host-mapped (515 MB kept out of Metal) gives the
same full-logits hashes over a prefill and 16 greedy decode steps, and a
Qwen 3.5-0.8B split into 2 shards by `llama-gguf-split` matches the single
file (M5 Pro). The CPU-only load path (no Metal) copies everything, host-mapped
names included.

**Expert streaming: MoE models bigger than RAM (`--expert-cache-gb N`, CLI and
server, off by default, stage 3, 2026-12-20).** Design and decisions:
`plan-expert-streaming.md` (local); measurements:
`~/qwenium-traces/moe-expert-streaming-step1.md`. The experts stay on the SSD;
`N` GB (2^30 bytes) of GPU memory serve them.

- **Loader.** With the flag, `Model::load_tensors` leaves every
  `blk.<i>.ffn_{gate,up,down,gate_up}_exps.weight` out of the Metal weights
  buffer and never copies it. The model keeps **shape-only stubs** (their own
  context, no buffer, no data) so recipes bind them as before; a graph that read
  a stub would fail at scheduling. The MTP block's experts are stubs too and are
  never loaded — except under the server's `--speculative mtp` on qwen4exp, where they load
  as ordinary resident weights (`Model::set_expert_nextn_resident`, 5b). `discover_experts()` lists them with file and byte offset
  (`GGUFLoader::tensor_file_location`) so the plan and the limits are checked
  before anything loads. A dense model, `--mmap-weights` and images (`--image`,
  `--mmproj`) are **refused by name**, and so are `--speculative mtp|dflash` and
  `--draft-model` in the CLI (and `mtp` on any model but qwen4exp); the server runs them
  (5b, below) and also refuses `--embed`.
- **One decision for both front ends** (`engine/expert_streaming`, stage 3):
  `expert_streaming_prepare` (every refusal with its numbers, KV counted for every
  slot, before the weights load), `expert_streaming_check_total` (the real total
  after the front end has reserved everything it allocates at start) and the
  start line / end report. `cli/expert_cache_cli` and the server map their flags
  onto it and keep only what is theirs (which schedulers, which slots).
- **The store** (`engine/expert_store`) allocates once and never grows: one cache
  of `S` experts per layer (`S` is the same count for all layers; per-layer
  because tensor types differ by layer on Gemma 4) and TWO buffers that each hold
  a whole layer, sized for the largest. `N` covers the caches and both buffers
  (each buffer: the largest layer's tensors rounded out to 16 KiB pages, plus one
  page so the base can be shifted to a page boundary). `N` too small for both
  buffers plus 16 experts a layer is refused with the numbers.
- **The path follows the pass's shape, never the routing.** At graph build the
  operand is chosen from `n_tokens × top_k`: `<= S` uses the cache, otherwise the
  layer buffer. Inside the layer-buffer operand the callback chooses by the ids
  tensor's `ne[1]` (tokens): `<= T` (`kExpertShortPassTokens` = 704) is SHORT,
  more is LONG. (Both use the same operand tensors, so the graph does not
  differ.) *Cache:* both MoE builders (`MoELayer`, Gemma's `build_moe_geglu`) copy the
  router's ids into `moe_slot.<il>` (`ggml_cont`, a real node that
  `ggml_mul_mat_id` reads, so no reorder can run the experts before the load) and
  give `ggml_mul_mat_id` the bank's cache tensor. The store's eval callback stops
  the scheduler after that node, finds the ids in the layer's `ExpertLru` (the
  ids of the step are pinned, a step cannot evict its own experts), reads the
  missing experts with `ReadPool` straight into their places, and overwrites the
  ids with places. The gate weights still gather with the real ids
  (`moe_idx.<il>`, untouched; routing capture and replay are unchanged).
  *Layer buffer:* the layer at position `li` of the served list always uses
  buffer `li % 2` (its operand tensors are placed there once, at construction).
  Ids stay the real ids. *LONG:* the whole layer is read, **page-aligned**: each
  tensor is read as the 16 KiB pages that hold it and placed at the same offset
  modulo the page as in the file, so the reads are aligned in file, length and
  memory (measured: 0% of those pages end up in the page cache, ~12.6 GB/s; an
  unaligned multi-expert read fills the page cache, so the SHORT path reads one
  expert per request). At the stop of layer `li` the GPU is synchronised, so the
  OTHER buffer is free: the callback waits for `li`'s load (reads it if no
  read-ahead did) and starts loading `li + 1` in the background, overlapping `li`'s
  compute. *SHORT:* only the distinct experts the pass routes to go into the
  buffer, at their real index: the ones in the layer's cache are copied from it,
  the rest read from the GGUF; no read-ahead. *Bookkeeping:* `holds_[b]` is the
  layer whose WHOLE bytes buffer `b` holds (set only after a load was waited for
  and succeeded, cleared when a load or the SHORT path starts writing it), and
  a read-ahead is never trusted to be for the layer now asked for. At most one
  background batch is outstanding (the read-ahead and/or the fill copies of the
  last stop); every callback and the destructor settle it first, so a pass that
  ends early (truncated prefill, error) is drained before its buffer is used for
  anything else and before the store is freed. A failed read-ahead is latched
  with its own layer named when the pass that needs it arrives; one nobody needs
  is dropped (the buffer stays untagged). *Fill:* after a pass on either buffer
  path, the layer's cache is made to hold the `S` experts the pass's tokens used
  most recently, in token order, with the matching LRU order
  (`ExpertLru::fill`); the experts not yet cached are copied from the layer
  buffer on a SEPARATE pool of 2 threads and the copies are not waited for (the
  next stop settles them). Separate on purpose: in the reads' pool the copies took
  threads from the read-ahead and cost 5-10% of a 4096-token prefill; apart they
  cost under 1%. Gemma's gate/up views take the expert count from the tensor
  they view (`ne[2]`), not from the config. Without banks no node is added: the
  graph is the one built before this existed, node for node.
- **Schedulers.** The store attaches its callback to every scheduler that runs a
  MoE graph in the CLI: the main one, and `DecodeGraphCache`'s own (done in its
  constructor). Anything else that runs a MoE graph (a drafter's head) is
  refused, not attached.
- **The signal stop (stage 5a, ggml patch `0009`, 2026-12-20).** The scheduler's
  stop drains the GPU at every layer (about 200 us). On a Metal backend the CACHE
  path now stops differently: the store registers a **node hook** on the backend
  (`ggml_backend_metal_set_node_hook`, reached through the Metal reg's proc
  address; a Metal ggml without it is a fail-loud error naming the patch).
  `patches/0009-metal-node-hook.patch` is generic, nothing in it is about experts:
  `match(node)` (main thread, while the graph is encoded), `run(node)` (a service
  thread of the backend, when the node's result is readable; it may overwrite it)
  and `spin()`. A graph with a matching node is encoded in its own way: command
  buffers are cut right after each matched node, which signals the context's shared
  event; the service thread (one serial queue per context, created with the first
  hooked graph, freed in `ggml_metal_free`) waits for it, calls `run` and replies;
  the buffer that starts at the first node that READS the matched one (any source,
  through views) begins with a wait for the reply. A second matched node before
  that reader gets the wait first (the event is one timeline, so the GPU must not
  signal stop k + 1 before it has seen reply k). With no reader in the graph the
  last stop gets a wait in a buffer of its own at the graph's end, so whatever the
  GPU does next (a later graph, a get_tensor) is ordered after `run`. Fusion
  groups are cut at a stop and at a wait. `run` is called for every matched node
  whatever `n_cb`, the abort callback or a capture say (a graph with a matched
  node ignores them); the one exception is a failed command buffer: the service
  thread polls the buffers' status while it waits, and on a failure releases
  every remaining wait WITHOUT calling `run`, so `ggml_metal_synchronize`
  reports the failure as before. A slow `run` is not a failure (not timed; a 3 s
  hook is a unit test). `ggml_metal_synchronize` joins the service queue after the
  GPU is done, so `run`'s writes happen before whatever the caller does next.
  Off, or a graph without a match: the old path, nothing else runs. Event values
  are never reused; per-graph state lives in a heap job owned by the encoding and
  the service thread. Test: `metal-node-hook-tests` (synthetic graphs).
  *In the store:* `ExpertStore::hook_serves(node)` is the one question both sides
  ask. The eval callback's `ask` answers false for a `moe_slot` node the hook will
  serve (the scheduler then does not split there) and true for the others, `match`
  answers true for exactly those; the hook serves a node iff it is not a view, its
  output sits in the hooked backend's buffer type and the pass uses the cache.
  SHORT and LONG keep the plain stop (their read-ahead needs the GPU drained), so
  do the unit tests' CPU backend and a `moe_slot` node on a CPU split. Every
  announced node is counted; the next pass fails loud (latched error) if one was
  not served. The service thread runs `serve()` while the caller's thread is inside
  `ggml_backend_sched_graph_compute`: the store's members the caller touches
  between passes (`stats()`, `set_fill_from_passes`, `drain`, the destructor) are
  safe because the compute entry points synchronize before they return; the
  destructor unhooks first (which joins). Spin or sleep while the service thread
  waits for the GPU's signal is timing only: `ExpertStopRule` (pure, a moving
  average over the cache-path stops, spin below a third of them missing; sleep to
  start) picks it. Gates and timings (M5 Pro, Qwen4 IQ4_XS) are in `~/qwenium-traces/expert-streaming-data/stage5/` and the
  plan's stage 5 line (`expert-gate --bench`, 64 decode steps after a 1000-token prompt,
  plain stop → signal stop: 21.1 → 23.6 tok/s at 102 experts a layer, 26.0 → 34.9 at 170).
  A test switch (`set_stop_mode`: plain, signal, sleep, spin; `expert-gate --stop`)
  forces one; there is no CLI flag.
- **Drafters with the cache (stage 5b, 2026-12-21; server only).** `--speculative dflash --draft-model`
  and `--speculative mtp` (qwen4exp) run with `--expert-cache-gb`; the CLI and any other model still refuse
  them by name (`ExpertCacheRequest::drafters_supported`, `arch_has_mtp_head`). Neither drafter reads the
  store: DFlash2 has dense weights and its own scheduler (both graph builders refuse a `moe_slot` node);
  under mtp the NextN block's experts load resident (`Model::set_expert_nextn_resident`,
  `discover_expert_tensors(meta, nextn_resident)`), the head's MoE build gets `expert_banks = nullptr` and its
  graph refuses a `moe_slot` node. Memory: the pre-load check adds an estimate (`drafter_bytes`: the drafter
  file's tensors + K/V + the target's feature rings, `estimate_dflash2_bytes`; the head's two caches and
  residual ring; the head's experts are weights), and the after-reservation check adds the drafter's
  weights, K/V, compute buffers and rings and the head's bytes and `IMtpHead::mtp_compute_bytes`
  (`ExpertStreamingTotals::extra_bytes`). The server logs which schedulers are left unattached and why, and
  refuses to serve when the head's experts are not in a buffer. The start-up of draft costs is unchanged
  (`HybridDraft` constants measured resident, re-measured streamed 2026-12-21 and kept, §5); the stats line now carries `drafter_calls` and
  `drafter_ms_per_call` and the cache report the signalled / plain / spun stops. Measurements: the plan.
- **Limits (decision D2).** Whole process within **65% of RAM**, no flag to raise
  it; checked before the weights load (weights + KV estimate + `N`, also against
  available memory less 6 GB) and again after the scheduler is reserved
  (`reserve_worst_case`, real buffers and the OS footprint). Over either: exit
  with the numbers. The KV estimate before the load is from metadata alone: the
  attention layers' K/V only, in the type the recipe stores (`stored_kv_type` in
  `model_registry`: Qwen4 keeps F16 when F32 is asked for; until 2026-12-26 its K/V
  was counted twice as large). It leaves out recurrent state and, on Qwen4, the QSA
  indexer cache, so it is NOT an upper bound there. "Available" is free +
  purgeable + file-backed pages (`external_page_count`), capped at RAM; inactive
  pages are not counted (they include anonymous pages only swapping can free).
  The second check uses no estimate: it takes the largest of the accounted parts,
  Metal's own allocation (`ggml_backend_dev_memory`: total − free, where free is
  `recommendedMaxWorkingSetSize − currentAllocatedSize`, clamped at 0 when over,
  so a clamped value is a lower bound) plus host-side compute buffers, and the OS
  footprint, and prints all three. With `--persistent-graph` the cache's
  scheduler is reserved first and counted.
- **Errors.** A failed or short read is latched in `expert_read_latch.h` (file,
  layer, bytes expected, bytes actual) and `require_compute_success` throws it,
  now and for every later compute. After a failure the callback keeps every id in
  range so the rest of that pass reads valid memory.
- **Exactness.** The same kernels read the same bytes, so a streamed run is
  gated against the resident run bit for bit (logits, max |diff| exactly 0; a
  multi-chunk prefill and teacher-forced decode, cache of 16 and 102 experts a
  layer on Qwen4 with prompts of 20, 64, 300, T, T+1, 1500 and 3000 tokens (T = 704,
  the SHORT limit) and a second prefill on the same slot after the decode steps;
  Gemma 4 26B with 16 and 51 experts, short and long prompts), and the gate has a
  control: one id sent to a wrong place must change the logits.
- **Speed (stage 2).** Qwen4 IQ4_XS, M5 Pro, cold SSD (data and method in
  `~/qwenium-traces/expert-streaming-data/stage2/`): a 4096-token prefill runs at
  ~1,160 tok/s (resident 1,226) with 16, 102 or 170 experts a layer; one 2048-token
  chunk at 894 tok/s (resident 983, stage 1 528); a prompt of 20-1000 tokens takes
  0.5-1.6 s (stage 1: 1.7-2.6 s); the first 64 decode tokens after a 4096-token
  prompt run at 13 / 20 / 32 tok/s with 16 / 102 / 170 experts (resident 54-59;
  hit rate .47 / .87 / .96, against .46 / .78 / .78 without the fill).
- **Wider prompt chunks (2026-12-31).** Every chunk above the SHORT limit reads all layers' experts
  from the SSD, whatever its length, so with 2,048 tokens a chunk the GPU waited for the SSD half of the
  time (Q8_0: 34 GB a chunk). `ForwardPassBase::prefill_chunk()` is the one place that says how wide a
  chunk is; loops, server plan, start log and `reserve_worst_case` ask it. Qwen4 answers 4,096 with
  expert banks and without the MTP head (whose residual ring is sized for 2,048), every other pass
  2,048. Q8_0, 16 GB cache, M5 Pro, mains: 8,192 tokens behind 8 K at 1,431 tok/s instead of 799, the
  same scores to the bit; on the server a cold 25 K prompt in 20.0 s instead of 33.3, beside a writing
  slot in 27.0 instead of 50.7, the same replies; that slot waits at most 3.1 s for a token (4.0 before).
  The compute buffer grows from 0.5 to 1.1 GB and is in the start check. 8,192 tokens would give 1,564
  tok/s for 2.2 GB. Qwen 3.6 and Gemma 4 with streamed experts keep their widths: not measured.
- **The server (stage 3, 2026-12-20).** `qwenium-server --expert-cache-gb N`.
  *Memory:* the pre-load check counts the KV of every slot; after the main
  scheduler's reserve, the persistent graph's scheduler (`--persistent-graph`) and
  the copy-speculation staging buffers (`reserve_verify_staging`, otherwise
  created by the first verify) exist, `QweniumServerIntegration::check_expert_streaming`
  checks the real total against the cap again and the server refuses to serve when
  it is over. It also asks the store whether every scheduler that can run a MoE
  graph is attached (`ExpertStore::is_attached`): the main one (attached by
  `Model`) and `DecodeGraphCache`'s (attached in its constructor, detached in its
  destructor). Two schedulers are **deliberately not attached** (5b) because none of their
  graphs reads a streamed tensor, and the server says so in its log: the DFlash2 drafter's
  (dense weights; its graph builders refuse a `moe_slot` node) and the MTP head's (its experts
  are resident and its MoE build gets `expert_banks = nullptr`; the head's graph builder
  refuses a `moe_slot` node). The vision encoders' belong to `--mmproj`, which is refused. Checkpoints are host RAM, not counted in the start check (their worst
  case is printed with `--chat-prefix-cache`).
  *Slots:* one cache for all slots, a batched step loads the union; nothing per
  slot. A step of `slots × top_k <= S` ids stays on the cache path, more goes the
  short way, correct either way. *Conversations:* prefix cache, checkpoints,
  conversation store, forks, interleaved prefill and fast compaction are untouched
  (the cache holds weights only); a conversation saved with the flag on restores
  with it off and the reverse. *Copy drafting* (Qwen4 `verify_tokens` /
  `verify_batch` / commit) runs unchanged at the resident widths (16 rows): a
  pass wider than `S / top_k` tokens leaves the cache path, and capping the verify
  width at that limit was measured and **not adopted**: neutral at 40% cached and
  slower at 15% (below). *Fill rule:* the cache is filled from a pass on a buffer
  path (a prefill chunk) only while no other slot is busy
  (`apply_expert_fill_rule`, reads `InferenceServer`'s busy-slot count, uses the
  store's existing `set_fill_from_passes`): otherwise a long prompt's chunks
  replace the experts another slot is decoding with. *Failures:*
  `InferenceServer::failure()` now also reports a latched expert read error, so a
  failed pass fails every running request with the named error (the one the
  compute threw), `/health` answers 503 `failed` with the cause, new requests get
  503, and the conversation store writes nothing more (`conv_write`, `conv_save`
  and the retain step all check it); the pass's logits are never read because
  `require_compute_success` throws first. *Log:* one line at start (experts per
  layer, memory) and the counters (stops, ids, experts read, hit rate, whole
  layers, short-path stops, fill copies, MB read) at the start of each request and
  at exit; there is no endpoint.
  *Gates (Qwen4 IQ4_XS, M5 Pro):* `expert-gate --scenario multi` (batched decode
  of 2 and 3 slots, `verify_tokens` of 4/8/12/16 rows with partial accepts and
  commit, `verify_batch` over two slots, a checkpoint rewind, a fork + decode) at
  24 and 102 experts a layer: max |logit diff| exactly 0 over 156 rows against a
  resident run of the same calls, control (`--break-place`) differs; Gemma 4 26B
  batched decode of 2 slots at 32 experts: 0, control differs. Server, greedy:
  the same text on and off for a first turn, a reusing second turn, a tool call,
  copy drafting, and a restart that restores from the conversation store written
  on or off; 3 concurrent streams complete; a truncated shard during a streamed
  generation ends it with the named error, `/health` 503, nothing stored.
  *Speed (server, Qwen4 IQ4_XS, 2 slots, 16 K, M5 Pro, medians of 3, cold clone
  read with `F_NOCACHE`):* decode of 300 tokens 61 tok/s resident, 34 at 103
  experts a layer (40%), 38 at 169 (66%); two requests at once 81 / 53 / 56 tok/s
  in total; a 55-token follow-up in a running conversation 0.17 / 0.55 / 0.37 s to
  the first token, a 495-token one 0.54 / 1.45 / 1.01 s; the first 6,823-token
  prompt 5.9 / 8.4 / 6.7 s. Copy drafting (`--speculative suffix`, a request that
  copies code, 300 tokens): 201 tok/s resident, 69 at 40%, 103-132 at 66%, against
  60 / 15 / 32 without drafting, so it pays while streaming. A 7.7 K-token prompt
  prefilled while another slot decodes: that slot's decode falls to 5.6 tok/s with
  the fill on every chunk (hit rate 83%), to 7.4 with the rule (hit rate 90%).

**`--mmap-weights` removes the copy, and with it the peak (opt-in, CLI 2026-09-10,
server 2026-12-25).**
`Model::set_mmap_weights(true)` before `load_tensors()` backs the weights buffers
with the GGUF's own mapped pages via `ggml_backend_dev_buffer_from_host_ptr`
(Metal declares `buffer_from_host_ptr` and implements it with
`newBufferWithBytesNoCopy`, page-aligning internally) and assigns each tensor's
`data` into the mapping. There is no copy, so the mapping is deliberately NOT
released; a per-tensor bounds check fails loud rather than letting a tensor point
outside the mapping. The files (every shard of a split GGUF) are not wrapped whole:
a buffer over mapped pages holds all of them in memory while the GPU works, read or
not, so `engine/mapped_weights` cuts out every stretch of 16 MiB or more that holds
nothing the model loads (Qwen4's MTP head, blocks past a partial load, a host-mapped
table), one buffer a piece. Refused with `--expert-cache-gb`, with `--embed` on the
server, and without Metal (`load_tensors` throws). Measured on Qwen 3.6 35B-A3B Q2_K:

| | copy (default) | `--mmap-weights` |
|---|---|---|
| peak RSS during load | 15894 MB | **104 MB** |
| phys_footprint after a forward | 12349 MB | **361 MB** |
| load wall time | 26.7 s | **4.1 s** |
| warm prefill | 338.6 ms | 339.9 ms |

**Byte-identical, gated cross-family**: the full logits vector hashes equal on
`qwen35` (0.8B), `qwen35moe` (35B) and Gemma 2 (10 GB; gone since), and the CLI's greedy
output is identical with and without the flag — against a baseline-vs-baseline
control, since the engine's default temperature is 0.7 and a greedy comparison
needs `-t 0`. Load is **6.5× faster** because a 12 GB memcpy is gone; steady-state
decode is unchanged.

**What the footprint number does and does not mean.** The weights still occupy
physical memory while hot — they must, for the GPU to read them. What changed is
the *category*: dirty anonymous pages the kernel cannot reclaim become clean
file-backed pages it can. `phys_footprint` stops attributing them to the process,
which is exactly the accounting that makes third-party "peak active memory, page
cache excluded" claims flattering — do not read 361 MB as "the model needs
361 MB". What is really bought: the 2× load peak is gone, load is 6.5× faster,
and the OS can reclaim weight pages under pressure instead of swapping or OOMing.
The default stays copy-and-release.

**The server sleeps (2026-12-25, Qwen4 UD-IQ4_XS, M5 Pro 48 GB).** ggml keeps every
buffer wired by a heartbeat for 3 minutes after the last graph
(`GGML_METAL_RESIDENCY_KEEP_ALIVE_S`); then the Mac's wired memory falls by all the
server held (21.8 GiB), with a copy too. The difference is what macOS can do with the
pages next: a copy can only be compressed or written to swap, pages of the file are
dropped and read again. With 10 GiB filled by another process the Mac dropped 5.3 GiB
of the mapped file and wrote nothing to swap. First token of a small follow-up: awake
0.14 s, asleep with the pages still there 0.29 s, every page of the model gone 2.0 s.
Ready to serve after 1-3 s instead of 10-16 s. Awake it is the same server: same
replies, and not slower in five alternating pairs. K/V rows, the drafter, the
whole-number matrices and ordinary memory (~3 GiB) are not file pages. Not measured: a
Mac truly out of memory. The model file must not be changed or deleted while the server
runs (already so for the host-mapped n-gram table). `scripts/serve-qwen4.sh` passes the
flag when the binary knows it. Data: `~/qwenium-traces/sleep` (local).

**Prefill.** The prompt is tokenized and rendered through the family's
`chat_template`. The recipe builds the *prefill graph* — all prompt tokens in
one pass — writing K/V into the slot's region of the KV cache (and, for
hybrids, advancing the recurrent state). Output: logits for the last position.

**Decode loop.** Each step builds the (much smaller) *decode graph* for one
token per active slot, runs it, and hands logits to sampling. The sampler
applies repetition penalty, temperature/top-k/top-p (or argmax), constrained
by the grammar mask if one is active. **Greedy means argmax**: `GreedySampler`
applies no repetition penalty unless a caller passes one explicitly, so
temperature 0 is the model's actual argmax — the precondition for §1's
byte-reproducible-greedy-decode claim (bounded by §12's repeat-prefill drift;
on the server, greedy now needs
`temperature: 0` on a model whose GGUF recommends sampling — see §6, *Sampling
defaults*). It defaulted to a 1.2 penalty until
2026-08, which silently steered every temperature-0 generation and was the
sole cause of an apparent forward-pass divergence from llama.cpp and HF that
did not exist
(`engine-divergence-probe-results.md` (local)). The chosen token is fed back as the next
step's input. Exit on EOS, stop sequence, token budget, or (server) timeout.

Rebuilding + reallocating that graph every step costs ~12 ms of galloc replan
(26% of a step on M1 Pro). The opt-in **persistent decode graph** (CLI
`--persistent-graph`, `engine/decode_graph_cache`) removes it: the graph is
built + allocated once per KV-width *bucket* on a dedicated scheduler and
reused across steps — only the typed inputs (tokens, positions, mask, gather
and set_rows write indices) are refilled and recomputed. Measured **1.32×**
decode on Qwen 3.6 (§10). Two P1/P2 changes make this possible and are inert
by default: the decode KV write became value-driven (`ggml_set_rows`, write
row an input) instead of a build-time-baked `ggml_cpy` offset, and n_kv is
padded to a bucket so one allocation stays valid across a run of steps.
Bucketing re-blocks the attention reduction, so this path is **token-stable
modulo ties, not byte-identical** to the default exact-n_kv decode — the same
status as speculative decoding (§11) — which is why it is opt-in; the default
decode path is unchanged. Sparse-head (grammar) steps and non-persistent-
capable recipes fall back to the per-step rebuild. Qwen 3.5/3.6, Gemma 3 and
Qwen4 are persistent-capable today; the write-mode/bucket are a differential
seam gated byte-for-byte at exact width (`test_kv_write_setrows`,
`test_decode_kv_bucket`, `test_decode_graph_cache`).

**The shape key — what makes the cache a recipe-neutral seam (2026-12-12).**
`DecodeGraphCache` no longer knows what changes a recipe's graph. It reuses the
built graph while three things hold: the active slot set, the recipe's
`ForwardPassBase::decode_shape_key(slots, positions)` (a `DecodeShapeKey`, a
plain list of integers: `models/decode_shape_key.h`), and the forward pass's
arena **generation** (`GraphArena::generation()`, bumped on every reset — so a
prefill chunk, a `feed_tokens`, a sparse step or any other graph built on the
pass invalidates the retained graph by itself, with no call site to forget; the
CLI's explicit `invalidate()` is now redundant). After a build **and on every
hit** the recipe's `verify_decode_graph_shape(gf, key)` checks the retained
graph's shape-bearing tensors against the key and throws, naming expected and
actual — a mis-keyed recipe fails loudly instead of computing into a mis-sized
graph. The default key (Qwen 3.5/3.6, Gemma 3) is the bucketed n_kv the cache
used to hard-code, with the old mask-width check as its verify, so those recipes
behave exactly as before (`test_decode_graph_cache`: same counts, bitwise).

**Qwen4: exact-width reuse, bit-identical.** Qwen4 has no n_kv-bucketed
tensors, so it does not pad: its key is the QSA plan's sizes — `n_tokens, n_new`
(blocks this step completes: the pooling subgraph exists iff > 0), `n_pool`
(complete blocks, +1 every 4 tokens), `n_top, tail_len, n_sel, n_pos, kpool` —
computed in closed form by `make_qsa_plan_shape` (cheap, no row lists), and
the graph is rebuilt whenever it changes. Everything else per step is an input
value refilled on a hit: tokens, positions, n-gram rows, and the **QSA plan,
which `QsaPlanInput` now recomputes from the `StepContext` on every
`set_input`** (it used to carry the build-step plan by value, which a retained
graph would have re-uploaded stale). The slot set covers the per-slot state rows
baked into the graph (DeltaNet, n-gram conv). Because nothing is padded, output
is **bit-identical** to the per-step rebuild (`test_qwen4_decode_graph_reuse`:
logits bitwise over 240 steps ×5 cases; CLI greedy 300 tokens and server
completions byte-identical at 1 K and ~32 K). The ceiling on the hit rate is
**50 %**, not the 75 % one might expect from "a block completes every 4th
token": `n_pool` grows by one at the completion, and the step after it `n_new`
drops back to 0, so the key changes at 2 of every 4 steps; with two streams out
of phase it is 0–25 %. (75 % would need the pooling subgraph to run every step on
the last block — an idempotent rewrite, same bits — which is not built: §12.)

**Server `--persistent-graph`** (default on for qwen4exp since 2026-12-22, off elsewhere): `run_batched_decode` goes
through `DecodeGraphCache` instead of its own reset/build/alloc/compute, on the
cache's dedicated scheduler. That scheduler is **reserved at startup**
(`reserve_decode_headroom` in `worst_case_reserve`: the worst-case decode, then
the same graph at eight depths just below it, aligned and staggered across
slots). Timing a miss (build 0.4 ms, `sched_alloc_graph` the rest) against the
main scheduler's showed two things: an unreserved scheduler regrows its buffer as
`n_pool` grows, and a scheduler reserved for the worst case alone still
**reallocates its whole Metal buffer on ~half of the misses**, because ggml's
allocator reallocates whenever a later graph's plan needs even a few KB more than
the buffer holds, and the plan of a smaller graph can (different live ranges).
Each realloc is ~1.5 ms; without the sweep a miss cost 3.0 ms to allocate
against 1.5 on the main scheduler, enough to make two concurrent streams (whose
graphs almost never hit) 6 % slower. With the sweep a miss costs what the main
scheduler's does, so a stream that never hits is neutral. The reserved buffer is
the feature's GPU cost (§10).

**Flash attention** (CLI/server `--flash-attn`, `DecodePolicy::AttnImpl` —
one field per phase, `attn_impl` for decode and `prefill_attn_impl` for
prefill): on **both prefill and decode** unless a caller scopes it (the lens
does, below), one `ggml_flash_attn_ext` replaces the whole
`kq` → `soft_max` → `kqv` chain *and* the V transpose — four Metal dispatches
per attention layer become one. On decode the recipe casts its mask to F16 once
per graph (Gemma 3/4 dedupe by window first); on prefill the mask is built per
layer inside the attention helper, so the cast lives there. `build_attn_mha`
refuses an F32 mask, naming the layer, and forwards softcap — ggml applies the
scale before the tanh clamp, our convention.

> **CORRECTED 2026-09-02 — "both prefill and decode" was not true of the CLI.**
> `cli/complete.cpp` called `run_prefill` ~40 lines BEFORE
> `set_attn_impl(AttnImpl::Flash)`, so on the `-p` completion path flash applied
> to decode only and prefill silently ran materialized attention, with no
> diagnostic. `cli/chat.cpp` had the same ordering for its system-prompt prefill
> alone (per-turn prefills come after, hence were always fine); **the server was
> always correct** (`enable_flash_attn()` runs at startup). Fixed by moving the
> arming to immediately after `create_forward_pass`. Measured on Qwen3-0.6B-Q8_0
> with a 2601-token prompt, interleaved A/B, cold run discarded: prefill
> **3546–3747 ms flash-off vs 3683/3636 ms flash-on before the fix — no win at
> all** — and **1940/2033 ms after**, ~1.83×. It surfaced only because a
> quantized KV cache, which only the flash kernel can read, aborted inside
> `build_prefill_graph`'s `ggml_mul_mat`. **Consequence for the numbers below:**
> any prefill figure taken through the CLI `-p` path before this date measured a
> no-op. Whether the 7%→55% range came from that path or from a bench binary is
> unverified — treat it as an inherited number until re-measured.

**Prefill is where it pays most**:
materialized attention is O(n²) in the prompt length, so the win grows from ~7%
at 756 tokens to ~55% at 3000 on attention-heavy recipes, and it is what keeps
prefill competitive at the 10K envelope. Token-stable, **not byte-identical**
(the softmax reduces in registers, in a different order), so
it is opt-in like `--persistent-graph`, and **every recipe supports it**
(`supports_flash_attn()`). An attention softcap (no recipe has one since Gemma 2 left) forwards to the kernel:
ggml pre-divides `scale /= logit_softcap` and computes
`logit_softcap*tanh(s*scale)` — the scale applied before the clamp, which is
our convention and HF's. **What flash is worth varies by an order of magnitude
across models — 4% to 33% of a decode step — and is not predictable from family
or layer count**; see §16–§17 of the gap ledger for the seven-model measurement
and why the obvious generalizations are wrong. Qwen 3.6 came almost free — it shares
`qwen35_family`'s layer body, so the recipe-side change was the F16 mask cast
and one flag on `Qwen35LayerCommon`. On the MoE hybrid only the 9 attention
layers change; the 36 MoE routers keep their own `SOFT_MAX` and the experts
their `MUL_MAT_ID`, untouched.

**Flash attention never materializes `kq_soft`**, the tensor the attention
taps read (§11). `DecodePolicy` scopes the implementation per phase
(`attn_impl` for decode, `prefill_attn_impl` for prefill), so a client can run
a flash prefill over a materialized decode; `DecodePolicy::is_attn_impl_coherent()`
states the pairing for a tapped decode, and `mark_attention_taps` fails loud on a
missing `kq_soft` node. Whether a client may use a flash prefill is that client's
decision, gated by its own data: the lens licenses it per model through its
drift gate (dense Qwen3.8 9B/27B pass, the MoE Qwen3.6-35B-A3B fails — expert
routing flips; see `qemmi-lens-server` `docs/architecture.md` §3). This server's
`--flash-attn` means flash in both phases.

**Speculative decoding** (CLI `--speculative [pld|mtp|suffix]`): drafts come
from an `IDraftSource` (`sampling/draft_source.h`) and are verified in one
batched pass (head slice off — verification needs logits at every draft
position); a first-token guard ensures draft[0] matches the token the sampler
actually chose. On mismatch the KV cache truncates (O(1) pointer move) and,
on hybrids, the recurrent state restores a pre-verify checkpoint and the
accepted prefix is re-fed (`feed_tokens`) — overwrite semantics can't rewind
(§9). Three draft sources, all sharing that one verify/rewind path:

- **PLD** (bare `--speculative` or `--speculative pld`; no model — the draft
  is a fixed-length n-gram match of recent output against the *prompt only*).
- **SuffixDecoding** (`--speculative suffix`, `sampling/suffix_decoding.h`;
  no model — generalizes PLD along the two axes an offline 110-session replay
  of the order-management DSL corpus showed PLD losing draft *availability*
  on: the haystack is the whole session (prompt + everything generated so
  far, capped to the most recent 8192 tokens — session output grows
  without bound, the cap keeps the per-step scan O(1) in session length,
  not persisted across sessions, see suffix_decoding.h for the rationale),
  and the match length is adaptive — tried longest first from 12 down to a
  floor of 2, a longer match standing in for higher confidence. Measured:
  62% hit rate vs PLD's 26%, 2.64 tokens/step vs 1.61. Draft width defaults
  to 4 (`--tune suffix-max-draft=K`) — measured worse at 8 on Gemma 4-12B, the
  opposite of the usual wider-batch-is-cheaper intuition.
- **MTP head** (`--speculative mtp`, depth `--tune mtp-max-draft=K`, default 1; on Qwen4 a different, stateful path: see "MTP head drafter and sampled guesses" below; Qwen 3.6 NextN:
  an extra trained attention+MoE block held out of the main stack, drafting
  recursively from the last position's hidden state via
  `models/i_mtp_draftable.h` on a private KV + dedicated scheduler; the
  hidden is exposed by an opt-in, default-off graph output). MTP is a
  capability of MTP-converted GGUFs, mirroring how vision is a capability of
  `--mmproj` — Qwen-only, as vision is Gemma-only. Status: **experimental, and
  measured a net loss** — 74–92% acceptance, ~2.7 tokens/step, **0.92×
  baseline** (28 vs 31 tok/s, Qwen 3.6 A3B Q2_K, M-series, 2026-09-11). The
  cause is *not* per-step dispatch overhead: that hypothesis was measured and
  refuted — graph build and CPU bookkeeping are 0–1% of the round, and the time
  is in real forward passes. Two structural reasons, both outside the head's
  control: (1) the MoE — verify costs ≈29 ms fixed + ≈9 ms/token, the fixed
  part being one full decode, because top-8 routing re-reads expert weights per
  token (`mul_mv_id` cannot share those loads; `mul_mm_id` needs `ne21 ≥ 32`);
  (2) the hybrid — DeltaNet's overwrite semantics cannot rewind, so a partial
  reject re-feeds the accepted prefix, 4.0 ms/token at depth 1. Ceiling with a
  free, perfect rollback: 1.07×. Deeper drafting is self-defeating (acceptance
  88/69/45% at depth 1/2/4 against rollback on 24/54/89% of rounds), hence the
  default of 1. Round breakdown in `note-mtp-step-breakdown.md`; measurements
  and the five speculative-machinery bugs fixed en route live in
  `plan-mtp-decode.md` §7/§9.

Emitted tokens are model-verified under the kernel path that computed them;
batch-shape numerical forks (§11) mean speculative-on is token-stable, not
byte-identical, vs speculative-off — true for all three draft sources, since
they share verification.

**Copy speculation (Qwen4, 2026-12-12; `--speculative suffix`, default off).**
A recipe with `ForwardPassBase::supports_copy_speculation()` does not use the
loop above; it uses `SpeculativeDecoder::copy_step` — **one forward pass per
step**. The token sampled last and not yet fed goes in with the draft,
`[p, d1…dn]`; each logit row is sampled by the request's own sampler, and the
next draft token is accepted iff the sample equals it (the sample is emitted
either way). A draft token is accepted with probability p(x) and a rejection
is distributed as p without x, so the output distribution is that of plain
decode **at any temperature**, with the same random stream (the legacy loop
above compares against the argmax only). A step with no draft is an ordinary
decode step on the ordinary path (persistent graph included).

*Draft source* (`sampling/suffix_path_draft`, SuffixDecoding's scored rule):
longest suffix match (2–64 tokens) among the last 1,024 occurrences of the
final bigram, then the most frequent continuation token by token, no longer
than the match and ≤ 15; searched over this stream (whole context) and over a
bounded in-memory store of earlier streams' outputs. On the user's recorded
Qwen Code chats draft-length control mattered more than the source (long fixed
drafts lose). The `--tune suffix-*` knobs override its defaults.

*Draft length by expected value* (`sampling/draft_value.h`; `--tune suffix-length=
value`, the default since 2026-12-13). A draft of d tokens is worth
(1 + E[accepted]) / cost(d + 1) plain steps. The most valuable prefix of the
path is proposed, or nothing if none beats 1.0. cost(K) is the measured cost of
a round (M5 Pro, 2026-12-25: 1.32 at K = 2, 1.57 at 4, 1.96 at 8, then 2.74 at 9
and 3.60 at 16: beyond 8 tokens a check is no kept graph, scores every word, and
ggml takes another kernel). So a draft of 8 or more is proposed only when it is
nearly sure. E[accepted] comes from a static table of measured acceptance by **region**
(thinking, answer text, tool call), matched suffix length, the path token's
share and whether more than one occurrence backs it: the path's own shares are
far too sure (one occurrence reads 1.0). The region is set by the latest
`<think>` / `</think>` / `<tool_call>` / `</tool_call>` / `<|im_start|>` id in
prompt ++ generated: no tokenizing, no state. Of the two sources the more
valuable draft wins. Offline replay (17 chats, 757 K output tokens,
leave-one-chat-out table): 1.51× against 1.48× for the cut below, 1.43× against
1.39× at an acceptance close to live, and 30% fewer wasted draft
tokens as recorded; **no live A/B yet**.
`--tune suffix-length=tau` keeps the earlier rule for that A/B: cut where the
product of the shares drops below τ = 0.6, the larger expected accepted length
winning between the sources. The table is one user's chats on one model:
re-measure with `~/qwenium-traces/tools/copyrate_value*` if either changes.

*Rollback is a deferred commit*, not a restore. `verify_tokens` runs the pass
with the DeltaNet and n-gram writes staged (`DeltaNetState::stage`: each
layer's recurrence inputs k, v, decay gate, beta and the conv history with the
new columns) and writes neither state; `commit_verified(keep)` runs the
recurrence alone over the first `keep` staged tokens from the untouched state
and windows the conv histories. KV is truncated by position. The QSA indexer
cache and the n-gram token history need nothing: both are addressed by row, and
a block completed by a rejected token is re-pooled when it completes again (the
prompt-end rewind's rule, §6). Measured: the commit costs 1.1–1.3 ms
(M5 Pro), against 2 ms of checkpoint/restore plus a whole re-feed pass (≥17 ms)
for the restore design. The state is current for whoever reads it, so nothing
that does (checkpoints, slot fork, chat prefix cache, interleaved prefill)
knows about speculation; a pass on a slot with an uncommitted verify throws.
Since 2026-12-24 a round on kept graphs has no commit pass (below); this commit
serves the other verify passes and the reads in between.

**The verify pass is capped at 16 tokens.** Above 16 rows ggml-metal runs the
dense weights through `mul_mm`, whose results differ from the narrower kernels'
by whole logit units on some positions (measured on Qwen4 at K = 17, against
both a plain prefill of fewer tokens and one-token steps). Numbers for this
path: `~/qwenium-traces/qwen4-copy-spec.md` (local).

**Kept check graphs (2026-12-23, always on for Qwen4).** The number of tokens to
verify is known only when the drafter has answered, so building and allocating
the pass (about 5,000 nodes) had the GPU waiting 1.4 ms in every round. A verify
pass of one slot now runs on a graph that is already there: `Qwen4ForwardPass::
run_kept_check` keeps 8 finished graphs (`models/kept_graphs`), refills the one
for this pass's shape and computes it. Two things make a shape come back:
- *Room to grow.* With exact sizes a shape repeats in 6 % of the rounds, because
  `n_pool` grows every 4 tokens and `n_new` changes with the place in the block.
  `make_qsa_plan(..., spare_step = 256)` rounds `n_pool` up to the next 256 blocks
  (1,024 tokens), masked for every token, and `n_new` up to the most blocks that
  many tokens can complete; a surplus one pools the first block again, into a row
  that never holds a key. The shape is then the number of tokens and the rounded
  length: on 198 K recorded rounds 97 % of the one-slot rounds find theirs.
- *Order (`patches/0012`).* ggml's Metal top-k wrote its picks in an order that
  depends on the length of the row, and the attention adds in that order, so
  masked blocks changed the rounding. The picks are now in column order; the set
  is the same. This moved Qwen4's rounding once against builds before it (every
  pass, prefill included). The only other user, the DFlash2 drafter's 16
  candidates per position, does not depend on their order.
Together a kept graph gives **the bits of one built anew at exact sizes**
(`top-k-order-tests`, `Qsa.RoomToGrowDoesNotChangeABit`,
`Qwen4CopySpeculation.KeptGraphsGiveTheBitsOfNewOnes`: two slots, partial commits,
a prefill and a decode step in between). Each entry has its own arena, typed inputs
and scheduler, so nothing else can invalidate it. The memory is taken once, in
`reserve_verify_staging` (the server calls it when copy speculation goes on, a
caller that does not gets it with the first verify): a check of 8 tokens at the end
of the context, 8 times; without that the first use of each graph cost 8 ms. Built
anew as before: passes of more than 8 tokens, several slots, contexts under 2,048
tokens (the row list is not full, the shape moves every block), expert streaming
(its scheduler hook), readouts and replayed routing. The server's
`[speculative]` line counts `kept_check_hits` / `kept_check_misses`.
Measured (M5 Pro 48 GB, AC, UD-IQ4_XS, DFlash2 drafter, `-c 131072 -s 2`, public
text, three seeds a start, the build before against this one with the same ggml,
alternating starts, text identical in all 21 replies): a round takes 30.4 → 28.7 ms
at 8.5 K (−5.3 to −6.0 % in four pairs) and 31.0 → 29.4 ms at 25 K (−5.2 %, one
pair); the first pair of each series, whose earlier start was cold, is left out.
193 MiB at `-c 131072`. Data: `~/qwenium-traces/fixed-plans` (local).

**Short list for the output matrix (2026-12-25, `--short-list FILE`, off without it; Qwen4).**
Every check multiplied each state with all 248,320 rows of the output matrix (417 MB,
1.58 ms) and handed all scores to the CPU, which looked for the best 20. With the flag a
kept check has a second form (`layers/short_list_head`): a small copy of the matrix gives
every word a rough score, the 4,096 best go to the matrix itself (`ggml_mul_mat_rows`),
and only those scores leave the GPU. The scores are the whole product's to 1.5e-5.
- *The small copy.* 768 of 2,048 directions, 4 bits a number. The directions are the ones
  that matter for states the model really has: with S the root of the states' second
  moment and W the matrix without its mean row, the main directions of S WᵀW S. They hold
  88 to 92 % of what sets words apart; the main directions of W alone hold 51 %. A 2-bit
  copy with all directions gains nothing: the arithmetic stays. Each word also has a margin,
  twice the size of the error its own row leaves: without it four of 24,205 places lost a
  word that could be drawn, three of them unnoticed.
- *The file* (111 MB) is made once per model file by `make-short-list`
  (`scripts/make_short_list.cpp`, macOS, about a minute; it reads example texts and stores
  nothing of them) and carries a fingerprint of the output matrix; `models/short_list_file`
  refuses it with any other (another quant of the same model included).
- *When a list is enough.* `Sampler::takes_lists`: temperature sampling with top_k 1 to 128,
  no grammar, no banned or pruned words, no repetition penalty (99 % of the daily tokens).
  Then `short_list_holds` (`sampling/score_rows.h`) asks for each row whether the lowest
  score that could be drawn lies at least 5 errors above the end of the list, both measured
  on the list. If one row says no, `IShortList::whole_scores` multiplies the states of that
  check with the whole matrix (one more small pass). A measured threshold, not a proof: in
  24,205 places it left no list that missed a drawable word unnoticed (the one that did had
  4.5), and in 9,720 places not used for choosing it, through the engine, none either; 0.3 %
  of them fell back (Persian, Chinese and German text 2.5 %).
- *The seams.* `IShortList` (`models/i_short_list.h`, optional like `IMtpHead`):
  `verify_tokens` is unchanged beside it. `SpeculativeDecoder::copy_step` takes `ScoreRows`,
  whole or listed; the sampler shapes both with the same code, so the same words and seed
  give the same draw. Several slots in one pass, passes of more than 8 tokens, contexts
  under 2,048 tokens and the CLI score every word as before; `--expert-cache-gb` refuses the flag.
- *Measured* (M5 Pro 48 GB, AC, UD-IQ4_XS, DFlash2 drafter, `-c 131072 -s 2`, public text,
  three seeds a start, the build before against this one with the flag, alternating starts):
  text identical in all 21 replies; a round takes 28.0–28.2 → 27.5–27.6 ms at 8.5 K (−1.6 to
  −2.7 % in three pairs) and 28.4 → 27.8 ms at 25 K (−2.1 %, two pairs), the cold first pair of
  each series left out (−4.1, −4.6 %); same memory to the GB. Rounds without a guess (one in nine
  here) are plain decode steps and gain nothing. Inside one process, whole matrix and list in
  turns, a check of 3 / 4 / 5 tokens takes 0.62 / 0.60 / 0.48 ms less on the GPU. The
  `[speculative]` line counts `listed_checks` / `listed_fallbacks`. Data: `~/qwenium-traces/short-list` (local).

**Commits that ride along (2026-12-24, on with the kept check graphs).** The commit
was a GPU pass of its own (0.8 ms) with the GPU idle behind it (0.4 ms), and nothing
before the slot's next check needs it. After a check on a kept graph
`commit_verified(keep)` therefore only moves the KV position and notes `keep`; the
slot's next kept check runs those words first. Each DeltaNet layer passes them to
`ggml_gated_delta_net_ext` as pending words (upstream's replay, kernel included, no
patch): the op replays `n_rep` of them, writes the state after THEM, and computes its
own words from there. The words live in `DeltaNetState::replay` (k, v, both gates, conv
columns), 8 fixed places per layer, so `keep` is an input value
(`graph_inputs/replay_rows_input`) and one graph serves every count, 0 included. The
n-gram conv does the same with its staging row.
- *Who else needs the state.* Between two checks the recurrent states are `keep` words
  behind the KV position. `Qwen4ForwardPass::settle()` is the old commit as a pass of its
  own. It runs before every other pass that touches a state or these buffers (prefill,
  decode, a verify built anew, a shared pass, another slot's check) and, through
  `DeltaNetState::set_before_access`, before any CPU read or write: checkpoint, restore,
  clone, clear, the conversation store. No caller has to know. A new reader that takes
  the tensors themselves (`recurrent_tensor`, `conv_tensor`) must settle first.
- *Same bits* as a commit after every check: logits and both slots' states
  (`Qwen4CopySpeculation.KeptGraphsGiveTheBitsOfNewOnes`, model-free
  `DeltaNetLayerTest.ReplayInTheNextPassEqualsACommitPerPass`).
- *Where the buffer writes stand matters.* The Metal backend runs no two writes to one
  tensor side by side, so a careless order gave the check 90 more waits and ate half
  the gain. In `build_deltanet_layer` each write stands next to a step that runs anyway
  (waits per check 1,417 before, 1,424 now).
- *Measured* (M5 Pro 48 GB, AC, UD-IQ4_XS, DFlash2 drafter, `-c 131072 -s 2`, public
  text, three seeds a start, alternating starts, text identical in all 24 replies): a
  round takes 28.7 → 28.0 ms at 8.5 K (−2.2 to −2.4 % in four pairs, the cold first one
  left out). At 25 K the pairs scatter (−5.8, +0.6, −2.0 %); both ways in turns inside one
  process: 26.6 → 25.9 ms per check and commit at 26 K. 19 MB more memory. The check
  itself is 0.4 ms slower, the commit pass of 1.1 ms is gone. Data:
  `~/qwenium-traces/second-line/ride-along` (local).

*Several decoding slots in one pass* (2026-12-13, approved; on by default under
`--speculative suffix`, `--tune no-multi-speculation` turns it off). The seam gains a
pair beside the single-slot one, `ForwardPassBase::verify_batch` /
`commit_batch`: 2..`max_verify_slots()` (Qwen4: 3, Muse: 2) requests of distinct slots,
**16 rows in total** — past 16 rows the kernels change exactly as for one slot
(measured: 24 rows, up to 2 logit off and a flipped token). The rows of all
slots go through one decode-style graph (tokens, positions, QSA plan and n-gram
rows are per row already); DeltaNet and the n-gram conv run one chain per slot
over its own rows. Staging is shared, by row offset and slot number
(`DeltaNetState::stage(dn_idx, group, row0)`); a slot with no draft is one row,
written directly and never committed. One commit graph settles all the drafting
slots. `SpeculativeDecoder::copy_step_batch` chooses the lengths **jointly**
(`draft_value::allocate`: tokens in order of acceptance probability, the prefix
with the most tokens per unit cost, against the batched step's
`slots / batched_cost`), each slot then walks its own rows with its own sampler
(exactness is per slot, as above) and keeps its own count; if nothing is worth
drafting nothing runs and the batched path takes the step. It needs
value-chosen lengths (`--tune suffix-length=tau` keeps the sole-slot rule). The
drafter keeps one stream index per slot and one shared store. Costs in one-slot
plain steps: two slots 1.40 at 2 rows (the batched step), 1.84 at 4, 2.30 at 8,
3.42 at 16; three slots 1.76 at 3, 2.39 at 6, 3.30 at 12, 3.77 at 16 — the
price over a single-slot pass of the same width is the per-slot DeltaNet chain
(joint projections would remove part of it; not built). Numbers and gates:
`~/qwenium-traces/qwen4-copy-spec-multislot.md` (local).

*Measured* (Qwen4 UD-Q2_K_XL, M5 Pro, 2026-12-12; code edit / prose): greedy
1.75× / 1.08× at 1 K and 1.44× / 1.05× at 30 K; at temperature 1 (what the
agent sends) 1.58× / 1.07× and 1.08× / 1.02×. Each token beyond the first in a
verify pass costs 0.15–0.2 of a decode step (0.32 for the second). Gemma
recipes are untouched; a pure-attention recipe implements the seam with a
position move, as Muse does.

*The drafter for two slots at once* (2026-12-29; on where the guess profile holds
`shared_check_ms`, today Muse's). Each slot chooses between copy and the drafter as a sole
slot does (`HybridDraftConfig::shared`, `HybridDraft::propose_valued`), one drafter pass
after the other; the lengths are then chosen over both slots at the measured prices
(`PriceList::shared`). Without the list, Qwen4 included, several slots copy only, at the
built-in prices, as before. Muse Glimmer, M5 Pro, High Power Mode: a pass over two chats
costs 71 ms with one token each, 90 to 93 with 3 to 8 tokens in all, 138 and more from 9 on;
a check of its own for each chat would be 87 + 87. Two chats through the server, 300 tokens
each, temperature 1: **14.3 → 19.7 tok/s each (+38 %)**, 2.7 tokens a pass. Beside a request
that may not guess (a grammar) the chat gains too (12.8 → 16.8) and the other one writes a little
slower (14.2 → 13.1), because it waits for the longer passes. Greedy replies are the same alone
and together (two chats, and a forced tool call beside a chat).

### Drafter speculation (Qwen4, 2026-12-17; Muse Glimmer, 2026-12-29; `--speculative dflash --draft-model`, default off)

Copy speculation plus a **DFlash2 drafter**: a 5-layer model (hidden 2048,
window 2048) that guesses up to 7 tokens in one pass, for the steps where
copying has nothing worth verifying. Nothing in `copy_step`, `verify_tokens`
or the commit changed: a guess is accepted only when the request's own sampler
draws it, so the output distribution is that of plain decode. Server only; the
CLI refuses the mode by name. Off means off: no node, no memory, and output
and graphs identical to a build without the feature (gated node for node).

*Target side* (`models/i_feature_taps.h`). The drafter's context is not tokens
but the target's hidden features at the committed positions: for Qwen4 the
mixed attention input (`HcMix.mixed`) of the layers the GGUF names (20, 24,
28, 32, 36), which the file declares as `dflash.target_feature_tap =
attn_input`. **The residual stream also "works" and halves the gain silently.**
A file without the key means `layer_input` (the format's default, Muse's drafter);
Qwen4 offers no such tap, so there it is refused by name. Every pass
(prefill chunk, decode, persistent decode, verify, verify_batch) writes its
rows into the slot's ring (§9); nothing is read back to the host. A recipe
that offers no tap is refused by name; for a Gemma recipe `layer_input` would
be its residual stream (not implemented).

*What a drafter file may say* (`check_dflash2`): its tap; whether the rows of a
block see only the rows before them (Qwen4's) or all of the block (`causal` false or
absent, Muse's); the block it was trained on, 8 or more: a pass always runs 8 rows,
the pending token and 7 blanks (Muse's was trained on 16). A vocabulary without
Qwen's marker tokens has one region for the copy table, text.

*Drafter* (`models/dflash2_drafter`). Own weights, scheduler and graphs (never
the main graph's). It projects the feature rows not yet projected into its
layers' K/V (in passes of at most 256 rows; the last pass is built into the block pass's graph, so a
round submits one graph, not two), then runs one pass over
`[pending token, MASK x 7]` with the target's embedding and output head; each
sublayer passes a two-tap convolution along the block whose coefficients come
from the row. A low-rank selector scores neighbouring candidates and the host
walks the best path, giving each guess a probability. The file is checked
against the target's metadata before the target's weights load.

*Short head* (`ShortHead`, 2026-12-23). A guess scores only the rows [0, 98,304)
and the last 512 of the target's output head (views; an I32 table with the
drafter's weights maps rows back to ids), not all 248,320: the ids are ordered
roughly by how common a token is, special tokens last, and the whole head was
half of what a guess read. A token outside costs a guess, never a wrong token
(the target verifies with its whole head). Text whose tokens lie further back
(Chinese, Persian, German) needs the rest: when the pending token is outside,
the slot's next 16 guesses score the whole head. A vocabulary of at most 98,816
tokens is always scored whole. Measured (M5 Pro, UD-IQ4_XS): 4.55 → 3.40 ms per
guess, right guesses in a row 2.782 → 2.784 (1,290 positions, each guessed both
ways), server round 32.0 → 31.1 ms with the same guesses and text; 99.8 % of the
tokens of real agent sessions are inside. On the three languages the short head
alone would halve the hits (1.02 → 0.52); with the switch they are unchanged.

*Short list for a guess* (2026-12-25, with `--short-list`, no flag of its own). The
small copy of the output matrix that serves the checks (above) also picks the
words of a guess: rough scores for the rows [0, 98,304), or for every row while a
guess scores the whole head; the best 1,024 a blank meet the head itself, the last
512 rows always do, and the best 16 of these go to the selector as before
(`build_guess_words`; `Dflash2Drafter::set_short_list`, before `reserve`, so the
server loads the list first). No margins, no self-check and no fallback: a missed
word costs a guess, never a token. The directions were learned from the target's
states, not the drafter's: directions of its own would save another 0.07 ms and
need a second file. Measured (M5 Pro, UD-IQ4_XS, 1,881 positions, each guessed both
ways): 3.44 → 3.10 ms per guess, 4.37 → 3.37 ms with the whole vocabulary, right
guesses in a row −0.16 %. Through the server (the build before against this one, both
with the flag, alternating starts, 8.5 K, three seeds a start): 27.54 → 27.18 ms a round,
−0.5 to −1.9 % in five pairs (mean −1.3 %; the cold first pair, −3.8 %, left out), text
identical in all 18 replies, same memory. `--draft-sampling sampled` was not measured.
Data: `~/qwenium-traces/drafter-list` (local).

*Choosing* (`sampling/hybrid_draft.h`). Copy first, by value as above; a copy
draft worth **2.2** plain steps or more is used as it is (1.6 until 2026-12-25 and
with sampled guesses). Otherwise the drafter
runs, its probabilities become acceptance through a measured table (guess 1,
2, 3+ by the drafter's own probability), and the step takes the most valuable
of copy, drafter and nothing, with the drafter pass (0.2 plain steps; 0.3 with
sampled guesses) counted in every choice. The acceptance table was measured on 16
prompts, one drafter file: re-measure with `tests/perf/hybrid_gate` (arm `calib<θ>`)
for another. The round costs and the two numbers were renewed on 2026-12-25: eight of
our own Qwen Code task chats (7,232 words of the model's own, up to 26 K tokens deep), the
same given text written by the engine with the old and the new numbers, 94.6 → 96.1 tok/s
(+1.6 %; per chat −0.7 to +5.3 %, seven of eight faster). Knowing the request's random
numbers before the guess, and dropping wrong guesses half-way through a check, were worked
out on the same chats and are not built (+0.3 to 0.4 %, under 3 %). Data:
`~/qwenium-traces/early-judge` (local).

*Second options* (`sampling/guess_tree.h`, Muse; §1 has the numbers). The drafter's pass leaves 16 candidates a place and a score for
each pair of neighbours (`GuessLattice`); a table from the profile (`OptionOdds`: place, rank, sureness) turns them into chances, and
the best ones are taken until the price list says stop. A draft then carries `parent`, the token each one follows; sorted by chance,
every prefix is a tree, so `draft_value::allocate` and the caps work on it unchanged. Asked for only through
`DraftContext::options`, which `copy_step` sets when it is given a `BranchPass` (`copy_step_batch`: a `CommitPathsFunc`). Not with
`--draft-sampling sampled`. Qwen4 has no such pass: a recurrent state follows one row.

*Limits.* A sole decoding slot, or two with a measured price (above; else 2+ slots copy only);
grammar and banned-token slots do not speculate, as before. A rewound slot
(beyond the ring), a forked or a restored one starts with few or no features
and drafts worse until the ring refills.

*Measured* (M5 Pro, temperature 1, hybrid over copy, 95% intervals over
prompts): 1.18× [1.09, 1.29] and 1.22× [1.13, 1.33] on two prompt sets,
**1.12× [1.09, 1.16] on 12 recorded Qwen Code chats** (61.8 → 69.2 tok/s).
The drafter pass costs 4.7 ms, the taps nothing measurable. Through the
server on the first prompt set: 64.7 → 82.0 tok/s, 1.27× [1.18, 1.36]. A
forked or rewound slot kept the drafter's acceptance (0.55–0.56 against
0.55–0.58) at about 9% fewer tokens per step; a slot restored from disk,
0.53–0.57 at 2.2–2.3 tokens per step against 2.4–2.6.


**Guess profiles (2026-12-26, `--tune guess-profile=FILE`, off without it).** What a check of k
tokens costs depends on the machine, the model file, the short list and whether the experts are
streamed. The prices are a value that is handed to both draft sources (`draft_value::PriceList`);
the built-in one (`kQwen4Prices`) is of UD-IQ4_XS with `--short-list` on an M5 Pro, and the server
says in its log when chip, experts or short list are others. A profile (`server/guess_profile`,
JSON) holds another setup's own: 16 check times, the drafter pass, optionally the drafter's
acceptance table, and what it was made for (fingerprints of the model and drafter files, chip,
expert cache, short list). It is refused for anything else, field by field. Not in it: the copy
table (`kQwen4Accept`, the client's habits) and the prices of a pass shared by three slots. Optional
since 2026-12-29: `shared_check_ms`, a pass over two slots by its 2 to 16 tokens; with it the drafter
guesses for two slots at once. Optional since 2027-01-01: `option_odds`, how often the drafter's first, second, third and later
candidates are right; with it a check may hold second options (above). The tool counts them on the given texts. The tool measures it for a recipe that checks two slots and builds its
plain step anew (Muse; Qwen4's runs a kept graph and stays with the built-in list).
`make-guess-profile` (`scripts/make_guess_profile.cpp`) measures one: the number of guesses a round
gets is drawn, not chosen, because times taken from the engine's own choices mix the price of a
guess with the kind of text.
*Q8_0 with `--expert-cache-gb 16`* (M5 Pro, AC): 1 / 4 / 8 / 16 tokens cost 40 / 84 / 121 / 256 ms
= 1 / 2.09 / 3.02 / 6.37 plain steps (built in 1.57 / 1.96 / 3.60), a drafter pass 0.10 (0.2). The
same given text written at both price lists in turns, four of our own task chats, about 4,200 tokens:
**+3.1 % [+0.5, +5.8]** (90 %), 2.9 → 2.0 guesses a round. A trial of 2026-12-21 (103 experts per
layer, prices of whole runs of right tokens: 8 / 16 tokens 2.2–2.7 / 4.2–4.9) had found no gain.
UD-IQ4_XS without a profile: the same replies as the build before. Data:
`~/qwenium-traces/guess-profile`, `~/qwenium-traces/q8-price` (local).

### MTP head drafter and sampled guesses (Qwen4, 2026-12-19; `--speculative mtp`, `--draft-sampling`, default off)

*MTP head.* Qwen4's GGUF carries the NextN block (`blk.<n_main>`): one QSA
attention block + the MoE FFN, fed by the embedding of a token and the trunk's
hyper-connection residual of the row before it, then the shared output head.
`IMtpHead` (`models/i_mtp_head.h`) is the seam: stateful (a cursor of valid head
rows per slot, a catch-up, a step), unlike the stateless `IMtpDraftable` of
Qwen 3.6, whose head reads one hidden row and keeps a private KV for one call.
A Gemma-style assistant drafter (target hidden + its own KV) would fit the same
shape; not built. `Qwen4ForwardPass` implements it (`qwen4_mtp.cpp`), only after
`enable_mtp_head`; off, no node is added to any graph and no memory is held: the
server and the CLI leave the head's weights in the file unless `--speculative mtp`
asks for them (`Model::set_load_mtp_head`, §5).
- *State kinds.* Head K/V (`n_slots × ctx`, the trunk's K/V type) and the head's
  indexer cache (**F16**, as the trunk's; append semantics, addressed by row),
  and a **residual ring**: a `FeatureRing` of F32 rows (32 KB a row, 4096 rows a
  slot) that every trunk graph (prefill chunk, head-less chunk, decode,
  persistent decode, verify, verify_batch) writes with one `set_rows`; nothing is
  read back. Head row p is
  (token at p, residual of row p−1); tokens come from `NgramHistory`.
- *Own graph arena and scheduler* (`GraphArena::swap` and a swapped typed-input
  set around a head pass), so a head pass never resets the trunk's retained
  decode graph.
- *Cursor.* Per slot, `valid` rows (and `first`, where a start past missing
  residuals began). A rewind, clear or restore lowers it. `advance_cache` catches
  the head up after every chunk of more than 16 rows (so prefill, interleaved
  prefill and `feed_tokens` keep it current); the server catches up a slot whose
  lag reaches 1024 rows (`mtp_keep_up`) before its next step, and before a store
  capture. Where the ring no longer holds a residual the head starts later: it
  drafts worse, never wrongly (the trunk verifies every guess).
- *Checkpoints and forks.* `save_checkpoint` keeps the residual of the last row
  with the recurrent states; a prompt-end rewind and a fork put it back after the
  position is set. A fork copies the head's rows (`clone_slot`).
- *Conversation store.* With the head on, `snapshot_kv_caches()` lists the
  head's two caches after the trunk's, so a node's rows span them and the compat
  header's path tag differs: a node written with the head is refused without it
  and the other way round (without the head the list, header and nodes are
  unchanged). The node's state ends with the trunk's last residual and a flag
  byte. `--prefix-cache` is refused with `mtp` (its blobs do not carry the head).
- *Drafter.* `MtpHeadDrafter`: the head's top 20 candidates; match rule = the best
  one; depth by `--tune mtp-max-draft` (qwen4exp default 2, 1..4): a deeper pass only
  if the first position's top probability is ≥ 0.85. It stops at the context's
  end. Behind `HybridDraft` like DFlash2: copy first (θ 1.3), the head when copy
  is poor, valued with a pass of 0.2 plain steps (0.127 at depth 1).

*Sampled guesses* (`--draft-sampling sampled`, with dflash or mtp). A drafter that
draws its guess x from its spread q (softmax of its candidates at the request's
temperature, its own generator) hands the spread to `copy_step`
(`SampledVerify`): x is kept with probability min(1, p(x)/q(x)), p the sampler's
final distribution (`Sampler::final_distribution`, the numbers `sample()` draws
from, after temperature, top_k, top_p, min_p, penalties and bans); otherwise the
token is drawn from max(0, p − q), normalised; after a full accept the bonus
token is drawn from p. The emitted stream has plain decode's distribution (tested
statistically, with a biased control). Copy drafts and temperature 0 keep the
match rule. **The rule that keeps it exact:** the choice between copy and drafter
and the draft length never read a drawn token. `HybridDraft` values a drawn guess
by `plan`, the drafter's most likely path's confidence, which the model state
alone decides; a deeper MTP pass depends only on the first position's spread.
Reading a drawn token's own probability, or a later spread conditioned on it,
would bias the output (the first-spread rule costs a rougher second-token
estimate). The drafter's draws use their own generator, one per slot, seeded at request start
from the request's `seed` (mixed with a constant, so it is not the request's
stream; random without one); the verifier's uniform draws use the request's. A
seeded request therefore reproduces on a cold prefill while it is the only one
decoding (checked on fresh servers for both drafters); two slots decoding batch
differently, and a repeat through the warm cached-prefix path can differ in the
last bits of the logits and so in the text, with `match` as well (seen on
`dflash.match`). Its text differs from `match`'s.
`server/sampled_verify.h`: under sampled verification p is all on the token a
`SnapshotOpener` forces, and the opener advances once per emitted token. Tables
(per drafter and rule, measured on UD-IQ4_XS, M5 Pro, 2026-12-19, 16 synthetic
prompts, 2 seeds) are constants in `hybrid_draft.h`; `dflash` with `match` keeps
the shipped table and numbers. Gate numbers on the same sets (ratio to copy
alone, 1 seed, noise about ±4%): DFlash2 match 1.27, DFlash2 sampled 1.20, MTP
match depth 2 1.11–1.14, MTP sampled depth 2 1.18–1.23. On 3 real conversations
(partial, not a verdict) MTP stayed below DFlash2 match (0.93×). The head costs
about 6% extra prefill.

---

## 6. Dataflow 2 — a server request

(`--expert-cache-gb` serves a MoE model whose experts do not fit: one expert cache
for all slots, §5. Without the flag nothing here changes.)

**Flags (2026-12-21; `server/server_options`; contract changed 2026-12-22).** One table has a row per flag:
value type and range, `--help` text, the flag it needs, the flag it excludes,
whether `--embed` allows it. Every check that needs no model runs from it before
a model loads and names the flag, what was expected and what was given; a value
out of range is refused, never clamped (`--slots` is 1..10). Rules that depend
on a flag's value (`--draft-model` and a `--speculative` mode, a quantized
`--kv-type` and `--flash-attn`, `--fast-compaction` and `--conv-store` with
`--no-chat-prefix-cache`) are written out after the table. Checks that need the
GGUF stay in the model adapter. Four rules of the contract (stage 5 of the server
refactor, decided D1–D4 on 2026-12-22):
- **Defaults.** The chat prefix cache is on for every model (`--no-chat-prefix-cache`
  turns it off; `--chat-prefix-cache` is accepted and changes nothing). The persistent
  decode graph is on for `qwen4exp` only, where it is bit-identical
  (`ServerOptions::use_persistent_graph(architecture)`; `--no-persistent-graph` turns
  it off, `--persistent-graph` turns it on for any recipe that supports it, token-stable
  there). `--draft-model FILE` alone means `--speculative dflash`; with any other
  `--speculative` mode it is refused.
- **`--tune name[=value]`** (repeatable) holds 13 knobs that help to find a bug and that
  nobody needs daily: `pld-ngram`, `pld-max-draft`, `suffix-max-match`,
  `suffix-min-match`, `suffix-max-draft`, `suffix-max-indexed`, `suffix-length`,
  `mtp-max-draft`, `no-multi-speculation`, `prefill-decode-steps`,
  `no-prefill-interleave`, `no-slot-fork`, `slot-checkpoints`. They are a second table
  of the same rows (same ranges and meanings, checked before the load); a switch takes
  no value; an unknown name is refused and the valid ones are listed. Adding a knob is a
  row there, not a flag.
- **Removed or moved flags are refused, never ignored.** An old flag names its replacement
  (`--slot-checkpoints: moved, use --tune slot-checkpoints=N`).
- **Kept explicit on purpose:** `--conv-store` and `--token-log` (they write conversation
  tokens to disk) and `--fast-compaction` (made for one client).
`scripts/serve-qwen4.sh` holds the daily Qwen4 command with its paths.

**Removed 2026-12-22 (D1): the warm conversational server.** `--conversational`, the
chat `conversation_id` field and `DELETE /v1/conversations[/{id}]` are gone, with the
scheduler's conversation registry (~330 lines). The chat prefix cache does the same
job without a handle: the client resends its history and the server reuses the
slot's KV. A request that carries `conversation_id` is a 400 that says so; it is not
ignored. The trace route `conversational` no longer exists.

**Life of a request in the scheduler (2026-12-21).** Placement is two steps.
*Decide*: `slot_choice::place` (pure: the slots' token streams, checkpoints,
ages) names the route and the slot; the server then lets the conversation store
override it with a longer chain on disk. *Carry out*: one short `carry_*`
function per route. Every accepted request ends in one place,
`InferenceServer::end_request` (finish reason, log and trace lines, token queue,
counter); `deliver_token` alone decides that a reply is complete, so a new
completion rule (a bound at the context edge) goes there.

The server is two classes of thread with exactly two lock boundaries:

- **N HTTP threads** (httplib): parse the request, push it onto a
  `RequestQueue`, then block streaming tokens back off a per-request
  `TokenQueue` as SSE. A failed `sink.write` (client disconnect) sets the
  request's atomic `cancelled` flag.
- **Stream heartbeat (2026-12-13; `server/stream_heartbeat.h`).** A stream that
  has written nothing for 15 s (queued, prefilling, a tool call held back)
  writes a chunk that says nothing: `delta: {}` with a null `finish_reason` on
  chat, `text: ""` on completions. It is a data event because a client's idle
  timer counts chunks: Qwen Code 0.29.9 aborts after 240 s without one, and its
  SSE decoder drops comment lines before that timer. It does not extend the
  client's cap on a whole stream (900 s there). While waiting, the handler also
  checks the socket every second (`sink.is_writable()`); a client found gone,
  or a heartbeat that cannot be written, sets `cancelled`, which ends a
  prefilling request at the next chunk boundary (kept, below) and a queued one
  when it is popped.
- **One inference thread**: the only thread that touches the model. It assigns
  queued requests to **slots** (a fixed pool; `slot_id` is both the pool index
  and the KV cache's batch-axis index), prefills them, then loops on
  **batched decode** — one forward pass computes the next token for *all*
  active slots. Concurrency is batching, not threading. A text prefill runs one
  chunk per turn, followed by decode steps ("Prefill interleaved with
  decode" below).

The engine seam is dependency-inverted: `InferenceServer` holds no reference
to the model or ggml — it calls `std::function` callbacks (`prefill`,
`batched_decode`, `clear_slot`, `tokenize`, `speculative_decode`,
`speculative_eligible`, `slot_fork`, `prefill_begin` (interleaved prefill), `turn_text` (fast compaction), …) wired at startup. The shared vocabulary across the
seam is `slot_id` + token vectors, which is what makes the queueing/slot logic
unit-testable with fake engines. The two speculative callbacks
(`InferenceServer::set_speculative_decode` / `set_speculative_eligible`) are
new to this seam — see below.

Production edges, all converging on the same slot-release path: full queue →
503; cooperative cancellation checked once per decode step or prefill chunk; per-request timeout
over the time the request is charged (below);
fail-loud rejection of oversized prompts; on stop (SIGTERM / SIGINT) every
in-flight and queued request ends with a 503 "server is shutting down", and a
submit after stop is refused the same way. The port is bound before the model
loads, without `SO_REUSEPORT`, so a busy port is a fail-loud exit naming it,
not a second listener. `--host` (2026-12-16) sets the IPv4 address, default
`0.0.0.0` (every interface; the server has no authentication), `127.0.0.1` or
`localhost` for this machine only; other names and IPv6 are refused. macOS lets
`127.0.0.1:P` and `0.0.0.0:P` be bound by two servers at once, so the port is
also asked whether it already answers before the bind (`server/listen_address`). Per-slot sampler state (temperature, top_k, top_p,
min_p, repetition_penalty, seed) and per-slot GBNF grammar are honored on the
server path.

**Sampling defaults (2026-12-11).** A chat or completions request that leaves a
sampling field out gets, per field and independently: its own value, then the
GGUF's recommended value, then the built-in (`sampling/sampling_defaults`, pure
and unit-tested). The GGUF values are the optional keys
`general.sampling.temp` / `top_k` / `top_p` / `min_p` (what llama.cpp's
converter writes and its server adopts), read once at load from `raw_kv`; a key
of the wrong type fails the load (the loader refuses a FLOAT64/UINT64 value
rather than skip it into "absent"). Built-ins: temperature 0 (greedy), top_k
40, top_p 0.95, min_p 0.05 (llama.cpp's), repetition_penalty 1 (off; the old
hidden 1.1 is gone). An explicit `temperature: 0` is always greedy, and a model
with no sampling keys still decodes greedily when temperature is absent. Why: Qwen
advises against greedy decoding (it loops — a 14.6 K-token runaway was seen), and
Qwen Code leaves `temperature` out of its main-turn requests, so the server's
default *is* the agent's sampling. **This changed the contract** (greedy-by-
default → model-recommended on Qwen4, Qwen3.6, Gemma 4, which carry the keys);
`--no-gguf-sampling` restores greedy-when-absent and drops min_p to 0, keeping
the repetition-penalty change. The startup line `Sampling defaults: source=gguf
temp=… top_k=… top_p=… min_p=…` (or `source=builtin`) and the per-request
`--request-trace` fields (`temperature`, `top_k`, `top_p`, `min_p`) show what
was really used. Caveats: min_p/top_p run on the temperature-scaled
distribution (llama.cpp applies temperature last — identical at the recommended
temperature 1.0); the decode loop passes the sampler no token history, so a
request `repetition_penalty` acts only on the first generated token; and with
`--speculative`, drafts are accepted against the argmax, so a sampled slot is
sampled only at the first token of each speculative step (not Qwen4's copy
speculation, §5, which samples every row).

**Runaway guard (`--no-repetition-guard` turns it off; 2026-12-10).** Qwen
Code sends `max_tokens` 32768–64000, so a generation that falls into a loop
ran to the timeout, then 300 s (14,619 tokens of one repeated block in the
2026-12-08 trace). `deliver_token` — the one place every path (first token,
batched, speculative) delivers through — checks every 64 generated tokens
whether the generated tokens (never the prompt) end in one block of
1 ≤ p ≤ 512 tokens repeated back to back at least 8 times over at least
2048 tokens (`InferenceServer::tail_is_verbatim_loop`; code repeats
legitimately, hence the high bar). A hit ends the request with internal
finish reason `repetition`: `[server-stop] … reason=repetition`, a trace line
with `finish:"repetition"`, and its own outcome counter `requests_repetition`
(`/health`; the accounting invariant is received = completed + cancelled +
timed_out + repetition + failed). The client sees `finish_reason: "length"`
(`client_finish_reason`, applied at every finish_reason site in
`http_server.cpp`): the answer was cut off. Tokens already streamed stay
streamed. The slot's KV is released like any other finish.

**The request timeout charges the steps a request takes part in (600 s since
2026-12-25, 300 before: a full reply of 32,768 tokens takes ~380 s; 2026-12-13).** `InferenceRequest::charged` is added up by the inference thread,
and `request_timed_out` is `charged > Config::request_timeout`. Charged:
placing the request on a slot (restore, fork copy, and the whole of a
monolithic prefill: image, `--prefix-cache`,
`--speculative`; not Qwen4's copy speculation, which interleaves), its own
prefill chunks, and every decode step it is in (batched, speculative or copy
speculation). Not
charged: the queue, other slots' prefill chunks and monolithic prefills, and
the loop's bookkeeping. Before this, the timeout measured the age on the slot,
and two cold prefills (81 K and 61.5 K tokens) cut two decoding requests at
1,427 and 917 tokens that had had little of the GPU (2026-12-12).
- A batched decode step is charged **in full to each slot in it**, not 1/n: a
  step's cost grows with the batch, so neighbours still spend some of a
  request's budget (bounded by `max_slots`), but a runaway generation is not
  given n times longer for having company.
- **There is no wall-clock bound.** Every admitted request is cut after 600 s
  of its own steps, so slots turn over and the FIFO queue drains. The one wait
  without a bound is a long prefill behind a continuing stream of shorter ones
  (shortest-remaining-first, above). A non-streamed client that gave up is
  noticed only at the reply, so its request can run on for nobody, up to its own
  600 s.
- The clock is `Config::awake_clock` (default `awake_clock_now()`:
  `CLOCK_UPTIME_RAW` on macOS, `CLOCK_MONOTONIC` on Linux — both stop while
  asleep). `std::chrono::steady_clock` keeps counting through system sleep on
  macOS, so a lid closed for longer than the timeout used to time out every request in flight
  (four with `elapsed` 920–1093 s on 2026-12-09).
- `[server-stop]` prints `elapsed=` (wall), `awake=` (on a slot, asleep time
  excluded) and `charged=` (what the timeout used).

**How a timeout reaches the client.** `finish_reason: "length"` on both
completion routes, streamed or not; a timeout during prefill is a 200 with
empty text and that reason (`client_finish_reason`; the log, the trace and the
stats keep `timeout`). The client has to know the word: Qwen Code 0.29.9 maps
an unknown reason to `UNSPECIFIED` and takes the cut reply as complete, while on
`"length"` it says the reply was truncated and continues it. This reverses the
2026-11-19 choice to send `"timeout"`. A streamed `/v1/completions` ends with a chunk
carrying `finish_reason` (and a failed one with an `error` event) before
`[DONE]` (`server/reply_end.h`; until 2026-12-13 it sent neither, so a cut
reply looked complete). A tool reply cut **after** a complete call still
reports `"tool_calls"`; one cut inside a call is the 502 / `tool_call_error`
below, whose message ends "(the reply hit the request timeout)", the one place a
client still sees which limit cut it.

**Warm paths.** Prefill is the dominant repeated cost in this workload, so the
server has two KV-reuse mechanisms (the chat prefix cache on by default, the disk one opt-in; a third, `--conversational`, was removed 2026-12-22) — kept separate
on purpose (revisit before adding a fourth):

| Flag | What it reuses | Contract |
|---|---|---|
| `--prefix-cache <dir>` | A fixed system-prompt block, from disk (`prefix_library`), across restarts | transparent **on dense models only** (see below); hash- and version-gated |
| chat prefix cache (on; `--no-chat-prefix-cache`) | The longest strict-prefix of a slot's retained KV, in RAM, across requests — or, failing that, the slot's retained stream up to the deepest saved **checkpoint** below the new request's common prefix (prompt end, end of the system prompt, every 16384 tokens, reuse boundary: `--tune slot-checkpoints=N`, below) | transparent **on dense models only** (see below); hybrid-safe (a rewind goes only to a checkpoint whose recurrent state was saved); hits on thinking models since 2026-12-06 (P5, below); a request that forks a still-decoding conversation copies its prefix instead of prefilling cold (slot fork, below; `--tune no-slot-fork` turns it off) |

**"Transparent" is a DENSE result, and the qualifier is measured, not
cautionary.** A warm hit is numerically one prefill boundary: the leading tokens
were written to KV by an earlier request at that request's batch width, the
suffix is prefilled now. On a dense stack that perturbation is ~1e-4 and moves
nothing — 0 of 15 documents, token-identical. On an MoE stack it lands on
`top_k`, which is an `argmax` with no margin, so it changes *which expert runs*.
Measured on Qwen3.6-35B-A3B (2026-09-16): 6.08% of routing decisions flip at a
system-prompt-sized boundary, and turning `--prefix-cache` on changed the answer
for **2 of 3** documents on the shipped server, against a clean control (two
flag-off processes agree byte-for-byte). `tests/smoke/server_text_cache_smoke.sh`
passes on that model because its gate compares a cache hit against a cache miss
*with the flag on* — snapshot fidelity, which holds — and never compares flag-on
against flag-off. Full measurement and the three options:
`note-moe-cache-transparency.md` (local). Until one is
chosen, treat both caches as dense-only.

A third mechanism, `--conversational` (reuse an *answer's* KV through an explicit
`conversation_id` handle; warm ≠ cold by construction), was removed on 2026-12-22:
the chat prefix cache covers the use without a handle, and no client used it.
(`plan-warm-conversational-server.md` (local) is the
record.)

**Prompt-end checkpoint (P5, 2026-12-06).** Until P5 the second reused a slot
only if the new prompt extended its whole retained stream — the generated
reply included. A client re-sends that reply as text, which on a thinking model
never re-tokenizes to the generated ids (and the generation prompt's empty
think block is not re-rendered at all), so agent loops missed every turn: a
65 K Qwen4 conversation re-prefilled 65 K tokens per turn (~75 s). Now every
warm-text prefill saves the slot's recurrent state `kCheckpointTail` = 4 tokens
before the prompt's end (llama.cpp's server does the same, PR 20288: Qwen's
`<think>\n\n</think>\n\n` and Gemma 4's empty thought channel are 4 tokens
each). A request that extends that prompt — not the reply — restores the
checkpoint, cuts the KV back with `set_cache_pos` (append-semantics rows are
just rewritten) and prefills the re-rendered reply plus the new turn. The
answer *is* re-read from history, as a cold prefill would, so this stays a
cache and never a semantics change. Seam:
`ForwardPassBase::checkpointed_states()` lists what a rewind cannot get back by itself
(Qwen4: DeltaNet + the n-gram conv; Qwen 3.5/3.6: one; Muse: its window rows; Gemma: none,
so its rewind is `set_cache_pos` alone); the server integration owns the
checkpoint ids, keyed by BOS-free position (`InferenceServer::set_prompt_checkpoint`). Cost: one
recurrent-state copy per slot in host RAM (~66 MB on Qwen4), and the prompt's
last 4 tokens run as their own small graph. Measured (M5 Pro): a 4-turn chat
over a 65 K document on Qwen4 — turns 2–4 in 2.4–3.8 s instead of 71–83 s;
turns 2–3 identical to flag-off, turns 1 and 4 split late in the thought at
llama.cpp near-ties (0.430/0.317, 0.236/0.138; the warm token is llama.cpp's
top-1 both times). `server_chat_cache_smoke.sh`: Qwen 3.5-0.8B 0 → 3 of 3
warm hits, Gemma 3 1B 3 of 3, answers byte-identical to flag-off.

### Prefix reuse patterns

| Pattern | In Qwenium |
|---|---|
| No shared prefix | cold prefill |
| Multi-turn continuation | warm hit (chat prefix cache) |
| Fork / branch (same history, different tail) | copy-on-fork (`--tune no-slot-fork` turns it off) |
| Shared prefix across users | `--prefix-cache` (disk); pinned prefix parked: `qemmi-tasks/tasks/2026-12-10-server-pinned-shared-prefix.md` |
| Parallel sampling (one prompt, N answers) | not served |

Continuation and the disk cache are described under **Warm paths** and
**Prompt-end checkpoint (P5)** above; this section adds the fork.

**Slot fork (chat prefix cache, on unless `--tune no-slot-fork`; 2026-12-10).**
An agent forks its live conversation: same history, a different tail,
while the conversation's own slot is still decoding. `warm_prefix_pick`
skips active slots, so the fork paid a cold prefill of the whole prompt —
Qwen Code on Qwen4, 3 slots: 53,251 tokens cold, 58 s, while slot 1 had
51,299 of them in its KV; the main answer took 127 s instead of ~11 s.
Now, on a would-be cold miss (`warm_prefix_pick` lcp 0) whose closest prefix
is in an *active* slot, the scheduler copies that slot's state up to a safe
boundary into the free slot the cold request would take, and prefills only
the rest. The decision is the pure `InferenceServer::slot_fork_pick`:
- *Source.* A slot decoding a plain warm text request, matched against its
  **prompt** (`context_tokens[0, prompt_n)` — not the previous turn's
  retained stream that `slot_resident_tokens_` still shows while it runs).
- *Boundary.* KV rows `[0, c)` never change while a slot decodes past `c`, so
  KV can be cloned at any `c`. Recurrent state overwrites itself every token
  and exists only at checkpoints, so a hybrid forks at the longest usable one:
  the source's **prompt-end** checkpoint (P5), its **reuse-boundary**
  checkpoint (the state before the suffix its current request prefilled, saved
  just before that prefill), or any other entry of its checkpoint set (below).
  The reuse boundary is where a fork usually
  diverges (the end of the previous turn: 51,299; the prompt ended at 51,800).
  A KV-only recipe (every Gemma) forks at any `c`: the whole shared length.
  Always ≥ 1 suffix token left; below 2048 tokens (`slot_fork_min_tokens`) no
  fork. Only when no free slot holds a better warm hit (lcp 0); the
  destination is the cold/superseded pick, so it is the cheapest slot to lose.
- *Seam.* `InferenceServer::set_slot_fork(ForkSlotFunc, SaveBoundaryFunc,
  kv_only)`. `ForkSlotFunc(src, dst, rows, ForkFrom, pos)`: `rows` = leading BOS +
  tokens, `pos` = the BOS-free position of the checkpoint to restore. The integration (`engine_adapter.cpp`) clones the KV rows of every
  cache with `ForwardPassBase::clone_slot` (which also copies the source's
  *current* recurrent state, mid-decode and wrong), then overwrites each
  recurrent state with the source's chosen checkpoint through
  `CheckpointedState::restore_into(id, dst)` (the additive state API: restore into
  any slot; the id is looked up by `pos` in the source's checkpoints), and sets the destination's KV position. The scheduler then
  prefills the suffix through the warm path and saves the destination's own
  checkpoints as usual. Gemma 4's two caches (sliding, global) are both full
  length and cloned together; Qwen4's indexer cache and n-gram history are
  rewritten past the cut exactly as in a same-slot rewind. A throw ends the
  request with a named error and clears the destination.
- *Trace and log.* `route: "fork"`, `reused` = the boundary, `closest_slot` =
  the source; `[chat-cache] FORK slot=D from slot=S at pos=c, prefilled N suffix`.
- *Cost.* The reuse-boundary checkpoint, one of the slot's set (below), taken
  before every warm hit's suffix prefill; none on a KV-only recipe. Measured: Qwen 3.6-35B-A3B
  65,863,680 bytes (62.8 MiB), Qwen4-35B-A3B 66,158,596 bytes (63.1 MiB, DeltaNet +
  n-gram conv), Qwen 3.5-0.8B 20.2 MB, Gemma 0. `--tune no-slot-fork` takes neither the
  copy nor the checkpoint.
- *Gate (M5 Pro, `--chat-prefix-cache --slots 3`, temperature 0, source still
  decoding).* B's greedy output with the fork equals `--tune no-slot-fork` on Qwen
  3.5-0.8B, Gemma 3 1B and Gemma 4 12B (KV only, both caches). On Qwen4 and Qwen
  3.6 (MoE) it equals the same request served as an ordinary warm hit on the
  idle slot, bit for bit, while differing from the cold prefill late in the
  thought — the warm-vs-cold boundary effect described above, not fork state.
- *Not covered.* A fork whose source has already finished (idle slot) still
  goes cold unless the prompt-end checkpoint matches; and the copy is a
  prefill-boundary perturbation like any warm hit (§ transparent, above):
  dense and KV-only stacks agree with `--tune no-slot-fork`, MoE may not.

**Checkpoint set (`--tune slot-checkpoints=N`, default 8; 2026-12-11).** A hybrid
slot can rewind only to a position whose recurrent state was saved. With two
saved states (prompt end, reuse boundary) a request that diverged anywhere else
prefilled cold: on 2026-12-09 a 53 K retry matched 53,245 tokens of a slot
whose prompt-end checkpoint sat at 53,247 and paid 58 s; after Qwen Code
compressed a 96 K history, llama.cpp (32 checkpoints per slot) still reused the
8.9 K-token system prompt and tools, Qwenium would not have. Now each slot keeps
a *set* (`src/server/slot_checkpoints.h`, pure and model-free; test
`tests/unit/test_slot_checkpoints.cpp`), every entry a BOS-free position plus
the roles it plays:
- *Placement, during a prefill of `[start, n)`.* **System end**: just after the
  first stop token (`<|im_end|>`, a message end) that is ≥ 1024 tokens in. (Not
  the very first stop token: Qwen4's template puts an 11-token message first on a
  request without tools, so that rule found nothing on the real model; skipping a
  short leading message costs nothing on the traces: −8.8 % vs −8.7 %.) **Periodic**: every 16384 tokens. **Prompt end**: 4 tokens
  before the prompt's end (P5, unchanged). **Reuse boundary**: where a warm
  request started its suffix (the fork seam, unchanged). Nothing is placed
  at or before `start`; two roles at one position are one saved state.
- *Cap and eviction.* At most `N` per slot (default 8, 1–64). The system-end
  entry, the newest prompt-end and the newest reuse-boundary are never evicted;
  otherwise the victim is the entry whose loss costs the fewest tokens — a
  request landing between entries `i` and `i+1` falls back to `i−1`, so
  dropping `i` re-prefills `pos[i] − pos[i−1]` more tokens — the lowest
  position on a tie. A position planned and then evicted in the same prefill is
  never saved. An old prompt end or boundary is an ordinary entry once a newer one exists.
  **Opening end and last message (2026-12-15; only when the cap is ≥ 6, else
  the set is as above).** Two more roles, both read from the message-end stop
  tokens of the prompt, never from a fixed count (`slot_ckpt::marks_from_stops`):
  *opening end*, the end of the message after the system end (Qwen Code's
  first user message, its environment/context: new conversations and
  subagents share their head up to it, 5,124 and 8,942 tokens in the traces;
  placed only if ≥ 256 past the system end and ≤ 16384); *last message*, the
  start of the prompt's last message (just after the second-to-last stop;
  placed only if ≥ 256 past where the prefill starts). A request that
  repeats a conversation but replaces its last message (Qwen Code's side
  request after each turn, a retried or edited last message) rewinds to the
  last-message point instead of the system end. The opening end is
  protected like the system end, the newest last message like the newest
  prompt end; with the default cap of 8 a long conversation (≥ 65 K) gives up
  its lowest periodic entry for them (replay: 25 periodic evictions against 17).
- *Matching.* A request whose longest common prefix with a free slot's retained
  stream is `L` restores the deepest entry at or below `L` (and below its own
  length: a suffix must remain), unless the whole retained stream is the
  prefix, which wins as before (`warm_prefix_pick_set`, the pure pick; the
  old `warm_prefix_pick` is the one-entry case). The KV is cut back there
  (`set_cache_pos`), entries past the cut are freed, and the rest is prefilled.
  `slot_fork_pick` takes any entry of the source's set (`ForkSource::checkpoints`,
  `ForkFrom::Checkpoint`), still copying exactly one state through
  `clone_slot` + `restore_into`.
- *Seam.* `set_prompt_checkpoint(CheckpointedPrefillFunc, RewindSlotFunc,
  DropCheckpointFunc)`: the prefill takes the ascending BOS-free `cuts` (and
  `base`, the position of its first token) instead of one position, and returns
  where it saved; rewind, drop, fork and `save_boundary` name the checkpoint by
  position. The integration keeps `slot_checkpoint_ids_[slot]`: position →
  one id per `ForwardPassBase::checkpointed_states()` entry (`state/checkpointed_state.h`:
  the recurrent states, on Muse the window rows). A prefill that saves checkpoints is a
  chain of head-less `feed_tokens` calls split at the cuts, then the last
  chunk with the head, the shape P5 already used for its one cut.
- *Legacy mode.* `--tune slot-checkpoints=1` (or 2) is the previous behaviour
  exactly — the last prompt end plus the reuse boundary, restorable only at the
  prompt end — checked by unit test and on the real models below. A KV-only
  recipe (every Gemma) keeps only the prompt-end position whatever `N` says:
  its rewind needs no state, and the replay shows nothing to gain (below).
- *Cost.* One recurrent state per entry in host RAM: 63.09 MiB on Qwen4
  (66,158,596 bytes), 78 MiB of window rows on Muse, 20.2 MB on Qwen 3.5-0.8B; the default budget on Qwen4
  with 3 slots is 3 × 8 × 63 MiB ≈ 1.5 GiB (the startup line
  `Recurrent checkpoint: … up to N per slot x S slots = M MiB host RAM`).
  Saving one is a ~63 MB copy, and the prefill is split at every cut, so a long
  cold prompt pays a few extra graph builds.
- *Log.* `[chat-cache] HIT … (rewound to its <system-end|periodic|prompt-end|reuse-boundary> checkpoint)`;
  the trace route stays `warm-rewind` (no new route).
- *Replay (2026-12-11, `~/qwenium-traces/tools/checkpoint_replay.py`, the
  Dec 9–10 Qwen Code traces).* Qwen4, 708 requests, 36.6 M prompt tokens: the
  real run prefilled 2.94 M tokens; the simulated old rule 2.97 M (calibration
  within 1.2 %); the set 2.71 M (−261 K tokens, −8.8 %, ≈ 304 s at 860 tok/s);
  unlimited KV rewind (the bound) 2.55 M. By role: the system end alone −207 K,
  periodic alone −110 K, cap 4 −249 K, cap 16 −261 K. Qwen 3.6 (54 requests):
  −4.1 %. Gemma 4 (KV-only): 0 — the bound is 85 tokens away. Limits: 256-token
  hash resolution (common prefixes taken as lower bounds), approximate slot
  assignment (busy windows from the real run), generated tokens not in the trace.
- *Gate (M5 Pro, `--chat-prefix-cache`, 2 slots, explicit `temperature: 0`,
  96 greedy tokens; A then B, B sharing A's prefix up to a chosen point).*
  Qwen 3.5-0.8B (hybrid): B rewinds to the system end (`reused` 1,678 of 2,720)
  and to the 16384 periodic entry (16,384 of 22,089); its output equals the
  same B prefilled cold with the same cuts, the legacy pair, and an unsplit
  prefill, token for token (300 tokens). Gemma 3 1B (KV-only): routes and output identical
  with `--tune slot-checkpoints=8` and `1`. Qwen4-35B-A3B (2 slots, 300
  greedy tokens): B rewinds to the system end (`reused` 1,691 of 2,734) and to
  the 16384 entry (16,384 of 22,103), and **its output equals the same B
  prefilled cold with the same cuts, token for token**. It does *not* equal an
  unsplit prefill or the legacy pair's (`--tune slot-checkpoints=1`): they differ
  from the set's at char 232 of ~1,270 (system-end case) and char 211 of ~600
  (16384 case), roughly token 50. That is the known Metal split effect (MoE
  routing flips at a prefill boundary, §6 "transparent"), now with up to
  `N` boundaries per prompt instead of one. Qwen 3.5-0.8B and Gemma 3 1B
  agree with unsplit and legacy over 300 tokens in every case.
- *Not covered.* A fork's destination gets the one state it was copied from,
  not the source's system-end entry. KV-only recipes could rewind to any common
  prefix without saved state (the bound above); the traces say it is not worth
  it. The system end of a prompt whose first long message is the user's (no
  system role) is that message's end, a stable prefix only if the client resends it.

**Prefill interleaved with decode (on; `--tune no-prefill-interleave` turns it off;
2026-12-11).** `assign_to_slot` used to run a text prefill to its end on the
inference thread, inside the engine's model lock: a cold 58 K Qwen4 prompt
froze every other slot's decode for about a minute, and a 7.4 K side request
took 135 s (76 s queued) where llama.cpp, which interleaves, took 52 s. The
engine already chunked internally (`ForwardPassBase::prefill_chunk()`, usually 2048)
but never yielded. Now the prefill is a resumable **job**:
- *Seam.* `set_prefill_interleave(PrefillBeginFunc)`; the integration returns a
  `PrefillJob` whose `step()` is one engine call — a head-less
  `feed_tokens` chunk, a checkpoint save followed by one, or the last chunk with
  the LM head and the first-token sample — taken under `model_mutex_` and
  released again (`ChunkedPrefill` in `engine_adapter.cpp`). The calls and their
  chunk offsets are written once, as data, in `src/server/prefill_plan.h`:
  head-less spans split at the checkpoint cuts, each counted in chunks of
  `prefill_chunk()` tokens from the span's own start, the last span's final chunk with the head.
  `tests/unit/test_prefill_plan.cpp` checks that list against a reference that
  spells out the engine's own recursion (`feed_tokens`, `run_prefill`) for many
  sizes, cuts and a leading BOS, so the numerics are the monolithic ones.
  `ForwardPassBase::feed_chunk_size()` / `head_chunk_size()` expose the engine's
  own chunking conditions to it (0 = the engine runs one graph).
- *Scheduler.* A slot with a job in flight is `busy()` but not `active`
  (`Slot::prefilling`, `PendingPrefill`): the warm pick, the cold pick, the
  fork sources and the conversation picks skip it; `/health` `active_slots`
  counts it. The loop is: assign queued requests to free slots (tokenize, pick,
  create the job — cheap), run **one chunk** of the prefilling slot with the
  **fewest prompt tokens left** (`InferenceServer::prefill_pick`, pure; the one
  assigned earlier on a tie), then **batched decode steps** for the
  decoding slots (none when no slot is decoding) until **decode has had a quarter
  of the time since the chunk started** (`decode_between_chunks`,
  `Config::prefill_decode_share` = 0.25, on `awake_clock`; at least one step,
  at most `kMaxSharedDecodeSteps` = 256; 2026-12-13).
  `--tune prefill-decode-steps=K` (1–64) runs exactly K steps instead. Shortest-remaining-first means a
  small request is never stuck behind a big one and a short prefill ends sooner
  than it would sharing turns. The price is starvation: a long prefill waits
  while shorter ones keep arriving, delayed by the sum of their remaining
  chunks. In practice that is bounded by the slot count (at most `max_slots − 1`
  others can be ahead of it at once, each ending within its own few chunks), and
  a stream of short requests can still push it back by their total. Cancel and timeout are checked
  for every prefilling slot before each chunk, so a cancelled 60 K prefill
  stops at the next chunk boundary; the request is counted `cancelled` /
  `timed_out` (the accounting invariant holds), the slot **keeps what its
  finished steps fed** (below), and an engine failure in a chunk ends the
  request with a named error (`failed`) and clears the slot (`abort_prefill`).
  The checkpoint plan of part A (§ Checkpoint set) is committed when the job
  ends (`finish_prefill`), as the monolithic path does after its call. The
  request timeout covers the prefill's own chunks; waiting behind other slots'
  chunks and decode steps is not charged to it (below), though the trace's
  `prefill_ms` includes that wait.
- *A stopped prefill is kept (2026-12-13; until then the slot was cleared like
  a failed one's).* On cancel or timeout of a warm-text request
  (`--chat-prefix-cache`), `end_prefill_early` makes the slot an idle warm slot
  holding the first `PrefillJob::resident_tokens()` prompt tokens, with the
  checkpoints saved inside them, logged as `[chat-cache] KEPT slot=…`. A resend
  then takes the normal warm path (append at the kept length, or rewind to a
  checkpoint) and the slot is evicted by the normal rules. **Why it is sound:**
  between two steps of a job nothing lives outside the slot (that is what lets
  other slots' work run there), so KV rows, Qwen4's indexer rows and n-gram
  token history (all addressed by row) and the recurrent states (DeltaNet, the
  n-gram conv) are those of exactly that token count; a resume from a chunk
  boundary plans the same chunks the stopped run had left
  (`test_prefill_plan.cpp`). KV-only stacks (Gemma, whose two Gemma 4 caches
  advance together) only need the KV rows. A recipe that cannot split a prefill
  (Qwen3 dense) has a one-step job, so there is never anything to keep. The
  server checks `get_cache_pos == bos + kept` first and clears the slot with an
  error line if it disagrees. Nothing is kept with the cache off, or from the
  monolithic paths.
  A streamed client that leaves mid-prefill is noticed within about a second
  (the stream heartbeat, below), so its prefill stops at the next chunk boundary
  and keeps those chunks. A non-streamed one is noticed only when the reply is
  written.
- *Scope.* Text prefill on the chat and completions routes: cold, warm
  suffix, rewind to a checkpoint, fork, and the stateless path without
  `--chat-prefix-cache`. **Not interleaved** (one piece, as before): image
  prefill, the system-prefix disk cache
  (`--prefix-cache`), and everything under the verify/rewind `--speculative`
  loop (its decode step engages only with exactly one active slot and drives its
  own engine calls; the startup line says so). Copy speculation
  (`--speculative suffix` on a recipe with verify/commit, Qwen4, §5) does
  interleave: its step leaves the slot settled. A recipe that does not chunk
  (`supports_chunked_prefill()` false: the Gemma recipes today) has one step
  per span, so it gains nothing but is served correctly.
- *Policy.* A chunk of 2048 tokens takes about 2 s on Qwen4 (860 tok/s); a
  batched decode step for one or two slots takes 20–40 ms. The default is a
  share of time, not a step count: a decoding slot gets about share / step-cost
  steps a second whatever a chunk or a step costs. Until 2026-12-13 the default
  was 4 steps a chunk, which left decode about 7 % of the GPU and 1.7 steps/s
  during a long cold prefill. **Model from the request trace, not measured**
  (2.22 s chunk, 40 ms step): 6 steps/s per decoding slot (4 at 60 ms), and an
  80 K cold prefill beside a decoding slot takes about 119 s against 95 s at 4
  steps and 89 s alone. It costs a prefill nothing when nothing decodes.
  `--tune prefill-decode-steps=K` (1–64; refused with `--embed`) replaces the rule
  with a fixed count: with K = 1 a short request's 16 tokens came one per chunk.
  Under the time rule the number of steps between two chunks varies from run to
  run, so where a slot joins another's decode batch does too (the batch-width
  numerics fork, §11); a fixed K keeps it repeatable.
- *Gate (M5 Pro, chat prefix cache, `--tune slot-checkpoints=8`, explicit
  `temperature: 0`, 300 greedy tokens, A then B so the decode batch is always
  width 1 and only prefill numerics can differ; `--tune prefill-decode-steps` 4 equals 1
  the same way, see below).* Output with interleave on is
  identical to `--tune no-prefill-interleave` for both requests, including the
  warm-rewind one, on Qwen 3.5-0.8B and Gemma 3 1B (system-end and 16384
  scenarios of part A). On Qwen4-35B-A3B it is identical too, system-end (reused 1,691) and 16384
  (reused 16,384) scenarios included: no numeric difference from interleaving,
  because the chunk list is the same.
- *Measured (M5 Pro, Qwen4-35B-A3B UD-Q2_K_XL, `--chat-prefix-cache`, one server at a time; a ~39.7 K-token cold chat prompt L).*
  **Checkpoint cost** (2 slots, nothing else running, prefill of the first, cold prompt, 39,435 tokens): `--tune slot-checkpoints=1` 38.63 and 38.41 s;
  `--tune slot-checkpoints=8` (system end, 16384, 32768, prompt end: four saves of 63 MiB and a prefill split four ways) 39.85 and 38.70 s.
  Mean +0.75 s (+2 %), inside the 1.4 s spread between repeats.
  **Interleave cost** (3 slots: a slot D decoding a 700-token answer, then L, then 2 s later a short request S of ~200 tokens that
  generates 16): L's total, interleave off / on, 37.5 / 38.3 s and 37.7 / 38.9 s (two runs each; +0.8 and +1.2 s, +2–3 %: the
  decode steps D gets between chunks). D's longest gap between tokens: 37.7 and 37.9 s off, **2.0 and 2.1 s on** (25 and 24 tokens
  delivered while L prefilled, against 1–2). S: queue 35.5 and 35.7 s off, **1.3 and 1.4 s on**; S's total 36.1 / 36.4 s off,
  **29.3 / 29.9 s on**. The gain on S is smaller than the queue suggests: with one decode step per chunk S's 16 tokens come one per
  chunk (~1.8 s each), so a short request that needs many tokens finishes in as many chunks (hence `--tune prefill-decode-steps`).
  **K = 4 vs K = 1** (before the time rule; same demo, 3 slots, shortest-remaining-first, two runs each; the machine ran ~10 % slower than in the runs above):
  L's total 42.4 and 44.3 s at K = 4 against 43.8 and 41.7 s at K = 1 (no difference beyond the ±2 s spread); D's tokens during L 93 and 93
  against 24 and 24, D's longest gap 2.3–2.5 s against 2.3 s (one chunk either way); S's queue 1.5 and 1.5 s against 1.8 and 1.3 s, **S's total
  6.6 and 6.6 s against 29.8 and 28.2 s**. K = 4 equals K = 1 token for token on Qwen 3.5-0.8B, Gemma 3 1B and Qwen4 (same gate as above).

**Conversation store (`--conv-store <dir>`, `--conv-store-max-gb N`, default 20;
`--conv-store-max-age-days N`, default 3; off by default; needs `--chat-prefix-cache`; Qwen4 since 2026-12-14, Muse since 2026-12-29: `ForwardPassBase::supports_conversation_store`).** A disk
*source* under the chat cache, not a second mechanism: with 3 slots shared by the
main chat, background jobs and new conversations, a slot is often overwritten,
and a 50–80 K conversation then re-prefilled cold (50–80 s). The store keeps
slot state on disk and reads it back.
- *Nodes* (`session/conv_store`, pure std; test `tests/unit/test_conv_store.cpp`).
  A tree. A node covers BOS-free positions `[begin, end)`: token ids, the KV rows
  and QSA indexer rows written there (~23 KB per token on Qwen4 since the
  indexer cache has one table; ~26 KB with two, ~31 KB while it was F32), and the whole
  recurrent state at `end` (DeltaNet + n-gram conv, 66 MB). Its parent is the
  node ending at `begin`; its key is (FNV-1a of `tokens[0, end)`, `end`). The
  n-gram token history is rebuilt from the ids
  (`ForwardPassBase::restore_token_history`, a no-op elsewhere), and
  `ForwardPassBase::row_stores()` lists what gives rows (`state/kv_row_store.h`): on Qwen4 the
  KV **and** indexer caches. *Muse*: the rows of the 13 full layers, 13 KB a token, and of the
  window layers the node's last 2,047, at most 78 MiB; no state beside them. A chain of nodes
  holds the window of any of its ends, so nothing is stored twice (33.6 K tokens: 1.1 GB).
- *When a node is written.* Between two steps of a prefill job: where the
  checkpoint plan saved, and about every 4096 tokens (`conv_store_step`); at
  request release and for a kept prefill, up to the resident length (the reply
  included, only if the KV ends exactly there, never after a failed step). A
  store point adds **no cut**: it copies the state between two engine calls, so
  prefill output with the store on is that of the store off. Monolithic paths
  (`--tune no-prefill-interleave`, verify/rewind speculation) copy the release node
  only. Whether a copied node goes to disk at once is the next point but one
  ("held").
- *Lookup and restore.* One hash pass over the prompt finds the deepest complete
  chain that leaves a token to prefill; it is used only if it reaches at least
  2048 tokens (`conv_store_min_gain`) past what a slot in memory offers (hit,
  rewind or fork). The chain is loaded into the slot the pick chose (one node per
  prefill-job step, so other slots decode between them; `RestoreJob`), token ids
  compared node by node, and from there the request is an ordinary warm hit:
  reuse-boundary checkpoint, checkpoint plan, suffix prefill. Trace route
  `disk-restore`; log `[conv-store] RESTORE`; `/health` `conv_store` counters.
- *Seam.* `InferenceServer::set_conv_store(store, ConvCaptureFunc,
  ConvLoadFunc)`; the integration implements both with
  `qinf::snapshot::capture_span` / `load_span`, under the model lock.
- *Disk.* `<dir>/<identity>/<hash>-<end>.node`, identity = `CompatHeader` (arch,
  shape, weights hash, KV path tag incl. `-c` and dtype) plus the ggml version
  and commit: another model or build never reads a node. One writer thread,
  temp + rename, parents first, `F_NOCACHE`, directory 0700 (token ids are the
  client's text). The size cap evicts least recently used **leaves**, across all
  identities; a chain being restored is pinned; a full write queue (512 MB)
  skips the node and says so. A damaged node (header, size, checksum, ids) is
  logged, dropped with its descendants, and the request prefills instead; a
  failed copy costs the node only. **Age** (`--conv-store-max-age-days N`, 1–3650,
  default 3): a node not used (saved, looked up or pinned) for N days is removed
  with its descendants, at startup and about hourly on a save or lookup; a pinned
  or queued node stays. "Last used" is the file's mtime, touched on every use, so
  it survives a restart; another identity's files age the same way. `/health`
  `conv_store.expired` counts removals.
- *The opening end is a node (2026-12-15).* A prefill's plan saves the opening
  end (checkpoint set above) and the store writes a node there under the same
  rules, so a new conversation whose opening is not in any slot restores it
  (5,109 tokens in 0.5 s against 5 s cold; one node of ~220 MB per distinct
  opening, shared by the chains below it). The last-message point is RAM only:
  `conv_save_point` skips a point whose only role is last-message.
- *Held nodes (2026-12-16; an hour of agent work wrote 40 GB, 25 GB of it
  recurrent states: a turn made two short nodes of 66 MB state each).* A node is
  always **copied** where the rules above say, so what it holds is the slot at
  that moment. If it adds fewer than `conv_store_hold_tokens` (4096) over the
  chain's last written node, the copy is **held** in host RAM, one per slot,
  instead of queued. The next copy on the slot replaces it when its stream
  contains the held one (it then covers those rows, from the same parent); any
  other copy writes it first. A held node is written when its slot has been idle
  for `conv_store_hold_idle` (30 s of `awake_clock`; the run loop's 100 ms idle
  wait drives this), when the slot takes a request whose prompt does not contain
  it (another conversation, a rewind below it, an image), and at shutdown, after
  the loop ends and before the store goes (`[conv-store] SAVE ... held until
  idle|reuse|new stream|shutdown`). Nothing that changes the slot afterwards
  (clear, rewind, fork, restore) can change the bytes, so no such path has to
  flush first. The **system end and opening end are never held**: other
  conversations branch off there.
  *Crash bound:* a graceful shutdown writes every held node, so the last turn of
  every slot is on disk as before. A crash loses, beyond a write still queued,
  at most one held node per slot: fewer than 4096 tokens past the last written
  node, and only of a slot busy with that stream or idle for under 30 s.
  *Price:* the intermediate nodes a held node replaced are never written, so a
  request that branches off inside an older turn restores up to 4095 tokens
  short of what it did (about 5 s of prefill). Host RAM: at most
  ~190 MB per slot (under 4096 rows plus one state). Replay
  (`~/qwenium-traces/tools/conv_store_writes_replay.py`, logs of 12-15/16):
  30–43 % fewer bytes; the 20 restores of the 12-16 log would have re-prefilled
  5.9 K tokens more in all.
- *What is not written (2026-12-15; the writes were ~20 GB/hour, restores rare).*
  `InferenceServer::conv_save` skips (counted in `conv_store.skipped_small`):
  a node that ends below `conv_store_min_gain` (2048; no restore can use a chain
  that short, and a later node of the slot copies those rows again), and a save
  that is not a request end and adds fewer than `conv_store_min_new` (256)
  tokens over the chain's last node (each save carries a 66 MB state). Request
  ends are always saved, so a graceful restart restores what it restored
  before; after a request that fails before its end, up to 255 tokens fewer.
- *Correctness.* A restored slot is bitwise the state of the slot that wrote the
  nodes. A node on a cold prefill's own chunk grid (2048 tokens, 4096 with streamed experts) is bitwise that cold
  prefill too. A node from a warm turn, or a reply node (rows from decode steps),
  equals the live warm slot, not an uncut cold prefill (different chunk offsets,
  the Metal split effect above; "transparent" is a dense result). Nodes are
  content-addressed: a chain can mix writers that share a token prefix.
- *Gates (M5 Pro, Qwen4-35B-A3B UD-Q2_K_XL, one process).*
  `conv-store-restore-tests` (32 K, writer slot 0, reader slot 1): restored ==
  writer == cold uncut prefill at 12 288; a warm-turn node == writer and == cold
  with the same cuts (vs uncut cold: same argmax, the logits differ); a reply
  node with decode rows == writer over 6 further steps; one flipped state byte or
  row byte changes the logits. Server replay (`-s 2`, `--speculative suffix`,
  `--persistent-graph`, temperature 0, 4 conversations, follow-ups, a restart):
  with a system prompt per conversation, so an 8-slot RAM run keeps every writer,
  all 5 restored follow-ups that run served as warm hits gave the same reply
  bytes. With a shared system prompt, store on prefilled
  34 K of 132 K prompt tokens against 95 K (31 s against 85 s).
- *Cost.* Copying a node takes 4–27 ms (66–192 MB, between prefill steps or at
  release); a restore of 11.7 K tokens 0.11 s, of 25.6 K 0.18–0.23 s, against 25 s
  of prefill. Disk: a written node is one 66 MB state plus ~31 KB per token (as
  measured, with the indexer cache F32); the states were most of the disk before
  nodes were held. Host RAM: the write queue
  and the held nodes; no new GPU memory.

**Fast compaction (`--fast-compaction`, off by default; needs `--chat-prefix-cache`; Qwen4 since 2026-12-17, Muse since 2026-12-29).**
Qwen Code asks for a summary when its context is nearly full, in two shapes
(read in 0.30.3, 0.30.9 and 0.31.0). Neither shares a prefix with the slot that
holds the conversation, so the server finds that slot by its turns and answers
from it. It never changes the client. The decisions are pure (`server/fast_compaction.h`, test
`tests/unit/test_fast_compaction.cpp`); the scheduler side is pinned in
`tests/unit/test_inference_server.cpp` (`FastCompaction`).
- *Shared* (a session's first: the normal prompt plus one user turn with the
  compaction prompt). Since about 0.30.9 it comes with thinking off for models
  named `qwen*`, and Qwen4's prompt opens with "Reasoning effort is set to E.", so
  it differs from the slot's from its first line (seen 2026-12-21 to 12-23: about
  98 K tokens read again in 104 to 122 s; repaired 2026-12-23). The slot is cut
  after the last turn both have and the request's own remaining turns are read: the
  instruction, and before it what the slot was never sent (a tool result, a last
  reply rendered differently). With thinking on, as the client sent it before and
  still does for other model names, the prefix is the slot's and nothing is needed:
  it is served as any request, with a log line.
- *Cold* (every later one: the compaction prompt as system message, no tools,
  thinking off, the history with thoughts stripped, one directive turn; it shares
  no prefix with anything, so 50-75 K tokens were read again). If an idle slot
  holds that history, the request becomes a warm hit on it: the slot is cut after
  the last history turn and one user turn is appended, saying what the shared
  request says (the request's own system text, "do not call tools", the
  directive), then an empty think block. A slot that has all of its history right
  but stops before the end (a tool result it was never sent) keeps what it has, and
  the missing turns are read as sent before that user turn (2026-12-25; until then
  such a request was read again in full, 35 to 46 s for 58 to 69 K tokens).
  `usage.prompt_tokens` stays the count of the request as sent, since the client
  computes its new context size from it.
- *Match rule.* Both sides are split at the `<|im_start|>` token and compared turn
  by turn, after the leading system turns (a cold request's differ by design; a
  shared one's must be equal, tools included, but for the reasoning effort).
  Cold: every turn the slot has, up to the end of the request, must be equal;
  shared: it is cut at the first that is not. Both: at least 4 turns and half of
  the request's tokens, and the slot that holds the most is taken. "Equal"
  leaves out an assistant turn's thinking; a user turn may hold the request's own content parts in another
  order (Qwen Code's main request moves injected context ahead of the typed text,
  its cold request does not); the first turn may differ around the identical old
  `<state_snapshot>` block. The slot may hold more turns after. At least 4 turns,
  1 of them the assistant's. No tolerance. A slot that answered an earlier cold
  request is not a candidate. Two slots with different kept text are a tie.
- *The opening tag (2026-12-18).* The client accepts a summary only inside
  `<state_snapshot>`; without it, it drops the whole reply and asks again. Some
  replies write `<summary>` there instead, with or without the flag's empty think
  block. So in every recognised compaction reply, also one served as sent, the
  tokens of `<state_snapshot>` follow the first `</analysis>` whatever the sampler
  picked (`SnapshotOpener`). It sits in `pick_token` (`engine_adapter.cpp`), the one
  place all of Qwen4's decode paths sample through, so drafts are verified against
  it. Nothing changes where the model writes the tag itself; the log says which.
  Reading, matching and the closing tag are untouched, and a reply without an
  `</analysis>` is left alone.
- *Served as sent, with the reason in the log:* no match, a tie, a busy slot, a
  slot with no room for the reply (8192 tokens, or `max_tokens` if less), or no
  saved state near enough the cut that reading from it is shorter than the request.
  "Holds only the first i of n" (too little of it) is told apart from "turn i
  differs". Every recognised compaction leaves one `[fast-compaction]` line, so a change in the client shows.
- *Muse (2026-12-29).* What its chat format writes differently is one value,
  `compaction::Format` (`kChatMl`, `kAtem`; `IRouteModel::compaction_format`, null = off).
  *Shared:* the thinking level stands after the tool list, so "thinking off" changed the
  prompt at about 11 K tokens and the rest was read again (a real 141 K chat: 131 K tokens,
  276 s). The route renders this request with the conversation's own level instead: it is
  the slot's stream plus one turn, and the ordinary prefix reuse finds it, on disk too; no
  slot search. *Cold:* the search above. `atem_turns` first puts Muse's addressed messages
  into the turns the match rule knows (the assistant's messages in a row are one turn,
  `to=self` its thinking, the system message is split into fixed text and instructions).
  *No thinking:* the prompt cannot say it, so the reply's first tokens are given,
  ` to=user<|message|>`, by the opener below, which also writes only `<state_snapshot`:
  Muse has `>` and the line break as one token and ends its reply after a lone `>`.
  Measured: 36 K made-up chat 761 tokens read in both forms, both summaries whole; an open
  Qwen Code 0.34.0 window, 21.6 K: 740 read, the chat went on with what it knew.
- *Cost and state.* The cut is where the last prompt ended, so the prompt-end
  checkpoint sits exactly there: about 780 tokens read. Matching decodes the
  candidate slots' tokens (about 13 ms for 90 K). The slot keeps the age it had
  before (the old conversation is dead once compacted). The conversation store
  writes what the slot holds.
- *Gate (M5 Pro, AC, Qwen4-35B-A3B UD-Q2_K_XL, one 110 K slot, the two stored
  compactions, requests rebuilt from stored token chains).* The prompt built for
  the cold request is token for token the replay's prompt. Whole request, today /
  with the flag: `--speculative suffix` 129.5 / 85.1 s and 115.6 / 91.9 s; with
  the drafter 85.4 / 56.0 s and 107.3 / 88.7 s. The summaries with the flag are
  longer (4-6 K tokens against 1-4 K), so write time varies with them; all 14 had
  a closed `<state_snapshot>`. The shared request, repaired: a public conversation
  as Qwen Code 0.31.0 sends it (10.5 K tokens, the last reply and a tool result new
  to the slot): 9.6 s of reading before, 1.6 s after; the later one right behind it
  8.1 s (a tie with the slot the first had filled) against 0.8 s. With the flag off, or for any other request, tokens
  and trace fields are unchanged.

**Future: pinned shared prefix.** If a workload appears where many requests
share one long prompt, it is not a new server or scheduler. It is a new prefix
source (a pinned prefix that eviction never touches: a reserved slot or a saved
copy) plus one pick rule in the existing scheduler, seeded by the same
slot-copy step the slot fork adds. When it lands, merge the prefix-reuse flags
(`--prefix-cache`, the chat prefix cache, `--tune no-slot-fork`)
into one model, sources plus one pick policy; do not add a fifth flag. The
reference design for that merge is SGLang's RadixAttention (every cached prefix
in one tree). Parked task:
`qemmi-tasks/tasks/2026-12-10-server-pinned-shared-prefix.md`.

### Request logs, tools, speculation and embeddings

**Token-id request log (`--token-log <path>`, off by default).** One JSON object
appended per completed request: prompt ids, generated ids, counts, finish reason,
whether a grammar was active. Written from `log_slot_end`, which every completion
path already converges on, so no exit route silently skips it; fail-loud if the
path cannot be appended to, because a logging flag that quietly does nothing is
worse than no flag.

**Request trace (`--request-trace <path>`, off by default; 2026-12-08).** One
JSON line per finished request, without content: how the prompt was served
(`route`: `warm-hit`, `warm-rewind`, `fork`, `cold`, `cold-superseded`, `stateless`,
`image`, `system-prefix-cache`, and under `--fast-compaction`
`compaction-shared`, `compaction-warm`), tokens reused, the closest
cached prefix on a miss, queue / prefill / decode / total milliseconds
(`total_ms` starts at the slot assignment, so `queue_ms` is not part of it;
`prefill_ms` ends at the first token and `decode_ms` is what follows it: decode
rate = (`generated` − 1) / `decode_ms`), the request's speculation counts
(`drafted_steps`, `undrafted_steps`, `tokens_drafted`, `tokens_accepted`,
`multi_slot_passes`; 2026-12-14 — every decode step it was in is one of the
first two; copy speculation fills the rest through `set_draft_count`, the
verify/rewind `--speculative` loop counts nothing), finish reason,
and the prompt as FNV-1a hashes of every 256-token prefix plus the positions
of stop tokens (message ends), and the sampling the request really used
(`temperature`, `top_k`, `top_p`, `min_p`, after the GGUF defaults). Equal k-th hashes mean two prompts agree on
their first (k+1)·256 tokens, so a week of agent traffic can be replayed
offline (repeats, where edits land, what more checkpoints or an SSD prefix
store would save) without storing the client's work. Written from
`log_slot_end` like `--token-log`; requests refused before a slot ran are
not traced. The path is checked before the model loads (fail-loud); a write
that fails later goes to stderr and serving continues.

It records **ids, not text, and that is the point**: re-tokenizing logged text
yields a different sequence than the model saw (chat-template rendering, special
tokens, thinking scaffold), while every analysis this log exists to serve —
draft hit rate and accepted length for a speculative source, strict-prefix reuse
for `--chat-prefix-cache`, how much of `max_tokens` the thought channel spends —
turns on exact token boundaries. It converts those from experiments that need a
model and a machine into scripts that replay a file. Two caveats: `n_generated`
counts the stop token where the OpenAI `usage.completion_tokens` does not, and
the ids are losslessly reversible to the prompt text, which is why it is opt-in.

Endpoints: `/health`, `/v1/models`, `/v1/completions`,
`/v1/chat/completions` (text, OpenAI `image_url` when `--mmproj` is loaded, and OpenAI `tools` on a model with a measured tool format).
(`DELETE /v1/conversations[/{id}]` was removed on 2026-12-22.)

**A server that cannot answer says so (2026-12-16).**
`InferenceServer::failure()` names why, or is empty. Two causes: the inference
loop died on an escaping exception, or the backend is latched. ggml-metal
records a failed command buffer (usually GPU out-of-memory) and returns
`GGML_STATUS_FAILED` from every later compute; `require_compute_success`
(text path and vision encoders) records that in `engine/backend_latch.h`.
Only that status counts — a failed request, or `GGML_STATUS_ALLOC_FAILED`,
does not. With a cause, `/health` answers 503 with `"status": "failed"` and
`"error"` (cause, "restart the server"; counters unchanged), and every
in-flight, queued and new request ends with the same text and 503. There is no
automatic restart. Once the server has failed it saves no new state: no
conversation-store node, no retained slot prefix. On a latched backend the held
nodes are dropped too, because the newest may come from the failed step; after
a dead loop they are still written.
*Known gap (accepted 2026-12-16, not patched):* on Metal the failure shows one
compute late. ggml takes the status before it synchronizes, and ggml-metal
learns of a failed command buffer only while synchronizing, so the step that
failed still returns success. Until the next compute `/health` says `ok`, that
step's token can reach the client, and a store node written at once (>= 4096 new
tokens, system end, opening end) can hold its damaged state and be restored
later. After a GPU failure, delete the nodes written around it before
restarting. Steps and a ready patch:
`qemmi-tasks/tasks/2026-12-16-failed-metal-compute-reports-success.md`.
`--embed` keeps its own `/health`, which is always `ok`.

**Structured output on chat is `grammar` (GBNF), not `response_format`.**
Since 2026-10-27 a chat request whose `response_format` is anything but
`{"type":"text"}` (`json_object`, `json_schema`) is refused with a 400 that
names the field and points to `grammar`. Before, it was silently ignored, so
a client could take free text for validated JSON. Absent, null and
`{"type":"text"}` are served (`server/tool_request`
`refuse_response_format`; `server_grammar_smoke.sh` checks 6).

**Tool calling (2026-10-27, `docs/plan-tool-calling.md` P0–P5).**
`/v1/chat/completions` serves OpenAI `tools`, streamed or not (streaming
since 2026-12-06, below).

- **Which requests count.** A request is a tool request when it carries
  `tools`, or a message with `tool_calls` or role `tool`.
- **Selection.** The format is chosen once at load: the sha256 of the GGUF's
  `tokenizer.chat_template` (from `raw_kv`) looks it up in
  `loader/tool_format`'s table of measured templates.
  - A model whose template was never measured refuses a tool request with a
    400 that names the model and the hash.
  - The startup log line `Tool calling: <dialect> (template <sha16>)` says
    which.
- **Request** (`server/tool_request`, model-free, in `qinf-server`, which now
  links `qinf-loader`):
  - The body is re-parsed in key order, because Qwen renders the tools with
    `tojson` exactly as the client wrote them.
  - Validated into a `ToolChat` before anything is queued, every refusal
    naming the field (400):
    - `tools`: 1–128 functions with valid, unique names. `strict:true` is
      refused. Absent while the history holds tool calls or results (a
      client summarising a tool conversation — Qwen Code's `/compress`):
      served as `tool_choice` `none`, nothing declared; any other
      `tool_choice` without tools is refused.
    - `tool_choice`: `auto`, `none`, `required`, or a named function.
    - `parallel_tool_calls:false` is refused.
    - Messages: one leading system message (Qwen4: any number, each its own
      turn, as its template renders them — the other templates merge or
      drop a later one, so they refuse it); arguments a JSON-object string;
      call ids unique; every tool result answers a call. A past call may
      name a tool the request no longer offers (an agent's side request
      resends the history with fewer tools; OpenAI accepts it) — only the
      model's new calls are held to `tools`.
    - With tools, `grammar` and image parts are refused (and `conversation_id` on every chat request).
    - The legacy `functions` / `function_call` / role `function` are refused
      on every request.
- **Prompt.** `ToolFormat::render` produces the checkpoint's own format,
  byte-identical to Hugging Face on every measured template.
  - The thinking default is the template's own: Qwen3.5 off; Qwen3, 3.6 and
    3.8 on.
  - Gemma 4 requests add the stop string `<|tool_response>`, or the model
    invents the tool's answer.
  - Under `--prefix-cache`, the cacheable prefix is the rendered system turn
    that carries the tools block. Under `none` there may be no system turn;
    the prefix is then the first turn.
- **`tool_choice:"none"`: the tools are not declared** (decided
  2026-10-27, every family). `ToolChat::declare_tools = false` renders the
  template's own no-tools branch: no tools block, and a system turn only
  where the template opens one without tools. Earlier calls and results in
  the history still render. Gated byte for byte like every other case (8
  `undeclared_*` fixture cases per template).
  - **Why not ban the opener.** P3 rendered the tools and banned the call
    opener token. Gemma 4 degenerated under that on both checkpoints,
    looping on empty thought blocks or writing junk, while Qwen answered.
    With the tools undeclared, no family needs a ban, and the slot may
    speculate.
  - **What it costs.** The model no longer knows the tools exist; OpenAI's
    `none` hides nothing. An agent that alternates `auto` and `none` gets a
    different system turn on each switch, so the prefix cache misses there.
  - A call the model writes anyway is a 502 (below).
  - `Sampler::set_banned_tokens` and `InferenceRequest.banned_tokens` (−inf
    on the dense and the sparse path, no speculation on a slot with bans)
    stay, unit-tested, but nothing in the server sets them now.
- **`required` / a named function (P4).** `ToolFormat::grammar` gives a
  GBNF grammar for **exactly one** call in the format (the server ends a
  grammar slot at its first accepting state, so parallel calls stay an
  `auto` feature).
  - **What the grammar fixes:** tool and parameter names; values typed by
    the schema (JSON type and enum) on Qwen-XML and Gemma; any JSON object on
    Hermes. Required parameters and the rest of the schema subset are still
    checked by `parse`.
  - **Reasoning is not in the grammar.** The new **reasoning gate**,
    `Sampler::set_grammar_gate(opener, closer, start_inside)` and
    `InferenceRequest.grammar_gate_*`, leaves the model's reasoning block
    unconstrained, with no vocab scan. The block runs between single tokens:
    `<think>`…`</think>`, or `<|channel>`…`<channel|>`. The grammar applies
    from the closer on; the first token may instead go straight into the
    call. A Qwen3.5+ prompt that opened `<think>` starts inside the block.
  - **Literal whitespace.** The tool grammars write whitespace as literals.
    A character class there would hit GrammarVocab's known permissive spot
    (any token whose first character is in a standalone class is valid): at
    the "call or not" point, `" Sure"` passed and the slot was forced to stop
    (§12).
  - **A reply with no call** (a thought that never closed), or a call to
    another function than the named one, is a 502.
  - **Cost on M1 Pro, grammar active:** +12–17 ms per token (Qwen3.5-0.8B,
    248k vocab; Qwen3-0.6B, 151k), 52 vs 35 ms per token, wall time
    including prefill.
- **The server's grammar vocabulary is decoded text** (fixed 2026-10-27).
  It used to be the raw GGUF strings, where a space is `Ġ` or `▁` and a
  newline `Ċ`, so a request grammar with a space or newline in a literal
  could never match an ordinary token. `GrammarVocab` requires decoded
  strings, and the CLI chat path already passed them.
  `server_grammar_smoke.sh` still passes.
- **Reply.** `ToolFormat::parse` splits the output into
  `reasoning_content`, `content` and `tool_calls`.
  - Each call gets an id `call_<24 hex>` and `arguments` as a JSON string.
  - `finish_reason` is `"tool_calls"` when there are calls.
  - Otherwise `finish_reason` is the engine's own reason, as on `/v1/completions`:
    `"stop"` or `"length"`. A request the request timeout or the runaway guard
    ended (internal reasons `timeout`, `repetition`) is reported as `"length"`:
    the answer is cut off, not complete (why, in *How a timeout reaches the
    client* above).
  - Output that does not parse as the format, a call that breaks the
    checked schema subset, or a call under `none` gives **502**
    `{error, raw_output, finish_reason, usage}`. It is never returned as an
    answer. On a cut reply `error` says so ("hit max_tokens" / "hit the
    request timeout" / "stopped for repeating itself").
  - **A call to a tool the request did not declare (2026-12-15).** Under
    `tool_choice` auto or absent (`ToolChat::allow_undeclared_calls`) it is
    passed to the client as a normal call (`ParsedCall::undeclared`): same id
    and `arguments` shape, no schema check. Qwen Code defers some tools behind
    its `tool_search` / `tool_call` bridge and, on finding a direct call to one
    in the history, re-declares it; a 502 would stop that recovery.
    `arguments` must still be a JSON object — a malformed call is a 502. The
    server logs one `[tool-call] warning:` line per such call (the tool and the
    request's tool names) and counts it in `/health` `tool_calls_unknown`.
    Required / a named function keep the 502 (the grammar fixes the names, so an
    unknown one would be our bug), as does `none`. Streamed and non-streamed
    share `ToolFormat::parse`, so both behave alike; every dialect.
    One name is put right first (Muse only, 2026-12-30): `glob.glob` where
    `glob` is declared and `glob.glob` is not. Muse's template names its examples
    `tool.function`, and the model at times doubles a plain name, then copies that
    from the history. The call goes out as `glob`, checked by its schema
    (`ParsedCall::written_name` keeps the original), with a warning line of its own;
    it does not count as unknown.
- **Gates:**
  - `tool-request-tests`;
  - `tool-format-tests`: G1 render, G2 parse round trip, and G4 grammar
    acceptance of every rendered one-call turn, plus refusals including the
    `" Sure"` regression;
  - `sampling-tests`: `BannedTokensTest` and `GrammarGateTest`;
  - `grammar-test-sparse-differential` still passes: sparse equals dense;
  - end to end: `tests/smoke/server_tools_smoke.sh`, 11 checks per model,
    run per family (P5).
- **Streaming (2026-12-06, `docs/plan-streamed-tool-calls.md`).** Agent
  clients stream every request. `server/tool_stream` splits a tool reply in
  three phases: reasoning (`reasoning_content` deltas) and content stream
  live; from the format's call opener on nothing streams, and at the end the
  whole reply goes through the same `ToolFormat::parse` as the non-streamed
  path, each call one complete `tool_calls[i]` delta, then
  `finish_reason:"tool_calls"`. The split is parse()'s own: each token
  re-parses the text so far, minus a tail that could still become a marker
  (`ToolFormat::stream_marks()`: the call opener, reasoning delimiters, turn
  ends) or a character — so streamed and non-streamed cannot disagree
  (`test_tool_stream.cpp`: every measured template × fixture turn, fed in
  pieces of 1–8 bytes). A reply that would be a 502 non-streamed ends the
  stream with one `{"error":{"type":"tool_call_error", message, raw_output,
  finish_reason}}` event and `[DONE]`; no call of it is sent.
  `stream_options.include_usage` (any streamed chat) adds a final
  `choices:[]` usage chunk; another key, or `stream_options` without
  `stream`, is a 400. Live: `server_tools_smoke.sh` streamed twins equal the
  non-streamed replies on Qwen3.5-0.8B, Gemma 4 12B and Qwen4 (17/17 each).
  Not run against a real agent client.
- **A character split across tokens (fixed 2026-12-06).** An emoji spans
  several byte tokens. Every SSE path dumped each token's text as JSON, and
  `json::dump` throws on a partial UTF-8 sequence — uncaught on the HTTP
  thread, which terminated the server (found streaming a Qwen4 answer with
  🌧️). The chat and completions streams now carry an incomplete tail to the
  next token, and their dumps replace invalid bytes instead of throwing.
- **`--chat-prefix-cache` in a tool loop.** About 95% of the prompt is
  reused from a call to its result on Qwen3.5+, and on Qwen3 with thinking
  on. Measured before the prompt-end checkpoint (2026-12-06): there was no
  reuse after a new user turn, nor on Qwen3 with thinking off, because the
  templates drop or re-shape the think block there (P5, G8). The checkpoint
  should recover most of both; not re-measured in a tool loop.
- **Live (P3–P5).** Checked on Qwen3-0.6B, Qwen3.5-0.8B and Gemma 4
  (12B, 26B-A4B), 11/11 smoke checks each with `none` undeclared; Gemma 3
  1B refuses. Qwen4-35B-A3B 11/11 (2026-12-06).
- **Qwen4 (2026-12-06).** Its template (`50383841da44f207`) is not a 3.x
  variant: every prompt opens with a system turn `Reasoning effort is set to
  E.` (`reasoning_effort` xhigh/high/low/off, default high), a client system
  message is a turn of its own, a past assistant turn is `<think>R</think>C`
  with R kept by default (`preserve_thinking`), a tool result is its own
  `tool` turn sorted into its call's order, and the generation prompt ends in
  `<think>`. Gated: G1 on 30 cases (3 added for it: results out of order,
  effort xhigh, preserve off) against HF, and llama.cpp b13015's Jinja agrees
  on all of them. Plain chat renders the same turns (`Qwen4ChatTemplate`,
  checked against the tool-free HF cases), and since the reply starts inside
  its reasoning, plain replies — streamed or not — carry `reasoning_content`
  split from `content`. A scripted agent loop (65 K system prompt, tools,
  three questions, 8 requests) through `--chat-prefix-cache`: the first
  request 75 s cold, every later one 0.8–3 s with 13–202 tokens prefilled —
  whole-stream hits, because this template re-renders the reasoning the
  client sends back.
- **A real agent client (2026-12-06, M5 Pro).** Qwen Code 0.29.4 against
  Qwen4 at `-c 131072 -s 2 --chat-prefix-cache`: multi-step tasks (read,
  edit, run tests, commit) complete; every call of a session hits, 12–129 K
  tokens reused with 30–5 K prefilled. Between turns it sends a side request
  (its memory pass: own system prompt, fewer tools) that shares no prefix. A
  request that reuses nothing now goes cold to an empty free slot, else the
  one released longest ago (`cold_slot_pick`); it used to take the first
  free slot and evict the conversation, whose next turn then prefilled cold.
  Measured on one process driven for two turns: the side request went to the
  other slot and turn 2 reused 14,062 tokens, 30 prefilled. Qwen Code's
  `-c` resume re-renders its first message with a fresh `git status`, so a
  resumed session misses early in its prompt, whatever the server does.
  Which warm slot a cold request evicts is GreedyDual-Size (2026-12-08):
  at release a slot scores the eviction clock plus the tokens it holds, a
  cold request takes an empty slot or else the lowest score, and the clock
  rises to each evicted score. By recency alone a 912-token side request had
  evicted an 80.7 K conversation (its next turn prefilled 81,530 tokens
  cold); by cost the cheaper side slot goes, and a large prefix nobody
  returns to still ages out as the clock passes it.
  **Slot choice scores what a reuse destroys (2026-12-15).** `warm_prefix_pick_set`
  scores every reuse option as what it gains minus what it destroys, the
  destroyed tokens weighted by how likely the stream is to return: a whole-stream
  hit destroys nothing; a rewind to `c` of a stream of `R` tokens loses `R − c`;
  going cold loses the cold slot's stream. Weight 1/3 for a slot released up to
  120 s ago, 1/20 for an older one (the 2026-12-11..15 traces: of 102 overwritten
  streams ≥ 8 K, 13 of 34 idle ≤ 30 s returned, 3 of 13 ≤ 120 s, 0 of 55 longer; the
  1/20 is the rule-of-three bound). A reuse wins only if it scores at least the
  cold option, which is the slot with the least expected loss (empty first) when
  idle times are known. So a request matching only a system head no longer
  rewinds a live conversation more than four times its size (a 5 K head, a
  20 K+ stream) while another slot is empty or idle; a head worth over a quarter
  of the stream is still taken. Real model
  (2026-12-15, `-s 3`): two long conversations and a side stream sharing one
  head — before, all three went to slot 0 and each follow-up re-prefilled 22–28 s;
  after, each kept its slot and the follow-ups prefilled 0.24 s.
  A cold request whose shared prefix with a free slot is at least half of
  the request and at least half of that slot's last prompt is that slot's
  edited re-send (a side request with its tail changed); it overwrites that
  slot (`superseded_slot_pick`) before `cold_slot_pick` is asked. Both halves
  are needed: a side request shares a ~10.8 K system-and-tools header with
  the conversation, half of itself but a third of the conversation. On Qwen4 with 3 slots (2026-12-08) such a
  re-send had taken the least-recently-released slot — the conversation's.

**Speculative decoding (opt-in `--speculative [pld|mtp|suffix|dflash]`, off by
default).** On Qwen4 (`suffix` or `dflash`; `pld`/`mtp` are refused at startup) the
server runs copy speculation (§5) through a second callback,
`InferenceServer::set_copy_speculate`: it is given an `emit` function so every
token goes through `deliver_token` before the commit, which therefore leaves the
KV exactly as plain decode would after a stop inside a draft. It returns false
when there is no draft, and the batched path takes the step. With 2..3 slots
decoding it uses a third callback, `set_copy_speculate_batch` (§5: one pass for
all of them; every slot is charged the whole step, as in the batched path); a
slot with a grammar or banned ids joins that pass without a draft, and more
slots than the recipe takes fall back to batched decode. With one slot it keeps
the eligibility rule below (no grammar, no banned ids). Unlike the legacy path
it keeps **interleaved prefill on** (a step settles its state before returning,
and a prefilling slot is not an active one). `dflash` (§5) is the same path
with `HybridDraft` as its source, and needs `--draft-model`; either without the
other is a startup error. The taps go on before the worst-case reserves, so the
reserved graphs include them; a startup line gives the drafter's memory
(weights 401 MiB, compute 24 MiB, per slot K/V 11 MiB and feature ring
45 MiB). The `[speculative]` line and the request trace then also carry
`drafter_steps`, `drafter_drafted`, `drafter_accepted` (the drafter's share of
the existing counts, which keep their meaning); without it both are as before.
The rest of this section is the legacy path.

 The draft sources, the verify/rewind mechanics, and the
per-source measurements are §5's — this covers only what's server-specific:
how it engages here, why it's restricted the way it is, and how it sits
inside the request lifecycle above.

`decode_step()` takes the speculative branch only when **exactly one slot is
active**; two or more active slots fall back to the unchanged batched path.
This is a deliberate ceiling, not an oversight: the server's batch axis is
*slots* — one forward pass advances every active slot — while speculation's
batch axis is *draft positions* — one verify pass checks every drafted
token. Running both at once would multiply the two axes, and that
multiplication is unaffordable on two independent, measured grounds:

- **Verify cost grows faster than draft width helps.** Batching more draft
  positions into one verify pass is, mechanically, the same batch-axis
  operation §10 already measured across slot counts: on Gemma 4-12B-it Q8_0,
  a batched pass costs 1.41× a single step at width 4, 2.64× at width 8, and
  2.98× at width 16 (`note-batch-scaling-cross-family.md` §3 — 126.3/235.7/
  266.2 ms against a 89.4 ms B=1 step). Cost keeps climbing past the point
  where a wider draft stops finding more correct tokens to accept, which is
  also why §5's suffix decoder defaults its own draft width to 4 and measured
  8 as worse, not better.
- **The Qwen hybrids' decode graph is O(batch) in node count and now aborts
  above the envelope, fail-loud.** §12 records `n_nodes = 1320·B + 2144` on
  `qwen35moe`, confirmed to build at B=10 (94% of the graph-size limit) and
  abort at B=11 — one slot of margin above the declared ≤10-slot envelope —
  and the fail-loud guard (`validate_deltanet_decode_batch_size`,
  `models/qwen35_family.{h,cpp}`) that now refuses an over-limit batch before
  any graph is built. 5 concurrent slots × a 4-wide speculative draft is 20
  lanes on the exact axis that guard is watching; letting speculation run
  across slots would walk straight into it.

Single-slot is therefore the considered ceiling, not a placeholder: lifting
it needs the O(B) node-growth defect fixed first (§12's `qwen35moe`/`qwen35`
bullet — the batching fix is scoped but **PARKED** by user decision), and
even then the Gemma 4 cost curve above says a wider verify batch is not free
just because it fits in the graph. Someone revisiting this restriction should
read both grounds before lifting it, not just the one that happens to be
fixed.

The fallback is **edge-triggered and logged once**, not per step:
`log_speculative_fallback` prints the reason the moment the engine leaves a
speculating stretch — a second slot activated, or the one active slot is now
running a grammar — then stays silent for as long as the stretch continues,
however many steps that is, and re-arms the instant speculation resumes.
This is a policy log, not an error: the request is served correctly by the
batched path either way.

**A per-request GBNF grammar disables speculation on that slot.** The server
mechanism is `speculative_eligible_`
(`InferenceServer::SpeculativeEligibleFunc`, wired via
`set_speculative_eligible`), which the integration implements as `slot_id`
having no grammar (`slot_grammars_[slot_id] == nullptr`) — the same rule as
the CLI's `bool use_speculative = args.speculative && !grammar;`
(`src/cli/main.cpp:322`). Draft tokens are never checked against a grammar,
so accepting one could emit something the grammar would have masked out;
disabling speculation outright avoids that rather than trying to validate
drafts against the grammar mask.

**Two new callbacks on the server engine seam:**
`InferenceServer::set_speculative_decode` takes a `SpeculativeDecodeFunc`
that runs one speculative step for the single active slot — feed the last
token, draft, verify in one batched pass, and return every token the step
produced (tokens already model-verified, plus optionally a still-pending
"bonus" token carried to the following step as `Slot::last_token_pending`);
`set_speculative_eligible` takes the grammar gate above. Both are unset by
default (`speculative_decode_` / `speculative_eligible_` default-null), which
is what keeps a server started without `--speculative` on the exact
pre-existing batched path — `decode_step()` never evaluates the branch, so
the byte-identical-with-speculation-off gate holds structurally, not by
convention.

Cancellation and the per-request timeout are still checked **once per decode
step** (a speculative step is charged to its one slot), unchanged from the batched path — but a speculative step can now
discard up to `draft_width` already-computed, undelivered tokens on a
cancel/timeout instead of at most one. The compute already happened either
way (the batched path also discards one computed-but-undelivered token on
the same check); a speculative step just widens how much can be thrown away
per check, not how often the check runs.

**Clients of the attention primitives.** The lens server (Qemmi-Lens:
`/v1/extract`, `/v1/verify`, `/v1/locate`, `/v1/verdict`, `/v1/compare`, and the
image verdict on `/v1/verdict`) was served from this binary until 2026-10-03.
It moved to its own repo, **qemmi-lens-server** (`../Qemmi-lens-server`,
private), which builds this engine as a CMake subproject and calls the engine
primitives directly (§11 client contract; its own `docs/architecture.md` is the
map of the routes, modes and calibration tables). What it uses from here and
what stays here as client-facing primitives, each with its engine test:

| primitive | where | engine test |
|---|---|---|
| **readout API** (`readout::prefill` / `readout::decode` with a per-call `Spec`: layer cut, taps, logits, routing capture / replay, prefill attention, sparse ids — restored after the call, also on throw). **The seam a client uses** (docs/plan-readout-api.md, approved 2026-10-05); the rows below are what it wraps, kept public for the probes | `engine/readout` | `readout-tests` ×5 × 8 legs (Qwen3, Qwen3.5, Qwen3.6-35B-A3B, Gemma 3, Gemma 4, Gemma 4-26B-A4B, Qwen4, Muse Glimmer) + routing ×2 MoE legs — bitwise against the hand-written sequence; `qwen4-readout-tests` ×8 |
| attention taps (`set_attention_taps(layers, heads)`, `mark_attention_taps`, `get_attention_taps`) | `models/forward_pass_base`, `decode_policy` | `ForwardPassTapTest`, 16 cases × 7 recipes (Qwen4: the prompt-pass cases, §12); the Qwen4 table without a model: `Qsa.WeightTable*` |
| read-back plan `alloc_readback_graph` | `models/forward_pass_base` | `ForwardPassTapTest` (SameShapeDifferentTapLayer…, TapReadOffAnyOtherAlloc…) |
| layer truncation `truncate_after_layer` | `models/decode_policy` | DecodePolicy truncation ×3; `Qwen4Readout` AStopChangesNothingBelowIt, RefusesWhatCannotWork; `MuseGlimmerModel` AStopBelowADrafterLayerIsRefused |
| partial load `load_tensors(max_blocks, keep_output_head)` | `engine/model`, `loader/gguf_loader` | ModelPartialLoad ×6 |
| per-phase attention (`prefill_attn_impl`) | `models/decode_policy` | `ForwardPassTapTest` FlashPrefillUnderMaterializedDecodeKeepsTheTap, FlashDecodeWithATapFailsLoud (5 recipes) |
| MoE routing capture / replay | `layers/routing_trace`, `graph_inputs/routing_replay_input`, `layers/moe` | RoutingTrace ×17, RoutingReplayInput ×7, RoutingCaptureAfterSameShapePass…, `ForwardPassRoutingReplayTest` ×4 (Qwen3.6-35B-A3B, Gemma 4-26B-A4B; see §12) |
| slot snapshots incl. RPOS | `session/slot_snapshot` | rope-divergence tests, `test-image-prefix-roundtrip` |
| span capture / load (the conversation store) | `session/slot_snapshot`, `session/conv_store` | `ConvStore` ×9, `ConvStoreServer` ×9, `ConvStoreHeld` ×10, `conv-store-restore-tests` ×3 (Qwen4), `MuseGlimmerModel` StoredRewoundAndSharedSlotsGoOnTheSame |
| `Bitmap` content rect | `vision/bitmap`, `image/image_loader` | image-loader tests |
| `ServerVision` accessors (`prepare_image`, `encoder()`, marker ids, `projector_tag`, `projection_dim`) | `server/server_vision` | `server-vision-tests` ×3 (qwen3vl, gemma3, gemma4uv) |

The lens server compiles `server/server_vision.cpp` by path and links
`qinf-server` for `image_data_uri`.

**Text embeddings (2026-10-07).** A second kind of output, for retrieval-style
clients: `engine/embed::run(fp, sched, tokens)` returns one L2-normalised
vector. The split is the same as everywhere else in this map — the recipe builds,
the engine orchestrates:

- the recipe implements `IEmbeddingOutput` (`models/i_embedding_output.h`):
  one graph over the whole framed sequence whose output `embd_tokens` is one
  vector per token, plus the pooling its GGUF declares (mean or last);
- `engine/embed` frames the tokens (`[BOS] … [EOS]` as the architecture's
  `TokenizerConfig` says — not the GGUF's flags, which an export can get wrong), runs
  that graph, pools and normalises — one copy of that arithmetic for every family.

Hosted today by `gemma_embedding2` (EmbeddingGemma-2, 271M, 768-d, mean
pooling): the Gemma 4 layer stack with bidirectional masks
(`graph_inputs/bidirectional_mask`: a band |q − k| ≤ 512 on sliding layers, open
on global ones — two masks per graph, shared by every layer of their kind, so
mask memory is 2·n² and not 24·n²), `layers/attention`'s cache-free
`build_uncached_attention` (the caller passes the mask), and
`layers/ple`. It has no KV cache, decode or chat template; every
`ForwardPassBase` cache/decode method and `lookup_chat_template` refuse it by
name. The engine stops at the vector: indexes, chunking and ranking are the
client's.

**Image embeddings (2026-10-16, `docs/plan-embed-image.md`).** The same
recipe embeds an image. `engine/embed::image_input` frames it the way
llama.cpp mtmd does: `[BOS] <|image> <|image|>×n <image|> [EOS]`, with no
prefix (the model card: prefixes apply to text only).
`run(fp, sched, EmbedInput)` arms the encoder's soft tokens on the recipe's
`IImageEmbeddable` and then runs the ordinary pass.

- **The splice point:** between the √d scale and the PLE projection, so image
  rows enter unscaled and feed the per-layer inputs. This is llama.cpp's
  order.
- **One image per input** today.
- **The encoder:** `vision/gemma4v_encoder` with tanh GELU, the model's
  `config.json` value (user decision). llama.cpp falls back to GELU-quick
  for this file. The pooled vectors differ by cosine ≥ 0.9998, and retrieval
  is the same.
- **Budget:** 70…280 soft tokens (the card's default).
- **Gates:**
  - preprocessing byte-identical to llama.cpp;
  - encoder soft tokens bit-identical on Metal, for both activations;
  - pooled vectors cosine ≥ **0.9999991** on 7 synthetic images
    (`embed-tests`);
  - the text path unchanged, bitwise.
- **Cost on M1 Pro, Metal** (`embed-image-cost`):
  - the tower adds +352 MB;
  - a page takes ≈ 0.47 s at the default budget, of which ~85% is the
    encoder;
  - an A4 page at the 1,120 ceiling takes 2.9 s.

**CLI `--embed`** (`cli/embed_mode`, 2026-10-07): `qwenium MODEL --embed`
with `-p TEXT` or `--embed-in FILE` (one text per line; a blank line is refused
by number) writes one JSONL record per text — `{"index","n_tokens","dim",
"embedding"}`, floats at 9 significant digits — to stdout or `--embed-out FILE`.
**Images (2026-10-16):** `--image PATH` with `--mmproj` embeds one image
through the embedding model's gemma4v tower, giving one record whose
`n_tokens` is the framed count. The existing chat flags are reused, so no
new flag was added. `--image` without `--mmproj`, the reverse, and an image
together with a text are each refused by name, and a non-gemma4v projector is
refused. Flags an embedding would silently ignore (chat, grammar, speculative,
sessions, caches, persistent graph, KV type, system prompt) are refused before
the model loads; `--flash-attn` and `--ctx-size` (the longest text, in tokens)
apply. A generation model under `--embed` is refused by architecture name, and
the encoder under generation names `--embed` in its refusal. Gate:
`embed-mode-tests` (end to end against the llama.cpp fixture, cosine ≥ 0.9999)
and four `cli-embed-*` argument tests. The image path is gated end to end
against llama.cpp at cosine ≥ 0.9999.

**Server `--embed`** (`server/embedding_service`, 2026-10-07):
`qwenium-server --embed -m MODEL` serves `POST /v1/embeddings` in the OpenAI
shape — `input` a string or an array of up to 2048 strings, `encoding_format`
`float` or `base64` (little-endian float32; the OpenAI Python client's
default), `usage.prompt_tokens` — plus `/health` and `/v1/models` (id = the
file name). The generation routes are not registered, and every generation-only
flag (caches, `--speculative`, `--kv-type`, `--slots`,
`--token-log`, `--request-trace`, `--no-repetition-guard`, `--no-gguf-sampling`, `--reasoning-effort`,
`--no-chat-prefix-cache`, `--no-persistent-graph`, `--tune`) is refused before the load.

**Images (2026-10-16):** `--mmproj` with `--embed` loads the model's
gemma4v image tower. The tower is refused unless it is gemma4v and the recipe
hosts images. An `input` array may then mix texts with **image items in the
chat-completions shape**,
`{"type":"image_url","image_url":{"url":"data:…"}}` — our extension; OpenAI
has no image-embedding shape.

- **Data URIs only:** a remote URL is refused, never fetched.
- **Validated before any compute:** every image is decoded and preprocessed
  first, and `usage` counts its framed tokens.
- **Without `--mmproj`:** an image item is refused (400), naming the flag.
- **Text-only requests are byte-identical** to the server without a tower. Refused requests: token-id
input, empty texts, `dimensions` other than the model's width (400); a text over
`--ctx` tokens, named by index, or too many texts (413) — all validated and
tokenized before anything is embedded. It does not use `InferenceServer` (no
slots, queue or decode loop): requests serialise on one mutex and each text is
one pass, measured 0.05 s for an 18-token text on M1 Pro; batching texts into
one pass is a later optimisation. A generation model under `--embed` fails at
startup by name; an embedding model without it names `--embed`. Gate:
`embedding-service-tests` (the contract through fake callbacks; the model end
to end against the llama.cpp fixture, base64 decoded bit-for-bit; an image
data URI end to end against the llama.cpp image reference) and
`server-embed-rejects-generation-flag`.

| gate | test |
|---|---|
| tokens identical to llama.cpp f498f864f on 10 prompts (incl. 1948 tokens) | `embed-tests` TokensMatchLlamaCpp |
| cosine ≥ 0.9999 vs llama.cpp, every prompt: worst **0.9999814** materialized, **0.9999817** flash | `embed-tests` EmbeddingsMatchLlamaCpp / Flash… |
| byte-reproducible on the default path | `embed-tests` RepeatIsBitwiseIdentical |
| the gate has teeth (mutations, 2026-10-07): sliding window opened → 0.958; PLE removed → 0.404; V-norm removed → 0.924 | manual, recorded here |

Not byte-identical to llama.cpp by design (another ggml revision, other
kernels). Reference vectors: `tests/fixtures/embed/embeddinggemma2_llamacpp.txt`.

---

## 7. Dataflow 3 — an image request

Vision is a **separate subsystem joined at one seam**, not a sixth layer type.
The encoder owns its own graph and scheduler (sharing the device backend),
runs once per image *before* text prefill, and its entire deliverable is a
`std::vector<float>` of embeddings in the text model's embedding space —
"soft tokens" the decoder cannot distinguish from text.

Two interfaces carry the whole boundary, and both have two implementations
(which is the evidence they're real seams, not Gemma-3-shaped code):

- **Seam A** — `vision/i_vision_encoder.h`: what an encoder *is* to the text
  side (`encode(bitmap)`, `mm_tokens_for(bitmap)`, `projection_dim()`).
  `SiglipEncoder` (Gemma 3): 896×896 fixed input → 27-layer ViT
  (bidirectional attention, LayerNorm+biases, plain GELU — same ggml ops,
  different recipe than the decoder) → 4×4 pool → project → always 256 tokens.
  `Gemma4UvEncoder`: *blockless* — im2col patchify, LayerNorms, linear
  projection, no attention at all → 40–280 tokens, count decided by
  `smart_resize` in preprocessing and known before prefill.
  `Gemma4vEncoder` (EmbeddingGemma-2): a 16-block ViT with Gemma blocks
  (RMS norms, QK-norm, V-norm, gated FFN), two learned position tables
  **and** a 2-D NeoX RoPE, then a 3×3 average pool and a projection to the
  text model's width (512). Four implementations of Seam A now.
- **Seam B** — `models/i_image_embeddable.h`: what a recipe must offer to host
  an image. The splice is `ggml_set_2d` overwriting the residual stream at the
  reserved placeholder span, *after* Gemma's √d embedding scale (image rows
  enter unscaled). Gemma 3's span attends bidirectionally (a mask parameter);
  Gemma 4's is plain causal — hosting it *removed* an interface parameter,
  which is the pressure test passing. Five implementations now: `gemma3`,
  `gemma4`, `qwen36` (`qwen35moe`), `qwen35`, and the encoder
  `gemma_embedding2` (2026-10-16). The encoder hosted the seam with no change
  to `IImageEmbeddable`: the second pressure test passed. The two Qwen recipes add 2-D
  positions via `image_span_is_2d()` and the optional `grid_w`/`grid_h`
  parameters — additive, so the Gemma recipes ignore them unchanged.

  **Ordering contract (load-bearing).** `build_image_substitution` both splices
  the span *and* registers the `ImageEmbeddingsInput` that uploads the encoder
  output, so a recipe MUST call `graph_inputs_.clear()` **before** the splice.
  Clearing after it discards the upload silently: the graph keeps the tensor and
  the splice still overwrites the residual stream with it, but nothing fills it,
  so the image span carries stale buffer contents and the model confidently
  describes noise. That was the qwen36 vision bug, and it survived weeks of
  investigation because every component was correct in isolation.
  `ForwardPassBase::set_prefill_inputs` now refuses it fail-loud
  (`GraphInputSet::has_slot`, pinned by `test_graph_input`).

**Encoder attention is flash attention, always (2026-09-30, user decision; no
flag).** Both ViTs (`siglip_encoder`, `qwen3vl_encoder`) use one
`ggml_flash_attn_ext` per layer — K/V cast to F16, F32 accumulation — instead
of `kq` → `soft_max` → `kqv`. The materialized form wrote an `n_pos × n_pos`
score matrix per head per layer (a 1024 × 1440 page = 5760 patches: ~2.1 GB
per layer) and was 64% of the Qwen tower's time: **10.0 → 6.1 s per page**
on the 35B-A3B's mmproj (`docs/note-verdict-img-probe.md` §11). Unlike the
text side's opt-in `--flash-attn` (§5), there is no switch: the encoder is
never tapped (the lens reads the LLM, and image attention readouts are closed),
so nothing needs the materialized scores. **Not bit-identical to the old
form:** Qwen page embeddings moved by rel-L2 ~1% (the same with F32 K/V — it is
the reduction order, not F16); SigLIP moved *closer* to the captured llama.cpp
reference (rel-L2 2.94e-3 → 2.59e-3, min cosine 0.999977 → 0.999984), and
MedGemma's greedy description of the e2e X-ray is word-for-word unchanged.

Preprocessing splits along the same grain as the seams. The **recipe** —
`vision/image_preprocess.h`, `ImagePreprocess` plus one factory per projector —
is projector knowledge and lives with the encoders. The **pipeline** —
`image/image_loader` — is IO: decode, resample, normalize, emit a Bitmap. It
lives in its own directory rather than in `vision/` (which is the encoder
subsystem, not the image pipeline) and rather than in `cli/` (both front ends
consume it — the server compiles it directly). It is
byte-gated against captured llama.cpp references — both sizing modes, the
gemma3 fixed square and the qwen3vl dyn-size canvas (one fixture per branch of
smart_resize) — because the encoder must see exactly what it saw in training
(aspect-preserving letterbox, align-corners bilinear, uint8 intermediate).

Which recipe and which encoder a given mmproj gets is **one** decision, made in
`vision/vision_profile`: projector type → `{encoder, cache tag, marker token
ids, framing string, thinking flag, preprocessing recipe}`, as an exhaustive
switch that throws on an unregistered projector. Both front ends (CLI and
server) consume that profile rather than branching themselves, so a new
projector is taught to the system in exactly one place.

Server-side, `ServerVision` routes `image_url` content through the same seams,
with an embedding cache (`--image-embed-cache`) and an image-prefix KV cache
(`--image-prefix-cache`) so a recurring image skips the encode and/or the
image-span prefill. `--image-prefix-cache` is **refused at setup on an M-RoPE
recipe** (both front ends): the snapshot blob carries a row count and no rope
coordinate, so a VL slot cannot be round-tripped (§12).

Two distinct defects have made "every image request after the first" degenerate
into token soup, and both fixes live in `ForwardPassBase` — the shared owner —
so no recipe can miss one:

- **Stale galloc buffer** (`server-image-multirequest-bug.md` (local)).
  The image-prefill graph runs on the SAME scheduler as text prefill and decode;
  galloc re-plans across those alternating shapes and used to hand the
  substituted residual a reused buffer. Fixed by pinning that node as a graph
  output (`ggml_set_output` in `build_image_substitution`). The dedicated-image
  scheduler was the leading candidate and was **tried and reverted** — it did not
  fix the bug. Do not re-propose it without new evidence.
- **Accumulated rope divergence** (P6, Qwen-only). The per-slot rows-minus-
  positions record survived the slot clear between requests, so the second
  image's delta landed on top of the first's and every decode position after it
  went negative. Fixed by making the record's staleness test single-sourced
  (`live_rope_record`), so the writer drops an outlived record exactly as the
  readers do. Scalar recipes never write a record, so Gemma could not reach it.

---

## 8. Dataflow 4 — grammar-constrained decoding

`sampling/grammar_vocab` is a from-scratch GBNF engine. The hard problem is
that **the model emits tokens but grammars are defined over characters** — a
token can partially fill, exactly fill, or overshoot a literal. The engine is
a nondeterministic pushdown automaton (many live states; an explicit
continuation stack for rule recursion) that tracks position at *character*
granularity inside the current literal.

Per decode step: `get_valid_tokens` (peek — which tokens are legal now) runs
*before* the forward pass, so its result both masks the sampler and drives the
**sparse output head** (the recipe computes logits only for legal rows of the
~150k-row head — the grammar makes the forward pass cheaper, not just the
sampling). After a token is chosen, `accept_token` advances the automaton. A
`state_version` counter makes the peek result cacheable across the two entry
points, fail-loud on staleness.

Speed comes from three layers: a **TokenTrie** narrows literal candidates
(prefix walk = partial matches, subtree = overshoots) and handles char-classes by
first char. In memory it is one sorted list, a branch being a range of it: about 2 MB,
built once at the server's start and shared by every slot (`Sampler::share_token_trie`;
until 2026-12-29 nodes with 256 branches each, 1.1 GB for Muse's 202,000 tokens and 1.6
for Qwen4's, built and freed with every request that has a grammar). **resolve-once** groups states by
`(literal, char_idx)` so the expensive grammar expansion runs once per group
instead of once per candidate token.

A fourth mechanism skips the forward pass entirely: **forced-token elision**
(`engine/decode_step`, opt-in per call). When the peek collapses to exactly one
legal token, the next token needs no model — the run of determined tokens
(capped at 64) is chained through the automaton and model state is advanced
over the whole run in a single `feed_tokens` dispatch: no decode graph, no
head, no sampling. Two bounds: elision is *token*-level (a forced string with
multiple tokenizations still branches at the token level, so it falls back to
a normal step), and it is **CLI-only today** — the server decode loop needs a
batch-aware `decode_step` variant that doesn't exist yet (TODO at the top of
the server's decode path in `engine_adapter.cpp`). The chat arms the sink only
on a recipe whose `feed_tokens_supported()` is true, so a recipe without it
(Qwen 2/3 dense) decodes every token the normal way.

Two known bugs are documented in the code and bounded **safe-by-direction**
(only ever too permissive, never blocking a legal token); the correct fix for
one was measured at 10× decode cost and consciously rejected. A downstream
validator can reject the rare over-permissive token.

---

## 9. The state model

The single most load-bearing distinction in the engine:

| | KV cache (attention) | Recurrent state (DeltaNet/SSM) |
|---|---|---|
| Update | **append** a column per token | **overwrite** one fixed-size matrix |
| Size | grows with context | constant |
| Rollback | move the position pointer (O(1) truncate) | restore a checkpoint (copy) |
| Element type | F32 default; F16/Q8_0/Q4_0 via `--kv-type` | always F32 |

**Room per slot (Qwen4, 2026-12-25).** `simple_kv_cache` allocates `n_ctx_max` rows for
every slot, and every recipe but Qwen4 keeps it that way. Qwen4's server slots take
memory as they fill (`models/qwen4_rows.cpp`; server default, `--tune slot-room=N`, 16,384
tokens a step; 0 = all from the start; never with `--expert-cache-gb`, whose memory is
checked in total before serving; the CLI keeps full slots):
- *Layout.* `state/slot_rows` says where each slot's rows begin and how many it has room
  for. All tables addressed by the same row numbers (K, V, indexer keys, the MTP head's)
  share one layout and move together, layer by layer, so that one layer at most exists
  twice (`simple_kv_cache::move_rows`). No kernel changed: Qwen4's attention reads whole
  tables by absolute row numbers, and only `make_qsa_plan` turns (slot, row) into one.
- *When.* `ForwardPassBase::grow_slots_by(step)` switches it on after every graph is
  reserved at full depth; the graphs do not depend on the tables' size.
  `make_room(slot, rows)` grows a slot before a pass writes past its end. Qwen4's own
  passes, `clone_slot` and `load_span` ask for themselves; the server asks once more for
  the whole prompt and 4,096 tokens of reply, so that a long prompt moves once. A slot
  that was cleared gives room back when it can give at least two steps.
- *Guards.* A row number past a slot's room would hit another slot's rows, and no kernel
  looks. `QsaPlanInput`, through which every pass uploads its rows, refuses a plan that
  does not fit its slot's room and a graph built for an older layout; the layout's version
  is part of both graph keys (kept checks, persistent decode). Metal memory is wired, so
  growing first asks what the machine can give (`query_expert_memory_limits`, 1 GiB to
  spare; after a sleep under `--mmap-weights` without the model's own pages, which macOS
  then counts as available, `available_beside_weights`) and otherwise fails that request by name with nothing changed.
- *Same bits* as full slots, all passes, both backends (`test_slot_rows`; real model:
  `test_qwen4_slot_room`). *Cost and gain* (M5 Pro 48 GB, AC,
  UD-IQ4_XS, DFlash2, `-c 131072 -s 2`, public text, full slots against growing ones in one
  build): memory wired by the server 26.6 → 21.7 GiB after the start, 26.9 → 22.7 at a 47 K
  conversation; same texts, same speed; a move of 32–64 K rows takes 0.07–0.12 s, of two
  slots with 180 K rows together 0.9 s. Replayed
  over 1,841 requests of real work: 2.1 GiB of tables half of the time and 3.9 at 90 %
  instead of 5.6, a move every 6 requests, 0.13 % of the server's time. The peak with two
  full conversations is what it was.
- An uncleared buffer does **not** save memory: Metal wires the whole buffer when it is
  created. `footprint` counts only pages already written and hides that.

**Window memory (`WindowKvCache`, Muse, 2026-12-29).** A layer that sees the last 2,048
tokens needs no more rows, however long the chat. 39 of Muse's 52 layers do.
- *Layout.* One piece per slot, 2 × 2,047 + 2,048 (a chunk) = 6,142 rows, or the context if that
  is shorter. Not a ring: attention reads a plain view. Before a pass that does not fit, the
  last 2,047 rows move to the front (3-7 ms, about every 4,000 tokens). Rows are named by their
  position outside and by `position - first_row(slot)` in the graph; `AttnMaskInput` takes the
  first rows, `build_causal_attention` counts from the end and needs nothing.
- *Rewind.* Free as far as the rows reach; `set_pos` refuses any other by name. Further back a
  checkpoint brings them (`CheckpointedState`), in the same set as the recurrent states. So
  Muse's slots rewind to saved points only, as hybrids do.
- *Same bits* as rows for the whole chat, behind 13,000 tokens and several moves, a prompt pass
  and 40 single tokens; after a restore, a rewind and a fork too (`test_muse_glimmer`).
- *Gain* (`--kv-f16`, one slot): K/V 3.25 -> 1.04 GiB at 64 K, 9.75 -> 2.67 at 192 K; the server
  20.0 -> 17.8 GB at 64 K. Checkpoints take up to 8 × 78 MiB of ordinary memory back. Speed
  within 3 % either way (M5 Pro, High Power Mode, two servers each).
- *Gemma* 3 and 4 have such layers (512, 1,024) and still keep full rows. The memory takes
  their window as a parameter; an image span must fit into one pass.

**KV element type.** `simple_kv_cache` takes `type_k`/`type_v`; every recipe
passes what `create_forward_pass` was given, defaulting to **F32** (the
historical, byte-identical behaviour). **`--kv-type f32|f16|q8_0|q4_0`** selects
it on both front ends; `--kv-f16` remains as an alias. Each step down is
token-stable but *not* byte-identical, so it carries the same status as
`--persistent-graph` (§10). Recurrent state is unaffected — always F32.

**The quantized types are flash-only, and that is structural, not policy.** The
materialized path transposes V (`ggml_permute(v,1,2,0,3)` then `ggml_cont`),
which moves `ne[0]` — the block dimension of every quantized type — out of
position, and Metal's `CPY`/`CONT` has no quantized *source* case, so the node
would take ggml's silent CPU fallback (§3) rather than fail. Both front ends
therefore refuse `q8_0`/`q4_0` without `--flash-attn`, fail-loud, before any
weights load (`kv_type_requires_flash_refusal`, `state/kv_cache_simple.h`).
A client that reads attention rows off the decode (the lens) must therefore
not run on a quantized cache at all — `qemmi-lens-server` refuses
`--attention-lens` with a quantized `--kv-type` directly — because the
materialized decode the tap reads would meet a quantized V on exactly that path.
126 MB** for f32 / f16 / q8_0 / q4_0. This is a **capacity** lever on the
`ctx × slots` axis, not a speed one: KV is ~1% of decode bandwidth against the
weights, so the decode ceiling is ~1% (§10, Amdahl). Note the ggml b10582
dequant-to-F16 flash pre-pass is **prefill-only** — it gates on
`src[0]->ne[1] < 32`, i.e. n_batch < 32, above our slot count.
Measured on both families at ctx 4096: Qwen3.5-0.8B 96 -> 48 MB, Gemma 3 1B
208 -> 104 MB, Qwen 3.6 160 -> 80 MB, with the greedy token sequence and the
top-5 ordering unchanged. Attention reads the cache through views whose
strides are derived from the tensor's own type, never `sizeof(float)`;
hardcoding the stride silently mis-reads a non-F32 cache instead of failing.
**That sentence described an intent the decode side did not honour until
2026-09-02**, and the gap was invisible because the two gather branches return
different types: `gather_k`/`gather_v` (multi-slot) go through `ggml_get_rows`,
which always emits F32, so a float stride is correct there; `gather_k_single`
(the B==1 fast path) returns a *view* of the cache and keeps its element type,
where the same literal mis-reads it. `build_batched_attention` and
`build_gated_batched_attention` hardcoded `sizeof(float)` in both, so `--kv-f16`
had been silently corrupting single-slot decode since it shipped — degenerate
output, not a failure. Both now use `ggml_row_size(k_gathered->type, …)`, which
is exact-identity for F32 (`4n`) and therefore byte-identical on the default
path; gated before/after on `qwen35` + `gemma3` + `qwen3` (identical output) and
by the existing `Gemma3`/`Gemma4 Tier1SingleSlotBitwise` logit memcmps. The type
contract itself is now pinned model-free by
`test_kv_cache_simple.cpp::KVCacheGatherTypeTest`.
The dtype is part of `path_tag()` and of each slot's serialized header, so a
snapshot or prefix blob captured under one KV dtype is refused fail-loud
rather than resumed under another.

They are **never unified** behind a shared base class — a common interface
would force no-ops on one side and hide the rewind asymmetry that matters for
speculative decoding and every warm-KV feature. Speculation on a hybrid either
restores a checkpoint and re-feeds (Qwen 3.5/3.6) or defers the recurrent write
until acceptance is known (Qwen4: `DeltaNetState::stage` +
`build_deltanet_commit`, or `DeltaNetState::replay` in the next check, §5). Hybrids (Qwen 3.5/3.6) carry
both kinds simultaneously, which is why every prefix-reuse feature in §6 is
**strict-append only**: an append is safe for both state kinds; a rewind is
safe only for pure-attention models.

Both state kinds, plus sampler state and token history, serialize into the
**portable session snapshot** (`src/session/` format, `session/slot_snapshot`
extraction): versioned sections, a compatibility header (backend/kernel-path
tag — cross-backend restore refuses fail-loud rather than silently degrading),
byte-fidelity gated on Metal and CPU for both families. The same machinery
backs the disk prefix library and the image-prefix cache.

**The feature ring is a third kind, and is never saved** (`state/feature_ring`,
only with a drafter). Per slot and tapped layer, F16 rows addressed by
`position % 2304`, plus the range `[lo, hi)` of positions that are right.
Writing overwrites the row 2304 positions back, so `lo` rises at the write and a
rewind (which lowers `hi`) never lowers it again. A cleared, forked or restored
slot starts empty. An empty or short range is legal: it only costs guess
quality, so snapshots, checkpoints and the conversation store, and the store's
identity, are unchanged.

**Expert streaming holds weights, not state (2026-12-20).** The expert caches and
the layer buffers (`engine/expert_store`, §5) belong to no conversation: nothing
of them is saved in a snapshot, checkpoint or the conversation store, and a
saved conversation is valid with the flag on or off because the output is
bit-identical (checked through the server in both directions, stage 3). Their memory is fixed at start; the cap that counts it is in §5.

---

## 10. Performance doctrine

All headline numbers from one setup — **Apple M1 Pro, Metal, Qwen 3.6 35B-A3B
Q2_K, baseline 19.8 tok/s (~50.5 ms/token)** — and recorded in
[`phase4-investigation.md`](phase4-investigation.md) and the plan docs. The
doctrine, each rule earned by a measurement:

- **Amdahl before code.** The proposed MoE fusion had a measured ceiling of
  1.13× (the fusable slice is ~5.7 ms of 50.5) against a claimed 3×; dropped
  without writing a kernel. The 3× came from a codebase that launches one
  matmul per expert — ours already dispatches any expert count in three
  `ggml_mul_mat_id` calls per layer.

- **Dispatch cuts, measured (Qwen4 decode, 2026-12-11).** With
  `GGML_METAL_GRAPH_DEBUG=2` the Metal backend prints one line for the first
  node of a fused group, so **the printed ops are the dispatches** (the
  members absorbed into a fusion are not printed). Per decode step on Qwen4:
  2456 before, 2178 for llama.cpp. Three graph cuts (a fourth was measured and dropped), bit-identical on every
  recipe (`logits-dump`: Qwen 3.5-0.8B, gemma-3-1b, Qwen 3.6-35B-A3B, Gemma 4
  26B-A4B, Qwen4). Cut 3 applies to every DeltaNet recipe, with no parameter;
  cut 1 needs merged tensors in the GGUF, which only Qwen4's has (the Qwen 3.5 /
  3.6 / 3.8 GGUFs store four separate tensors, and merging them would copy
  weights at load), so those recipes pass none and keep the four matmuls:
  (1) `DeltaNetShape::w_qkvz`/`w_ba`: the GGUF stores `attn_qkv_gate` and
  `ssm_beta_alpha` merged and the recipe had split them into views for four
  matmuls; one-token passes run two (**-60**); (2) one GLU node
  per SwiGLU (`ggml_swiglu_split`, -80) was measured and **not kept**: no speed
  (+0.8 % at 1 K) and the only cut that changes the numbers; (3) the DeltaNet state write is the
  plain view of the `gated_delta_net` result, so the backend fuses it into the
  op and the 2 MB scratch copy per layer disappears (**-30 ops**, and the one
  cut that is worth speed on its own: 51.3 → 53.8 tok/s alone); (4) `qsa` mask
  ops: F32 tail-mask input (no cast), `min(score, 0)` instead of
  `log(clamp(score + 1, 0, 1))`, no `cont` of a concat (**-40**). Cuts 1, 3, 4 are
  bit-identical: 2048 teacher-forced positions agree 100 % at KL 0 and a
  256-token greedy answer is identical. **Result (M5 Pro 48 GB, UD-Q2_K_XL,
  1 slot):** decode 51.6 → 55.6 tok/s at 1 K (five runs each, spread 0.5),
  49.2 → 52.5 at 32 K (four runs; the first run after a start is slower in both)
  and 47.6 → 50.1 at 64 K (one run), +5 to +8 %. **Cut 3 on the
  older DeltaNet recipes** (state write as a fusable view, no parameter any
  more; `logits-dump` byte-identical to the previous build on Qwen 3.5-0.8B,
  3.5-4B-Q8_0, 3.6-35B-A3B and, with the Gemma recipes, gemma-3-1b and Gemma 4
  26B-A4B; Qwen4 2048 teacher-forced positions byte-identical): Qwen 3.6-35B-A3B
  UD-Q3_K_XL decode at 1 K 56.4 → 59.9 tok/s (+6 %, six runs each over two server
  starts, spread 0.4); at 32 K 18.6 → 18.2, inside the noise of the attention-bound
  case (after-runs 17.4 – 19.1, before-runs 18.6 – 18.7). Qwen 3.5-9B-Q4_K_M
  (AC power; the machine drifts about 7 % slower over the half hour, so the
  pairs are read adjacent): 1 K 42.0 → 43.6 and 41.4 vs 38.9 (+4 % and +6 %);
  32 K 13.8 vs 13.7 and 12.8 vs 12.7 (no change). The merged projections stay
  Qwen4-only because the other GGUFs store the pairs as four separate tensors. Not done: the MoE routing and
  reduce fusions (`TOPK_MOE`, `MOE_REDUCE`, ~-120 dispatches, measured at ~0 on
  their own in 2026-12-11's first attempt) and llama.cpp's `TOP_K_MASK` selection
  (a full-length mask attention, a different design from our row-list one).

- **Qwen4 persistent decode graph at exact width (2026-12-12).** M5 Pro 48 GB,
  AC power, UD-Q2_K_XL, F16 KV, greedy, alternating flag off/on, one model at a
  time. The probe's ceiling (graph build + `sched_alloc_graph` = 1.4–1.6 ms of a
  18–19 ms step) is +8–9 % at a 100 % hit rate; the real hit rate is 50 % (§5),
  so ~+4 % is the expectation. **CLI** (300 tokens, `--persistent-graph`): 1 K
  (836-token prompt, ctx 4096, five rounds) **55.8 → 57.8 tok/s (+3.7 %)**,
  spread 55.6–56.0 vs 57.7–57.9; ~32 K (31.1 K prompt, ctx 32768, three rounds)
  **52.8 → 54.1 (+2.5 %)**; hit rate 50.0 % and 49.7 %. **Server** (`-c 33000
  -s 3`, `decode_ab.py` 256 tokens, three alternating rounds, with the headroom
  reserve): one stream 1 K **56.0 → 57.7 (+3.0 %; medians 55.97 → 58.38, +4.3 %)**,
  32 K **53.1 → 55.6 (+4.7 %)**, hit rate 49 %. A hit's compute is ~0.9 ms
  shorter than a freshly allocated graph's (15.7 vs 16.5 ms), the same effect the
  probe saw on Qwen 3.6 (`~/qwenium-traces/qwen4-graph-overhead.md`), which is
  why the server gain exceeds the hit-rate arithmetic.
  **Several concurrent streams are neutral:** the key changes on every
  completion by either stream, so the hit rate is 0–25 % (5 % in the 8 K
  two-stream phase) and the gain is nil by construction. Aggregate tok/s over the
  window where every stream decodes, off → on: 2 streams 1 K prompts
  77.4 → 77.3 (−0.1 %), 2 streams 8 K 75.3 → 75.3 (−0.1 %), 3 streams 8 K
  88.3 → 89.0 (+0.8 %, noise). Before the headroom sweep the 8 K two-stream
  aggregate was **75.6 → 71.0 (−6.0 %)**: a miss on the dedicated scheduler
  allocated in 3.0 ms against 1.5 ms on the main one (instrumented, 2 slots, 8 K;
  build and compute were equal), because its Metal buffer was reallocated on ~half
  the misses (§5). Without any reserve the single-stream server gain was nil
  (55.2 → 55.3, 52.1 → 52.2). **GPU cost:** the reserved dedicated buffer is
  **150.6 MiB** at `-c 33000 -s 2` and **226 MiB** at `-s 3` (it scales with
  slots and the context ceiling; the CLI's unreserved buffer measured 8.6–21 MiB
  at ctx 2560 in the test). Bit-identity: logits bitwise over 240 steps in each of
  five cases (1 K and 2 K contexts, 1 and 2 slots, a prefill and a slot-set
  change in between); CLI greedy output byte-identical to the unmodified build
  and to flag-off at 1 K and ~32 K; server completions (3.3 K and 26 K prompts,
  300 tokens) identical flag on vs off. Data and scripts:
  `~/qwenium-traces/qwen4-graph-reuse*`.

- **Decode fusion, what a one-token step pays for (Qwen4, 2026-12-12).** A
  step is ~2,300 Metal dispatches and ~1,500 memory barriers. **The cost
  follows the barriers (serial levels), not the dispatch count:** removing 240
  dispatches that add no level saved 0.05 ms, while removing 455 barriers'
  worth of chain saved 1.4 ms. Judge a fusion by the levels it removes, with a
  timing-only ablation, before writing a kernel. Data and method:
  `~/qwenium-traces/qwen4-decode-fusion-plan.md`.
  - **Graph reorder cache (`patches/0006`, every recipe, always on).**
    `ggml_graph_optimize` costs ~0.5 ms of CPU on every allocated graph (4,700
    nodes), with the GPU waiting. The backend now keeps the last 16 orders,
    keyed by everything the reorder reads and compared word for word, so a hit
    returns exactly what a fresh reorder would (verified on 500+ hits by
    recomputing; logits byte-identical on Qwen 3.5-0.8B, Qwen 3.6-35B-A3B,
    gemma-3-1b, Gemma 4 12B and Qwen4). A hit still costs ~0.2 ms (grouping and
    key). Widening the reorder's list of movable ops was measured and dropped:
    +0.3 tok/s, inside the noise, and a miss then costs ~5 ms.
  - **DeltaNet gates (`patches/0007`/`0008`, Qwen4, on unless the pass reads
    intermediates).** `deltanet_gates` builds `sigmoid(beta)` and
    `softplus(alpha + dt_bias) * a_log` in one dispatch;
    `deltanet_post_state_sigmoid` fuses the sigmoid output gate with its norm.
    The kernels repeat the arithmetic (and the row-sum layout) of the kernels
    they replace, so the bits are the same (`deltanet-gates-tests`,
    `qwen4-fused-gates-tests`). **Unfused-for-readout rule:** a pass with
    attention taps, an MoE routing capture or a hidden output
    (`ForwardPassBase::reads_intermediates`) builds the plain ops, except that
    a tap alone leaves Qwen4 on its fast ones (`Qwen4ForwardPass::plain_ops`,
    2026-12-31: its table does not come from them, §12), and the
    choice is part of Qwen4's persistent-graph shape key.
  - **Expert matrices keep every SIMD lane busy (`patches/0010`, by shape,
    always on, 2026-12-23).** Below 32 rows `MUL_MAT_ID` runs one product per
    (row, expert) pair. ggml's Q4_K kernel hands a SIMD group four blocks of a
    row at a time; Qwen4's `ffn_down_exps` rows have two, so half of the lanes
    idled. The variant `kernel_mul_mv_id_q4_K_f32_2blk` (512 inputs) puts 16
    lanes on each block, and `kernel_mul_mv_id_iq4_xs_f32_r8` (2048 inputs and
    more: `ffn_gate_exps`, `ffn_up_exps`) takes 8 rows per SIMD group, not 2.
    Any other type or shape, and a row count that is not whole threadgroups,
    keeps ggml's kernel; the prompt path (32 rows and more) is untouched. **Not
    bit-identical** to the kernels it replaces (another order of additions),
    with the same error against an exact product (`expert-lanes-tests`).
    Measured on the M5 Pro, UD-IQ4_XS, same words, only the Metal library
    swapped, verify pass in ms: 5 rows 30.9 → 29.5, 8 rows 37.9 → 35.1, 12 rows
    53.3 → 48.5, no change at 1 and 2 rows; first choice equal at 636 of 636
    words. Data: `~/qwenium-traces/own-kernel` (local).
  - **An expert that several rows picked is opened once (`patches/0011`, by
    shape, always on, 2026-12-23).** In a verify pass 5 rows make 40 picks of 26
    different experts, 8 rows 64 of 36, and the kernels above read an expert
    again for every pick. For `ffn_down_exps` (the Q4_K shape of `0010`, from two
    rows on) `kernel_mul_mv_id_shared_list` writes the different experts with
    their picks behind the result (where the prompt path's kernel keeps its
    maps; `get_alloc_size` reserves the larger of the two), and
    `kernel_mul_mv_id_q4_K_f32_2blk_shared` runs one job per different expert,
    dispatched indirectly with the count from that list: unpack once, multiply
    per pick. A matrix that is not 16-byte aligned falls back to `0010`; an id
    of -1 gives zeros, as before. **Not bit-identical** (order of additions),
    same error against an exact product (`expert-lanes-tests`, also with missing
    experts). Tried and dropped: the same for `ffn_gate_exps`/`ffn_up_exps` (no
    gain), and the GPU's matrix units (a further row on an open expert costs
    0.3 µs, opening one 2.2 µs, so arithmetic is not the cost). Verify pass in
    ms, same words, two to five alternating pairs: 3 rows 25.8 → 25.4, 4 rows
    28.1 → 27.3, 5 rows 29.4 → 29.0, 8 rows 34.9 → 34.0, 12 rows 48.1 → 46.3, no
    change at 1 row, 2 rows inside the noise; first choice equal at 1,273 of
    1,274 words. Data: `~/qwenium-traces/own-kernel` (local).
  - **Result (M5 Pro 48 GB, AC, UD-Q2_K_XL, CLI, 256 greedy tokens, six
    alternating runs, text identical), decode tok/s:**

    | | b13175 | + reorder cache | + DeltaNet gates |
    |---|---:|---:|---:|
    | 1 K | 55.8 | 58.7 | **59.8 (+7 %)** |
    | 1 K, `--persistent-graph` | 58.4 | 60.2 | **61.4 (+5 %)** |
    | 32 K | 52.1 | 53.9 | **54.5 (+5 %)** |
    | 32 K, `--persistent-graph` | 54.2 | 54.5 | **55.1 (+2 %)** |

    The 32 K runs spread ±1.5 tok/s, so the small steps there are not resolved.
    Server (`-c 33000 -s 3`, base → all three, three alternating starts,
    medians; aggregate over the window where every stream decodes): 1 stream at
    1 K 55.2 → 59.5, 2 streams at 8 K 71.5 → 78.1, 3 streams at 8 K 83.0 → 88.0
    (the multi-stream runs spread ~8 tok/s). Each stream's text is identical
    between the two builds.
    Not built: fused hyper-connection mixer matvecs (ablation bound 0.7 ms) and
    a QSA selection op.

- **The CPU side of a Qwen4 speculative round (2026-12-22).** M5 Pro 48 GB, UD-IQ4_XS + DFlash2, 1 slot,
  temperature 1 seed 0, 32 K context, 3 public-text prompts of ~10 K and ~22–28 K tokens per condition, base and new
  launched alternately (the machine's speed drifts ±15 % over an hour, so only same-window pairs count; text and
  draft/accept counts identical in all 122 requests). A round is 33.4 ms (warm table, 9 K) of which the CPU shows
  as 1.9 ms of gaps: the verify graph's build 0.36 + allocate/split 0.99 ms, the drafter's two small passes, the
  commit's allocation, the logits copy 0.11 ms and the walk 0.13 ms. **Kept:** the n-gram row prefetch — a cold
  table (page cache emptied with `msync(MS_INVALIDATE)`) −2.7 ms a round at 9 K (−6.8 %) and −2.1 ms at 28 K
  (−5.1 %), prompt reading +7.5 % and +5.6 %; warm, within noise (−0.2 ms) — and the drafter's last projection
  pass merged into its block pass (−0.28 ms a round, one submission fewer). **Did not pay:** a retained verify
  graph per row count (the QSA plan's `n_pool` grows by one every 4 tokens and `n_new`, K vary: an exact key
  repeats in 8.4 % of rounds with one retained graph, 10.1 % with 2–16, so ≤ 0.14 ms a round, and each graph
  needs its own arena and scheduler buffer); formatting tensor names (our own `snprintf` is ~0.06 ms; the rest
  of `vsnprintf` is inside ggml-metal's pipeline lookup and ggml's view/reshape naming). The rest of the gap is
  GPU work: the expert reads (8.95 ms against a 5.15 ms read-once floor) and ~1,200 small dispatches.
- **Reading a prompt with a cold n-gram table (2026-12-24, kept).** On the
  server, M5 Pro, UD-IQ4_XS + DFlash2, 10 K-token public prompts, old and new
  started in turn (two pairs, both orders): 878–906 tok/s before, 1,007–1,098
  with the next chunk's rows paged in during the chunk before it, 1,106–1,165
  with the table in memory (old and new alike). The GPU waited 2.6–3.0 s per
  prompt before, 0.6–0.7 s now, half of it before the first chunk, which nothing
  can announce. 12 of 12 answers identical. Daily reading (855–895 tok/s) was
  the cold case: a new file's n-grams are mostly not in memory. A 100 ms delay
  before the rows read ahead, to keep the 16 threads off the CPU part of the
  current chunk, changed nothing and was not kept. GPU split of a 2,048-token
  chunk at 8 K (1,772 ms; one kind of work off at a time): attention 28 %,
  ordinary matmuls 20 %, experts 20 %, DeltaNet 11 %, all small steps ~20 %.
- **Shared reading: the attention of a Qwen4 prompt chunk (2026-12-24, kept).**
  One list per token makes every query head read its 2,048 rows for itself, 28 %
  of a chunk. All heads of a token attend the same rows, and the 8 query heads of
  one K/V head also the same K and V, so they are 8 neighbours without any waste;
  4 tokens need 1.6 (8 K) to 1.75 (27 K) lists together. `ggml_qsa_attn` first
  marks, per 4 tokens, the picked blocks with a bit per token and writes them as
  one list (0.4 ms for a chunk's 10 layers), then multiplies tiles of 32 queries by
  16 rows on the matrix units, the rows fetched through the list into threadgroup
  memory. A list has its true length, so there is no cap and no padding; the scratch
  behind the result is 25 MB per chunk. Same rows per token, **not bit-identical**
  to one list per token (another kernel, other rounding), the same error against
  exact arithmetic (`QsaAttn.*`: 3.5e-4 against 3.1e-4 for the worst token).
  M5 Pro 48 GB, AC, UD-IQ4_XS, n-gram table in memory, the two ways in turn in one
  process, medians of 4 to 5 pairs, ms per 2,048-token chunk: 1,781 → 1,377 at 8 K
  (+29 % tok/s), 1,881 → 1,476 at 27 K (+27 %), 1,962 → 1,575 at 64 K (+25 %);
  1,000 tokens +27 %, 256 +19 %, 64 +9 %, 32 +2 % (at 8 K; at 64 K 32 tokens are
  even). Server, 10 K-token prompts, old and new in turn: 1,128–1,172 → 1,462–1,498
  tok/s on a warm table, same memory. Quality on public text, 8,192 scored
  positions at 8 K and 18 K: negative log-likelihood of the text −0.0012 ± 0.003 per
  token against one list per token; KL distance 0.014 and 0.020, where today's way
  read in chunks of 1,024 instead of 2,048 moves by 0.011 and 0.018; same first
  choice 97.0 % (that yardstick 97.3 %). **What did not pay:** ggml's own kernel with
  one list per 32 tokens, which must copy the rows together first (−138 to −173 ms a
  chunk over the depths of real reads, less the deeper the chat). Data:
  `~/qwenium-traces/reading-map` (local).
- **One visit per expert: the routed experts of a Qwen4 prompt chunk (2026-12-24, kept).**
  A 2,048-token chunk makes 16,384 picks of 256 experts, 64 per expert on average.
  `ggml_mul_mat_id` opens an expert once per 32 of them and per matrix, and carries
  every token's numbers into that order and back three times: of 349 ms per chunk only
  ~158 are arithmetic. `ggml_moe_swiglu` sorts once (a stable counting sort in one
  threadgroup, 0.17 ms per layer), copies the inputs in that order as F16, multiplies
  tiles of 16, 32, 64 or 128 tokens with 32 rows of gate and 32 of up (then 64 rows of
  down) on the matrix units, the number of threadgroups read from the sort's result
  (indirect dispatch), and adds up at the end. F16 between the steps saved another
  17 ms per chunk against F32; the largest weighted output in 12 K tokens of public
  text is 1,001, F16 ends at 65,504. The scratch behind the result is 85 MB per chunk
  and replaces ~200 MB of intermediate tensors. **Not bit-identical** to the three
  products (other rounding), the same error against exact arithmetic
  (`MoeSwiglu.*`: 3.60e-3 both for the worst token), the same bits in every run and
  for chunks of 1,024 and 2,048 (8 K tokens read, then every logit of 1,536 positions).
  M5 Pro 48 GB, AC, UD-IQ4_XS, the two ways in turn in one process, medians of 3
  pairs, ms per 2,048-token chunk: 1,378 → 1,273 at 8 K (+8.3 % tok/s), 1,467 → 1,363
  at 25 K (+7.6 %); 1,000 tokens +6.5 %, 512 +4.8 %, 256 +1.8 %, 128 and fewer
  nothing, hence the limit of 256. Server, 10 K-token prompts, old and new in turn:
  1,409–1,483 → 1,500–1,622 tok/s, same memory. Quality on two public texts, 3,072
  scored positions each: negative log-likelihood −0.0056 ± 0.0050 and +0.0015 ± 0.0033
  per token against the three products; KL distance 0.014 and 0.011, as large as the
  step to shared reading. Data: `~/qwenium-traces/reading-map/one-visit` and
  `.../experts` (local). Since `patches/0016` (same day) the matrix units add up in F16
  there: −40 ms per chunk, the error of the worst token 3.71e-3 instead of 3.60e-3
  (the test allows 1.3× the three products' error, before 1.1×). The largest result of an
  expert in 16 K tokens of prose and code is 1,121.
- **One-trip streams: Qwen4's hyper-connection mixers in a prompt chunk (2026-12-24, kept).**
  Mixing four streams 80 times was the largest block of small steps, ~210 of 1,270 ms:
  the normed streams, the gates and the streams themselves went to memory and back at
  full size, ~570 MB per mixer. `ggml_hc_mix` folds the norm's weights into the unpacked
  matrix and its scales onto each stream's partial products (stage `down`, then `fold`),
  and uses the gates of a tile up in threadgroup memory (`up`). Three things decided the
  speed, all measured: (1) one tile per stream, because a tile over all four is a chain of
  256 steps and leaves cores idle (256 rows cost 27 ms per 80 mixers at 512 tokens and
  35 at 2,048; per stream 10 and 35); (2) 32 rows per tile in `up` (38 ms; 64 rows need
  20 KB of threadgroup memory and take 53); (3) the four rows of the way back and the
  norm's scales are done by the threads while the matrix units have the same numbers in
  hand (free; as passes of their own 24 and 9 ms). Streams in F16: the largest number in
  prose and code is 2,373, F16 ends at 65,504; BF16 was worse in the quality check.
  **Not bit-identical** to the separate steps; error of the worst token 6.1e-4 (mix) and
  1.4e-3 (weights) against 5.0e-4 and 2.2e-3 (`HcMix.*`); the same bits for a token in
  every chunk length and every run. M5 Pro 48 GB, AC, UD-IQ4_XS, the two ways in turn in
  one process, medians of 5 pairs, before `0016`: 1,272 → 1,177 ms per 2,048-token chunk
  at 8 K (+8.1 % tok/s), 1,000 tokens +9.6 %, 512 +11.5 %, 128 +14 %, 32 +16 %; 16 tokens
  −12 %, hence the limit of 32. With `0016`: 1,138 ms, +11.7 % together (another process);
  at 25 K the streams alone give +6.3 %. Server, 10 K-token prompts, old and new in turn: 1,583–1,623 → 1,688–1,826 tok/s,
  same memory. Quality of both together against ggml's own steps, 8,192 scored positions
  each on prose and on code: negative log-likelihood −0.0041 ± 0.0029 and 0.0000 ± 0.0015
  per token, KL distance 0.020 and 0.007; rounding one single step once moves the prose by
  0.013 to 0.017. **What did not pay:** F16 sums in ggml's own matrix kernel for F16 inputs
  (1.22× alone with 4-bit weights, −7 ms of 1,137 in the model: unpacking Q5_K is what
  takes the time there); making the inputs F16 inside the matrix kernel (0.85×). Data:
  `~/qwenium-traces/reading-map/half` (local).
- **The DeltaNet recurrence in blocks of tokens (2026-12-24, kept; every DeltaNet recipe).**
  ggml's Metal kernel walks a pass token by token on the ordinary cores: 156 of 1,138 ms
  per Qwen4 chunk. Inside a block of 32 tokens a token's dependence on the ones before it
  is a triangular system without the state in it, so `patches/0017` makes its inverse and
  the factors of the output for all blocks at once, then takes the state from block to
  block with five small matrix products on the matrix units (128 chains: 32 heads by 32
  rows of the state). It sits inside the op (`ggml_metal_op_gated_delta_net_use_blocks`):
  passes of 96 tokens and more, one sequence, one decay per head, 128 numbers per head, no
  replay, GPUs with matrix units. The tokens behind the last whole block, decode steps,
  verify and kept check passes, other GPUs and the CPU keep the walk. `DeltaNet` now hands
  over Q and K once per K head and lets the op repeat them (staging and replay buffers
  still hold them repeated), so two V heads share a block's products. **More exact than the
  walk**, 4e-7 against 1e-5 of the output on three layers of real numbers, because it stays
  F32 and leaves out matmul2d's `relaxed_precision`: with that flag, which ggml's matrix
  kernels set, F32 operands are shortened and the output is off by 1e-3. Not the same bits
  as the walk; the same bits in every run and for a pass cut at a block edge, so chunks of
  1,024 and 2,048 tokens still agree (`GatedDeltaNetBlocks.*`). Scratch 17 MB per chunk.
  M5 Pro 48 GB, AC, both ways in turn in one process, medians of 5 pairs: Qwen4 UD-IQ4_XS at
  8 K 1,126 → 1,048 ms per 2,048-token chunk (+7.4 % tok/s; the shared keys gave another
  12 ms before that), 1,000 tokens +5.0 %, 512 +3.7 %, 128 +0.8 %, 64 −1 %, hence the limit
  of 96. Chunks of 1,024: Qwen3.5-0.8B +7.8 %, Qwen3.5-9B +1.6 %, Qwen3.8-9B +2.7 %,
  Qwen3.6-35B-A3B +5.4 %. Quality over 2,048 scored positions: KL distance 5e-7 to 8e-7 for
  the dense ones, 1.5e-3 for Qwen3.6; Qwen4, 4,096 positions, −0.003 ± 0.004 per token and
  0.019, as much as any rounding moves it. Server, 10 K-token prompts, one-trip streams and
  this together against the build before both, old and new in turn: 1,595–1,626 → 1,944–1,992
  tok/s (first request of the first start 1,696, G there 1,821), same memory. **Tried:** half-size
  numbers with relaxed precision, another 23 ms per chunk for an error of 5e-4: not taken.
  Data: `~/qwenium-traces/reading-map/blocks` (local).
- **Matrices in rotated whole numbers (2026-12-24, kept; Qwen4's prompt chunks).**
  The ordinary matrices were ~270 of 1,048 ms per chunk, and unpacking their 5-bit weights
  the limit (above). The M5's matrix units multiply I8 1.6 times as fast as F16, but one
  scale per row and per token is coarse where a few numbers stick out. `ggml_mul_mat_rot`
  rotates both sides by the Hadamard matrix first (known from quantization work, e.g. QuaRot,
  arXiv 2404.00456): on real inputs that makes the results 1.8 to 2.7 times as exact
  (`attn_qkv_gate` 4.8e-3 instead of 1.0e-2, `attn_v` 8.7e-3 instead of 2.4e-2). The weights lie
  ready as I8, so nothing is unpacked; a token is rotated by one SIMD group in its registers
  (0.08 ms per 2,048 tokens), tiles are 128 tokens by 64 rows over the whole length.
  Qwen4's own matrices, 2,048 tokens, against ggml's kernels: `attn_qkv_gate` 4.92 → 2.05 ms,
  `attn_q` 2.90 → 1.36, shared expert 0.25 → 0.18 per matrix. **The output projections stay as
  they are:** `ssm_out` comes out 6.9 % off (4.2 % without the rotation), `attn_output` 4.4 %,
  probably because their results are small sums of large parts; that gives up 28 ms. M5 Pro 48 GB,
  AC, UD-IQ4_XS, the two ways in turn in one process, medians of 5 pairs: 1,048 → 929 ms per
  2,048-token chunk at 8 K (+12.8 % tok/s), 1,107 → 986 at 25 K (+12.2 %); 1,000 tokens +11.4 %, 512 +10.0 %, 256 +7.8 %, 128
  +2.5 %, hence the limit of 128. Server, 10 K-token prompts, old and new in turn, second
  starts: 1,936–1,992 → 2,116–2,247 tok/s (first starts 1,845–1,958 → 1,949–2,242), 22 → 23 GB;
  writing as before. Quality against the file's matrices, 4,096
  scored positions each: negative log-likelihood +0.0009 ± 0.0056 per token on prose and
  −0.0004 ± 0.0026 on code, KL distance 0.026 and 0.009, about 1.4 times what rounding one single
  step once does there (0.018 and 0.007). Price: 1.07 GB. **Not bit-identical**; the same
  bits for a token in every chunk length and every run (`RotatedMatrix.*`). Lossless packing of
  the Q8_0 matrices was looked at and dropped: they hold 7.4 of 8 bits. Data:
  `~/qwenium-traces/reading-map/whole-numbers/rotated` (local).
- **Qwen4: the index searched in place (2026-12-26).** A check gets dearer with the length of
  the conversation, by the same amount whatever its width: +2.4 ms at 100 K against 10 K, +4.0 at
  180 K (so the cost table for guess lengths needs no length). Parts switched off one at a time in
  the real check, 9 K → 100 K, GPU ms: copying the pooled keys of all blocks out of the table and
  widening them to F32 0.10 → 1.23, scoring 0.11 → 0.65, top-k 0.09 → 0.36, reading the chosen
  rows 1.68 → 1.79; the CPU's lists and masks 0.17 → 0.30. The copy is gone for a pass of one slot:
  `ggml_lightning_indexer` takes F16 keys at any distance, no patch needed. The same conversation in
  two slots of one program, copy and view in turns, M5 Pro 48 GB, AC, UD-IQ4_XS, checks of 3 to 5
  tokens: 27.1 → 26.2 ms at 77 K (−0.86), about −2 at 120 K (scattered), nothing at 9 K.
  **Bit-identical** (1,776 checks of 1 to 11 tokens, every score; `Qsa.KeysReadInPlaceDoNotChangeABit`).
  Data: `~/qwenium-traces/price-depth` (local).
- **Qwen4 cold prefill, where the time goes (2026-12-11, nothing kept).** An
  8 K-token prompt (4 chunks, UD-Q2_K_XL, M5 Pro, 1 slot) takes 6.8 s of graph
  compute; each group was removed in turn (timing only, numbers ignored, an
  env-gated hook, reverted): QSA attention layers 2.3 s (`flash_attn_ext_rows`
  1.6 s, selection = indexer score + top-k + row lists 0.4 s), MoE blocks 1.65 s,
  the DeltaNet pre-state + recurrence + state write 0.4–0.5 s, hyper-connection
  mixers, n-gram, embedding and head 0.9 s (all three of attention, DeltaNet
  and MoE off), the rest is the projections. At 31 K tokens (29 s) the row-list
  attention is 9–11 s (30–35 %) and selection 2.3 s. Ablating the DeltaNet or
  the SwiGLU is not a valid probe: it changes the router's input and the expert
  load, and the time moves with it. Measured with the same server, ctx and
  alternating starts, llama.cpp b13175 (`-b 2048 -ub 2048`) is 1.09–1.12× faster
  (1266 vs 1158 tok/s at 5.7 K, 1195 vs 1078 at 27 K), not the 1.3–1.45× of the
  first A/B; a run beside other GPU work reads 5–20 % slow, so only alternating
  A/B starts are comparable. **Tried, no gain (all inside the 2–3 % noise, or
  worse): ** `ggml_swiglu_split` for the expert and shared SwiGLU (prefill ±1 %);
  one `flash_attn_ext_rows` call per 2048 queries instead of 16 of 128 (8 K
  equal, 32 K **−9 %**: the smaller calls keep each query group's selected rows in
  cache); 4 instead of 32 KV workgroups in the vec kernel for a large batch of
  slices (8 K +3 %, 32 K −2…−9 %, 2 K +34 % in one run and +0 % in the next);
  one pre-state op that normalizes the 16 Q and K heads and leaves the repeat to
  `gated_delta_net`, which broadcasts `i % ne1` on both backends (bit-identical
  by construction, not byte-checked; 8 K 1112 vs 1112 tok/s). Grouping queries so that a slice
  holds 8–32 of them (llama.cpp's `n_group`, which puts the matrix kernel on
  the attention) needs the union of the group's picked blocks: 2 × 2048 rows
  at 8 K, 7–9 × at 32 K (measured), so it pays only below ~8 K (large groups; the
  heads as neighbours and groups of 4 do pay, see shared reading above). The prefill is
  near the matmul ceiling (3 B active parameters × 2 FLOP × 2048 tokens ≈ 12
  TFLOP per chunk in ~1.7 s). **Not the ggml version (2026-12-12):**
  `test-backend-ops` built from b12541 and b13175, timed at these prefill shapes
  (MUL_MAT_ID iq3_xxs/iq3_s/iq4_xs, the q5_K/q8_0 matmuls, `flash_attn_ext_rows`,
  `gated_delta_net`, n = 2048), gives ratios 0.92–1.02: a bump buys ~0 % here, as
  it did for decode in 2026-09. What is left against llama.cpp is graph-level
  (it fuses more node groups per step); closed as not worth it (~6 s on a 60 s
  compression). The bump itself landed 2026-12-12 (b13175, §3).

### MoE routing replay (`RoutingSource`, 2026-09-16)

A MoE router's top-k is an `argmax`: a discrete choice with no margin. Perturb
the arithmetic by ~1e-4 — a different prefill shape, batch width, driver or
ggml build — and a different expert runs. That is why MoE receipts are
reproducible *per configuration* and not *across* them, while dense stacks under
the same perturbation are token-identical 15/15.

**The seam.** `moe_build_expert_idx()` (`src/layers/moe.h`) produces the top-k
index operand `ggml_mul_mat_id` already takes, from one of two sources:

- `RoutingSource::Router` — argsort the router logits, name it `moe_idx.<il>`.
  The default, and byte-identical to the behaviour that predates this.
- `RoutingSource::Replay` — an I32 graph input `moe_routing.<il>`, filled by
  `RoutingReplayInput` from a `RoutingTrace`.

Selected once by `DecodePolicy::routing_source()`; capture mirrors the attention
taps (`mark_moe_routing` → `alloc_readback_graph` → compute →
`read_moe_routing`, which refuses any other allocation). **Fixed 2026-09-27:**
capture used a plain alloc, and `mark_moe_routing` only flags nodes the graph
already has, so a captured prefill after a longer uncaptured one of the same
shape inherited a plan in which `moe_idx` was scratch — the recorded experts
were wrong in 40/40 layers (Qwen3.6-35B-A3B) and 29/30 (gemma-4-26B-A4B), with
no error (`RoutingCaptureAfterSameShapePassGetsItsOwnPlan`). On a server this
was the long-standing "first extract after start routes differently": the
start-up plan made its recorded trace wrong while its output was right (A/B:
digest `05841bf8…` vs `4bd3c2dc…`, identical after the fix;
`server_routing_replay_smoke.sh` gate 0).
**Only the discrete choice is pinned** — the router matmul still runs and the
gating weights are still gathered from the real logits at the replayed indices.

It is a FREE function, not a method, because Qwen's `MoELayer` and Gemma 4's
`build_moe_geglu` are structurally different layers (dual-FFN vs plain MoE,
GeGLU vs SwiGLU, shared expert vs none) that select experts with identical
lines. One place decides for both families.

**Measured** (warm prefill split, 15 documents EN+DE, last-position logits;
replay control bitwise-identical 15/15 on both, determinism control likewise):

| | unpinned worst | pinned worst | that family's dense band |
|---|---|---|---|
| Qwen 3.6-35B-A3B | 1.167e+00 | **1.447e-02** | 1.384e-02 (9B) |
| Gemma 4-26B-A4B | 2.620e+00 | **7.141e-01** | 1.054e+00 (12B) |

Both land in their own family's dense band — the regime that passes the drift
gate. Raw |Δlogit| is **not** comparable across families: Gemma's dense stack
drifts ~76× more than Qwen's under the identical perturbation, so a pinned arm
is judged against its own family's dense reference and never against a fixed
threshold or a reduction ratio.

**One non-obvious invariant.** On the Replay path `ggml_set_output(logits)` is
required. Removing the argsort removes the router logits' only node consumer —
the sole remaining reference is a reshape *view* — after which the allocator
reuses that buffer before the gating weights are gathered from it. The selection
is then perfectly correct and the weights are garbage, which is worse than not
pinning because it looks like it works. Qwen never exposed it; Gemma 4 did, at
22 logits with provably identical replayed ids. Cost: `n_experts × n_tokens × 4`
bytes per MoE layer that the Router path does not pay.

- **Ask launch-bound or math-bound first.** DeltaNet's cost (~29 ms/token,
  the biggest slice) was dozens of tiny op launches, not its matmul (8.4% of
  the layer). So the fusions target the small ops; the matmul stays native.
- **Two signals or it didn't happen.** The two shipped fused kernels
  (`deltanet_post_state`, `deltanet_pre_state`, ~+7% tok/s combined) had to
  show up in both per-step timing and end-to-end tok/s — Metal per-step
  numbers swing ±25%.
- **Read the dispatch source before the stopwatch — it predicts, and a
  wall-clock number only describes.** The 2026-08-30 batch-scaling sweep is the
  doctrine's own counterexample and its best instrument at once. *Amdahl before
  code* and *two signals* both held — nothing below was called on a single
  reading. What was new is that **every discontinuity in the curves was located
  in `ggml-metal-ops.cpp` and predicted before it was measured**, then found:
  the `mul_mv_ext` gate at `ne11 ∈ [4,8]` for K-quants predicted that **B=4
  would be absolutely cheaper than B=3** on Q4_K_M (measured 137.4 vs 143.8 ms,
  3/3 passes, against 2.2% spread); the kernel's rows-per-threadgroup table
  (`…5→5, 6→3…`) predicted a free 3rd lane and a cliff at B=5→6 (measured
  108.2→106.7, then **+46.3 ms for one lane**); `ne11_mm_min = 8` predicted the
  marginal collapse above B=8 (measured ~2 ms/lane from B=10). A source-read
  that names *where* the step will be is a stronger instrument than a
  wall-clock number that only says *how big* — and it is what turned an
  ambiguous null into a diagnosis: the July `QINF_BATCH_IDENTICAL` control read
  as "MoE decode is not weight-read bound" was in fact `mul_mv_id`'s
  per-*(expert, token)* grid being structurally unable to share a weight load,
  confirmed by the same control running as a clean no-op on a dense recipe.
  **The corollary is the inherited-number rule:** `ms/step ≈ 20 + 25.6·B` and
  its "1.76× ceiling" were a Qwen 3.6 measurement propagated into six documents
  as a cross-family constant — by a probe that was hard-gated to `qwen35moe`
  and *could not have taken the comparison*. Re-measured, the same recipe fits
  `12.3 + 21.0·B` and its ceiling **fell** to 1.59×, while a dense recipe
  reaches 9.60× at B=32. Point-in-time numbers get a named model, not just a
  named setup. Provenance:
  [`note-batch-scaling-cross-family.md`](note-batch-scaling-cross-family.md).
  **Superseded upstream at `b12541`:** ggml's few-row MMA `MUL_MAT` (2–16 rows,
  each weight dequantized once for all rows) removes the B=3 penalty. On
  Qwen3.5-9B Q4_K_M, B=3 went from 138 to 98 ms/step and B=4 from 133 to 113
  ms/step, so B=3 is again cheaper than B=4. Qwen3.6 3-token verify went from
  60.9 to 49.8 ms, and 4-token from 60.4 to 55.2 ms. B=1 and 1–2-token verify
  are unchanged (M1 Pro, interleaved old/new pairs, 2026-11-19).
- **Deleting is optimizing.** TurboQuant/SnapKV removed (wrong constraint for
  the envelope); norm fusion never attempted (1.7% ceiling); conv fusion
  deferred below the agreed µs bar.
- **The head is skippable.** The sparse output head (§8) and prefill-head
  slicing are explicit caller switches, never silent engine choices.
- **Kill per-step overhead, not per-step math.** The persistent decode graph
  (§5) attacks the ~12 ms/step galloc replan `decode_breakdown` localized —
  not the compute. Measured **1.32× decode on Qwen 3.6 35B-A3B Q2_K (20 → 27
  tok/s), stable across 3 runs**, matching the standalone probe's 1.28×
  per-step prediction (two signals). Provenance:
  [`plan-persistent-decode-graph.md`](plan-persistent-decode-graph.md),
  `note-decode-overhead-probes.md` (local). It is
  opt-in because the enabling bucketing is token-stable-not-byte-identical
  (§11) — a case where a measured win deliberately did NOT become the default.

The scoped-but-unbuilt frontier is the ANE output head
([`plan-ane-lm-head.md`](plan-ane-lm-head.md)): a new backend beside the GPU,
used only for the output-head matmul, overlapping with the next token's body.

---

## 11. Correctness doctrine

- **Byte-identical extraction gates.** Any refactor of the forward pass must
  produce bit-for-bit identical logits before/after, on a Qwen *and* a Gemma
  model. Extraction and optimization are never combined in one step. Compare
  runs with the same call history, on one ggml pin: a repeated prefill inside
  one process can drift (§12), and a pin bump is gated token-stable (§3).
- **…except where the hardware forbids it.** Metal selects different kernels
  by matmul batch size (matrix×matrix vs matrix×vector), and float addition
  isn't associative — so any transform that changes batch shape (batching,
  head slicing, warm-vs-cold prefill) cannot promise bit-identity. The
  standard gate there is **token-stable + loose logit ceiling**, with the
  strict bitwise test kept but `DISABLED_` and documented. The spec bent, not
  the code. Surfacing this conflict is a standing decision rule, not a
  one-off.
- **Fail-loud at module boundaries.** Errors name the slot/parameter, the
  expected value, and the actual value, in that order (`qinf_error.h`). No
  silent fallbacks, no best-effort recovery: a missing tensor kills the load,
  a wrong-dim vision projector refuses to encode, a version-mismatched
  snapshot refuses to restore, a request with a `conversation_id` (removed) tells the
  client to resend history, and **a failed graph compute stops the pass** rather than
  letting the caller read an uncomputed buffer (`engine/graph_compute.h`).
  On Metal that check comes one compute late (known gap, §6).
  That last one was absent from the text path until 2026-08-29 — ggml-metal
  returns `GGML_STATUS_FAILED` on a command-buffer failure (usually GPU OOM)
  and latches it, and every text-path site discarded the status, so the engine
  decoded fluent nonsense and once caused a misdiagnosis. The vision encoders
  had always checked. Detection belongs to the engine; **containment belongs to
  the caller** — the server fails that batch's requests and keeps serving (its
  inference loop is a bare `std::thread`, so an escaping throw would kill the
  process), the CLI reports and exits non-zero.
- **The cross-family rule keeps abstractions honest.** An interface validated
  only on Qwen is presumed Qwen-shaped until a Gemma recipe proves otherwise.
  The success metric for hosting a new variant: zero logic edits to modules
  other recipes depend on — if it needed them, that's an interface defect to
  fix, not a feature to celebrate.
- **The client contract (replaces the "receipts constraints", 2026-10-03).**
  The engine serves several clients; it may change freely except where a change
  can move a client's result. The engine owns the list of **client-affecting
  change classes**; each client owns its gate and its data. An engine change in
  a listed class lands only when every registered client gate passes, or the
  client records an explicit OK (the lens's per-model `flash_prefill_ok` is the
  existing example of a recorded OK). A client without a gate accepts what the
  engine does. Gates check decisions, not bytes — a byte gate would freeze the
  engine — and each client is one command the engine can run without knowing
  the client (`docs/note-repo-split.md` §5; the runner itself is a later task).

  Client-affecting change classes:
  (a) **attention numerics and the tap seam** — served client code reaches it
  through `engine/readout` (plan-readout-api.md; probes may still call the
  primitives below directly); the `kq_soft.<il>` tensor names
  are a public seam (renaming is a breaking change, §13 trigger); materialized
  decode attention on tapped layers (any fused/flash attention must keep tapped
  layers materialized or export their rows); `get_attention_taps` /
  head-selected taps / `alloc_readback_graph`;
  (b) **default KV element type** (F32; a quantized cache is flash-only, §9);
  (c) **prefill shape** — chunking, flash in prefill, warm-vs-cold boundaries,
  layer truncation (`truncate_after_layer`) and partial load (`max_blocks`,
  `keep_output_head`);
  (d) **kernels** — no nondeterministic kernels (atomics, async reduction
  order) on these paths without an explicit decision; batch-shape forks (above);
  (e) **ggml bumps and patches**;
  (f) **MoE routing** — the top-k is an argmax, so any perturbation can change
  the expert set (§10; capture/replay is the client's tool against it);
  (g) **slot snapshots** (incl. the RPOS section), multimodal prefill, M-RoPE.

  Registered clients: **qemmi-lens-server** (`../Qemmi-lens-server`, private) —
  gate = its drift gate (BANDDRIFT: chunk / flash / warm arms) + LENSDUMP
  before/after + its unit tests; heads, corpus and margins live there. What it
  measured that bounds this engine's claims: identical bits within a config,
  single-slot (the batch-shape fork above means byte-replay holds at B=1); a
  decision claim across configs holds on dense models (Qwen3.8-9B margin
  0.00126 vs 0.00084 drift) and FAILS on the MoE Qwen3.6-35B-A3B (0.0242 vs
  0.0237) because expert routing is discrete.

- **Expert streaming is gated against the resident run with no tolerance
  (2026-12-20).** Flag off: the graph (`expert-gate --dump`, every node's op,
  name, shape, strides, sources) and the logits equal commit `1fc8cee`'s, on
  Qwen4 IQ4_XS, Qwen 3.6 35B-A3B and Gemma 4 26B-A4B. Flag on: max |logit diff|
  exactly 0 against the resident run, as in §5. A gate that could not fail is not
  a gate: `expert-gate --break-place` sends one id to a wrong place and the logits
  must change. A truncated file or a failed read ends the run with a named error
  and no output (`tests/unit/test_expert_store.cpp`). Stage 3 added `--scenario`:
  the calls a server makes (batched decode of several slots, verify, rewind, fork)
  compared row by row with a resident run of the same calls.

---

## 12. Known soft spots (honest ledger)

Current, verified against the tree at time of writing:

- **Expert streaming (2026-12-20).** The server and the CLI take the flag; one
  cache serves all slots, so two slots decoding different work share its hit rate
  (two requests at once 53 tok/s in total at 40% cached, against 81 resident). The
  fill rule (above) looks only at whether another slot is busy, not at whether it
  is decoding: two prompts prefilling at once fill nothing. A verify pass wider
  than `S / top_k` tokens goes the short way and is not capped (measured: the cap
  costs 23% at 15% cached and gains nothing at 40%); the draft-value tables were
  measured on a resident model and are not retuned. Checkpoints (host RAM) are
  not counted in the start check, and a refusal after the reservation was not
  exercised through the server (only through the unit test and the CLI). The
  legacy `--prefix-cache` fails on Qwen4 with or without the flag. A prompt of more than `T` (704) tokens reads every layer of the model once, so
  a prompt of any length above that costs at least ~1.35 s on Qwen4 on this SSD
  (read-bound up to about 1,500 tokens, compute-bound above); `T` is a constant
  fixed where the two paths cross at 40% cached, and the crossing moves with the
  cache (~250 tokens at 6% cached, beyond 1024 at 66%). The cache is filled from
  every pass on a buffer path, also from the chunks that a later chunk
  overwrites (costs under 1% with the separate copy pool). MTP, DFlash2 and
  images are refused. The memory check before the load estimates KV from metadata (attention
  K/V only: Qwen4's indexer cache and the recurrent state are missing, so it can
  under- as well as overestimate); Qwen4's n-gram table pages (host mapped) are not
  counted as resident. `F_NOCACHE` is a request: a read of SEVERAL experts in one
  request (large, unaligned in the file) fills the page cache (measured: one
  short-path run left 65% of the expert pages cached, which would make every
  later timing read from RAM); whole-layer reads are page-aligned in file,
  length and memory and leave 0% cached, and every other read is one expert.
  Time streaming against a fresh `cp -c` clone and check it with `mincore`. Read errors surface after the compute that
  hit them, not during it (ggml reports success; nothing is output from that
  pass). A latched read error is permanent for the process.

- **The drafter starts with little context** after a fork, a restore from disk
  or a rewind deeper than its ring (2026-12-17): the feature ring is not saved
  or cloned (§9). Measured cost is small (§5).
- **Nothing fills `InferenceRequest::banned_tokens`**: `tool_choice: "none"` no
  longer bans a token, the tools are simply not declared. The eligibility rule
  for banned-token slots is therefore unused, and such a request speculates
  (seen 2026-12-17).
- **Two identical prefills in one process are not always bit-identical**
  (~1e-5 on Metal, gemma-3-1b; seen on `b12541` from the fourth call, on
  `b13175` from the second; cause not found). The three tests that compare two
  such prefills (`MultimodalPrefill.EmptyImagesEqualsTextPrefill`,
  `Gemma3ImageSubstitution` / `Gemma4ImageSubstitution`
  `.ArmingIsConsumedAfterOnePrefill`) allow 1e-4 on each logit
  (`kRepeatPrefillTol`).
- **Qwen4 aborts on a one-token prefill from position 0** (`GraphInput: slot
  'qsa_tail_rows' … absent`), on both pins. Seen through `logits-dump` and
  `tf-logits-dump`; whether the server or CLI can reach it is not checked.
- **Qwen4 (`qwen4exp`) is partial (2026-12-05, QSA 2026-12-06).** Open, each
  refused fail-loud rather than approximated: images (the mmproj is a Qwen3-VL tower our
  `qwen3vl_encoder` should host; the n-gram hash needs the image token id for
  image rows); the MTP head (held out); slot snapshots and the checkpoint-style
  speculative loop (`snapshot_recurrent` throws — the n-gram conv history is a
  second recurrent state the single-`DeltaNetState` paths would not restore;
  Qwen4 speculates by deferred commit instead, §5: `--speculative suffix` only,
  CLI single-prompt mode and server, not CLI chat mode, which has never
  speculated; several slots share a pass in the server, §5); flash attention (not enabled, not tested). The persistent decode graph is supported at exact
  width (§5, 2026-12-12), opt-in, with a hit-rate ceiling of 50 %: running the
  pooling subgraph every step on each slot's last complete block (an idempotent
  rewrite, same bits) would lift it to 75 % for one slot, at a few extra kernels
  per QSA layer, and the kept check graphs' room to grow (`spare_step`, §5, same
  bits since `patches/0012`) to over 90 %; not built for this path (with a drafter
  one round in twelve takes it), and a second slot out of phase still caps it at
  0–25 %. Several streams are neutral, not faster, on the server flag (§10). The
  graph key assumes text-only rows (`positions == KV row`, checked fail-loud);
  images on Qwen4 must revisit it. Tool calling,
  streamed and not, is served (§6) and in daily use by Qwen Code (0.29)
  since 2026-12-07. Two shape choices to revisit: the n-gram conv history reuses
  `DeltaNetState` as a conv-only row (a 1-float recurrent part), and
  `Model::assign_tensor_pointers` has a `qwen4exp` early return so the recipe
  binds its own weights via `Model::find_tensor` instead of growing
  `TransformerBlock`. The decode node-count guard
  (`validate_deltanet_decode_batch_size`) uses Qwen 3.6's measured constants;
  Qwen4's graph is larger per layer (hyper-connection mixers), and only B=3 was
  exercised. QSA: `layers/qsa` repeats ~25 lines of the gated-attention prologue;
  a prompt longer than the context prefills fully before failing at the first
  decode row (llama.cpp refuses it up front); `snapshot_kv_cache` returns the KV
  cache but not the indexer cache, so `--prefix-cache` (disk) is not usable
  with Qwen4 — it fails at the first snapshot (`snapshot_recurrent` throws)
  rather than at startup. The conversation store (§6) reads both caches and both
  recurrent states itself.

- **Conversation store (§6, 2026-12-14).** Qwen4 and Muse only. A chat is found again only
  under the same `-c`: the context length is part of its identity. Qwen 3.5/3.6 fit the
  seams but have no restore gate run; Gemma (KV only, no chunked prefill) the
  same; M-RoPE image slots are not stored. Two states per turn dominate its disk
  use. A warm rewind to a shared system prompt takes the other conversation's
  slot even when free slots exist, which the store then has to undo from disk
  (`warm_prefix_pick_set`, seen in the replay).

- **`qwen35moe` aborts at B=16 on a node-count assert.**
  `GGML_ASSERT(cgraph->n_nodes < cgraph->size)` fires in `build_deltanet_layer`,
  reached from `Qwen36ForwardPass::build_decoding_graph`. Cause is structural
  and known: `DeltaNetLayer::build_decode` builds a **full DeltaNet chain per
  slot** and concatenates, so the decode graph's node count is **O(B)** —
  it overflows the preallocated graph somewhere in `8 < B < 16`. Pre-existing
  and **just outside the declared ≤10-slot envelope**, which is why it has never
  been hit in production; found 2026-08-30 while sweeping batch sizes past the
  envelope
  ([`note-batch-scaling-cross-family.md`](note-batch-scaling-cross-family.md)
  §7). It is a hard abort, not a degradation, so the failure mode is at least
  loud. Two things to know before relying on it staying benign: the envelope's
  own ceiling (10) is close enough to the failure band that a modest raise
  crosses it, and the fix and the batching work are the same fix — batching the
  per-slot loop removes the O(B) node growth along with the O(B) dispatches.

  > **CORRECTED 2026-08-31 — the crossing point above is wrong, and it was
  > wrong in the more dangerous direction (too optimistic).** Node-count
  > census (`GGML_METAL_GRAPH_DEBUG=1`, exact integers, not wall-clock):
  > `n_nodes = 1320·B + 2144` on `qwen35moe` (30 DeltaNet + 10 attention
  > layers), exact for B≥2. **Confirmed directly: B=10 builds (15344 of 16384
  > nodes — 94% of the limit), B=11 aborts.** That is **one slot of margin**
  > against the declared ≤10-slot envelope, not "just outside" it. The
  > mechanism is unchanged: each DeltaNet layer contributes exactly 44 graph
  > nodes per slot (≈14.3 `VIEW`, 10 `RESHAPE`, 5 `MUL_MAT`, 2 `CONCAT`, ~2.7
  > `CPY`, plus one each of `DELTANET_PRE_STATE`, `DELTANET_POST_STATE`,
  > `GATED_DELTA_NET`, `SSM_CONV`, `TRANSPOSE`, `ADD`, `MUL`, `SIGMOID`,
  > `SILU`, `SOFTPLUS`); `MUL_MAT_ID` stays exactly constant in B (120 nodes),
  > confirming the CLAUDE.md claim that MoE dispatch is O(1) in expert count
  > and batch.
  >
  > **`qwen35` (the dense hybrid) has the same defect, previously
  > unrecorded.** `n_nodes = 1056·B + 596` (24 DeltaNet + 8 attention layers),
  > exact for B≥2. **Confirmed directly: B=14 builds (15380 nodes), B=15
  > aborts.** Five slots of margin above the ≤10 envelope, unlike qwen36's one.
  >
  > **The crash itself is fixed, the node-growth defect is not.** As of
  > 2026-08-31, `create_forward_pass` refuses an over-limit `max_batch_size`
  > fail-loud (`validate_deltanet_decode_batch_size`,
  > `src/models/qwen35_family.{h,cpp}`, called from both `Qwen35ForwardPass`
  > and `Qwen36ForwardPass`'s constructors) — before any graph is built or
  > state allocated, naming the parameter, the derived limit, and the actual
  > value. The underlying O(B) growth this bullet describes is untouched: the
  > batching fix that removes it is scoped in
  > [`plan-deltanet-batched-decode.md`](plan-deltanet-batched-decode.md), which
  > is **PARKED by user decision (2026-08-31)** — the remaining work is ggml
  > kernel engineering needing a dedicated measurement bench, for a payoff
  > (concurrent-user throughput) with no present demand. Provenance for both
  > formulas:
  > [`note-batch-scaling-cross-family.md`](note-batch-scaling-cross-family.md).
- **`--kv-f16` on Gemma 4 MoE is unexplained and ungated.** F32→F16 shifts the
  step-0 top-1 logit by 0.93 on `gemma-4-26B-A4B-it-Q2_K` (later steps drift
  0.06–0.3), against 0.0007–0.0387 on every other recipe including Gemma 4
  *dense* at Q8_0 and Qwen 3.6 MoE. Ruled out by measurement: it is not
  nondeterminism (F32-vs-F32 and F16-vs-F16 are both bit-identical), not the
  Gemma 4 recipe's KV plumbing (dense is 0.0387), not MoE as such (Qwen 3.6 is
  0.0021), and not nominal quant level (both are `file_type=10`, and the Gemma
  checkpoint carries *more* bits/param). Greedy tokens still matched at 4
  steps, but that is thin evidence on a checkpoint whose output is already
  incoherent on the probe prompt. Treat Gemma 4 MoE + `--kv-f16` as unvalidated
  until the amplification is explained.
  **A candidate mechanism appeared 2026-09-02 and has NOT been tested against
  this bullet:** single-slot decode was reading a non-F32 cache with a hardcoded
  float stride (§9), so every `--kv-f16` figure taken before that fix — the ones
  above included — was measured on a corrupted read. Re-measure before treating
  any of them as real; the anomaly may simply dissolve. A hypothesis, not a
  finding.
- **`forward_pass_base` is being shrunk to a cohesive core — not deleted.** The
  blueprint's direction is composition-over-inheritance, and this was recorded as
  an eventual deletion target until the primitives were actually measured
  (below), which does not support that. The **first extraction landed
  2026-08-29**: the ggml context and its metadata
  buffer are now a `GraphArena` the base *holds* rather than *is*
  (`models/graph_arena.h`, unit-tested without a model or backend). Recipes
  reach it as `arena_.ctx()`. The **second extraction landed the same day**: the
  run-time policy flags — prefill head slice, hidden-state output, attention
  taps, KV write mode, decode n_kv bucket — are now a `DecodePolicy` value the
  base holds (`models/decode_policy.h`), the base's accessors delegating so no
  caller changed. Its defaults ARE the byte-reproducible path, which is the
  precondition §11's receipts claims rest on; `is_default_byte_reproducible()`
  makes that assertable, and `decode_kv_len`'s bucketing — including its
  cap-at-`n_ctx_max` edge — is now unit-tested without a model.
  **The graph primitives were then measured, and the "delete the base class"
  framing needs revising.** They are three different things, not one:
  (a) four already-pure helpers (`set_tensor_name`, the three `get_output_*`) —
  extractable, but they are the caller-facing interface and moving them would be
  ~46 call sites of churn for no structural gain;
  (b) thin wrappers over layer modules — `build_attn_mha` was one and had
  **zero callers** despite a comment claiming qwen35 used it (deleted
  2026-08-29); `build_norm`/`embedding` stay, they save 22 and 14 call sites
  from repeating `meta_.rms_norm_eps` and the token-embedding lookup;
  (c) `build_output_head`, `build_out_ids_slice`, `build_image_substitution`,
  `build_decode_layer_masks` — each builds graph nodes AND registers the typed
  input those nodes consume (`SparseHeadInput`, `OutputIdsInput`,
  `ImageEmbeddingsInput`, `AttnMaskInput`).
  That coupling in (c) is **correct, not accidental**: creating the node and its
  input together is what prevents "node built but input never filled" — which is
  precisely the qwen36 vision bug (§7). Pulling them out as free functions would
  mean threading `meta_`, `model_`, the arena, `graph_inputs_`, `policy_`,
  `sparse_decode_ids_` and `image_spliced_` through 5-6 parameters each, i.e.
  trading a cohesive class for the fat-parameter smell CLAUDE.md warns about.
  So the honest end state is a SMALL base class, not none. Per-step arming
  (`sparse_decode_ids_`, the rope-divergence record) is the remaining candidate
  to move; the (c) group should stay.
- **The attention free functions sit at two altitudes under one naming scheme.**
  `build_attention`/`build_batched_attention` take already-projected Q/K/V (an
  attention *core*); `build_gated_attention`/`build_gated_batched_attention` take
  the normed residual plus six weight tensors and project internally (a whole
  *layer*, 24 parameters at the decode variant). The prefill/decode split is
  legitimate — different graph topology, forced by §3's one-topology-per-graph
  rule. The plain/gated split is not the same kind of thing. Deliberately NOT
  renamed: a rename would make the confusion less visible without resolving it,
  and the fix is to unify the altitude, which is a redesign needing its own plan.
  The header now states the split explicitly.
- **Qwen 3.5 and 3.6 share one config and one layer body (2026-08-29), but are
  still two recipe classes.** They differ in exactly one call — dense SwiGLU vs
  routed experts — so the FFN is now a PARAMETER (`Qwen35Config::is_moe()`,
  `Qwen35LayerCommon::moe_hp`), settling the inconsistency with Gemma 4, which
  had always parameterized its own dense/MoE split. `models/qwen35_family.h`
  holds the shared body; `Qwen35MoEConfig` is an alias of `Qwen35Config`. The
  duplication was not theoretical: 11 of the 20 most recent commits touching
  either recipe had to touch both, and it produced the `Stride::NKvLen` gather
  defect (wrong in qwen36, right in qwen35, latent for months).
  The typed-input declarations are shared too (`register_qwen35_*_inputs`):
  neither recipe calls `graph_inputs_.add` any more. That is the block the
  gather defect actually lived in, so the defect class is now structurally
  impossible here — one declaration site, one stride, pinned by
  `test_qwen35_family` including a test that the dense and MoE hybrids declare
  identical decode inputs.
  **Collapsing the two recipe classes was considered and deliberately rejected.**
  What is left is not duplication: the image splice, the MoE hparam wiring and
  the NextN head-out genuinely differ, so a merged class would branch internally
  rather than share — trading CLAUDE.md's "model zoo" failure mode for its "fat
  function of orthogonal knobs" one. The MTP head (`IMtpDraftable`, qwen36 only,
  ~240 lines) would also make a merged class implement a capability
  conditionally. Two clearly-named classes over a shared config, layer body and
  input set is the better side of that judgment.

- **`InferenceServer` is still one large class** (~1,000-line header, ~1,900
  lines of `inference_server.cpp`) after the 2026-12-21 split: queue, placement
  carry-out, warm paths and three decode paths share its slot state. The pure
  picks, the conversation store and the trace files are their own units. Tests
  drive it with fake engines through its ~25 callbacks; turning those into an
  engine interface waits for a second real user of that seam.
- Thinking-model token budgets: the thought channel spends `max_tokens`, so a
  visible answer can be cut with a clean `"length"` — no
  `max_completion_tokens` split yet.
- Grammar engine: two documented too-permissive bugs (§8).
- **Namespacing is half-unified.** The `qwenium` root was collapsed into `qinf`
  on 2026-08-29, so the two-root split is gone (`qwenium` now survives only as
  the product name — the binary, and the `qwenium_version` field serialized into
  every snapshot header, which must NOT be renamed). What remains is `qinf` with
  per-subsystem sub-namespaces where a subsystem is self-contained
  (`qinf::vision`, `qinf::session`, `qinf::image`, `qinf::engine`) alongside a
  large body of core code — `layers/`, `models/`, `graph_inputs/`, `loader/`,
  most of `state/` — still in the GLOBAL namespace. The blueprint asks for
  `qinf::layers` / `qinf::models` / `qinf::state`; getting there is a whole-tree
  mechanical change with little functional payoff, so it is recorded rather than
  scheduled.
- Vision: the strict numeric encoder differentials vs llama.cpp are
  `DISABLED_` (coarse gates + coherence smokes stand in); Gemma 4 image turns
  can emit a short degenerate prefix before recovering.
- No CORS/auth on the server — it is local-oriented by design, but that makes
  browser front ends a P2.
- The KV cache has two write paths: baked-offset `ggml_cpy` (prefill, and
  default decode) and value-driven `ggml_set_rows` (opt-in `--persistent-graph`
  decode only — the write row an input, so the graph can be reused;
  [`plan-persistent-decode-graph.md`](plan-persistent-decode-graph.md)).
  Byte-identical at exact width by gate (`test_kv_write_setrows`). The set_rows
  path is exercised only under the flag; unify (retire cpy on the decode side)
  once the persistent path is the default — which awaits a decision, since
  bucketing makes it token-stable-not-identical (a deliberate opt-in, §5/§11),
  not a soft spot to silently fix.
- **The Replay-path `ggml_set_output(logits)` invariant (§10) has no test that
  fails without it.** When the lens moved out (2026-10-03) its end-to-end checks
  were replaced by engine tests (§6 table): routing replay through a recipe,
  flash prefill under a materialized decode, the `ServerVision` accessors. But
  removing that line from `layers/moe.cpp` leaves every replay test passing —
  checked 2026-10-04 on Qwen3.6-35B-A3B and gemma-4-26B-A4B (Q2_K and
  UD-Q4_K_XL), at 12 and 300 tokens and on a 278+22 split, ggml b10964. The
  2026-09-16 failure it fixed does not reproduce, so the line stays on the
  strength of that measurement; a test that bites needs the original failing
  configuration first.
- The Qemmi-Lens attention tap (`forward_pass_base`
  `set_attention_taps`/`mark_attention_taps`/`get_attention_taps`,
  `plan-qemmi-lens.md` (qemmi-lens-server) P1/A1) reads the frozen
  `kq_soft.<il>` rows on the qwen36 decode path. V1 serves single-slot — now by
  choice (receipts-grade determinism is B=1, §11) rather than because the gather
  was broken: qwen36's decode KV gather used `Stride::NKvLen`
  (`slot*n_kv_len + t`) against `gather_k`'s `n_ctx_max`-strided flat layout,
  correct only for slot 0. **Fixed 2026-08-29** — it now uses the cache's
  `n_ctx_max` stride like qwen35 and gemma3, and the second stride policy was
  deleted outright so there is no wrong one left to select
  (`test_gather_indices_input` pins the multi-slot rows, and asserts the slot-0
  identity that let the defect stay latent). The tap seam remains opt-in and
  byte-inert when disarmed (default empty layer set marks no node — same
  liveness-only argument as `set_output_hidden`; gated by
  `test_forward_pass_base` `TapOffByteIdentical`) and recipe-agnostic (the tensor
  name is the seam, so any recipe naming `kq_soft` hosts it). No lens *claims*
  for Gemma — and as of 2026-09-04 that is a **settled measurement, not an
  unprobed gap**: 0 of 768 candidate heads clear a 70% bar (§6). The seam hosts
  the probe on any recipe; only Qwen models have a calibration entry.
  (The lens callers named in this bullet — extract, `/v1/verify`, `/v1/locate`,
  the probes — live in qemmi-lens-server since 2026-10-03; "§6" in this bullet
  meant the lens routes that section described until then.)
  **As of Movement 1 (`/v1/verify`, §6) `get_attention_taps` also reads a
  tapped PREFILL block** — `kq_soft.<il>` at `[n_kv, n_q, n_head]`, one row per
  query position processed in that pass, vs decode's `n_q==1` — via the same
  reader (`AttentionTap::n_q`, sized off the tensor's own `ne[1]`), so decode's
  shape and byte layout are unchanged. Paired with prefill truncation
  (`DecodePolicy::truncate_after_layer`), also opt-in and byte-inert (default
  `-1` = full stack) and honored by every recipe (Qwen and Gemma alike) as a
  plain layer-loop bound, not a per-recipe kernel capability.
  (Qwen4 ignored it until 2026-12-31.) The two recipes with a drafter refuse a
  cut below a layer its feature taps read (`IFeatureTaps::require_cut_reaches_taps`:
  the ring would count rows nobody wrote), and Qwen4 any cut while its MTP head
  is on. After a cut pass the slot's later layers are empty for those tokens: go
  on with the same cut, or clear the slot.
  **Qwen4's table is computed, not marked (2026-12-31).** QSA never forms its
  weights as a tensor, so `kq_soft.<il>` exists there only for an armed layer of a
  prompt pass; a decode step or a check of guesses has none, and a tap there is
  refused at mark time. `layers/qsa` (`QsaAttnParams::write_weights`) computes it a
  second time beside the layer, from the same Q, K and picked blocks: the softmax
  over exactly the rows a token read, 0 on all others, columns counted from the
  slot's own first row. The layer and its fast steps are untouched, so the scores
  keep their bits under a tap. The table is extra memory (layers × rows × tokens ×
  16 heads × 4 bytes) and the scheduler never shrinks its buffers, so a pass whose
  tables would pass 512 MiB is refused before it is built
  (`Qwen4ForwardPass::kMaxTableBytes`). Against what the layer did (weights × V =
  `qsa_attn.<il>`): at most 0.18 % of the largest number, 10 layers × 16 heads, up
  to 2,673 rows (UD-IQ4_XS, M5 Pro).
  **Head-selected tap (2026-09-25).** `set_attention_taps(layers, heads)` —
  one call, so arming taps without heads resets the list rather than
  inheriting it (`DecodePolicy::attention_tap_heads`, default empty = every
  head, today's tap). With a list, `mark_attention_taps` leaves `kq_soft.<il>`
  an ordinary intermediate and copies each selected head's contiguous
  `[n_kv, n_q]` block into its own output `kq_tap.<il>.<h>`
  (`ggml_view_3d` + `ggml_cont`); `get_attention_taps` returns them as
  consecutive blocks with `AttentionTap::heads` (and `block_of(h)`) saying
  which model head each block is. Why: a lens job reads one head, and the full
  tap is `16 x P x P` floats — 6.2 GB of host copy and 5.8 s of readback at a
  10K prompt (`note-lens-locate-baseline.md` (qemmi-lens-server)).
  The copies are the same softmax, so values are byte-identical to the full
  tap's (`HeadSelectedTapEqualsFullTap{Decode,Prefill}`, run per recipe, Qwen
  and Gemma); `/v1/locate` is the one caller that sets it (`{use_head}`);
  extract, verify and the probes keep the full tap. It does NOT remove the
  materialized `kq_soft` itself — that transient still costs the GPU compute
  buffer (8–9 GB at 10K); only a split pass with flash on the document does
  (note-lens-prefill-only-engine.md).
  **Fresh plan per read-back pass (2026-09-27).** The seam's sequence is now
  build → `mark_attention_taps(gf)` → **`alloc_readback_graph(sched, gf)`** →
  inputs → compute → `get_attention_taps(gf)`, and it is enforced:
  `get_attention_taps` refuses a graph that was not marked and allocated
  through `alloc_readback_graph` (a small state machine per reader, Marked →
  Planned → consumed by the one read). MoE routing capture uses the same
  helper and the same refusal (§10, the routing seam). What was MARKED on the
  graph decides — a prefill with taps armed but unmarked (run_prefill before a
  tapped decode) stays on the plain alloc. Why: `ggml_gallocr_needs_realloc` reuses the
  previous plan whenever node count matches and every node fits, and never
  compares output flags, so a tapped graph shaped like an earlier one on the
  same scheduler inherits a plan in which its tap is ordinary scratch. With
  head-selected taps two graphs of the same truncation tapping DIFFERENT
  layers have equal node counts; the recycled slot then holds a later layer's
  `kq_soft` — same size, also in `[0, 1]` — so the range check cannot see it:
  a silent wrong receipt. Reproduced 2026-09-27 on all four recipes
  (`SameShapeDifferentTapLayerGetsItsOwnPlan`: qwen35/qwen3 silently wrong,
  gemma3/gemma4 caught by the range check). How: the helper first reserves a
  one-node graph (built and freed per call), which replaces the cached plan
  without shrinking any buffer, so the tapped graph's single alloc plans
  afresh from its own output flags. Not `ggml_backend_sched_reserve(gf)` +
  alloc(gf): each splits `gf`, and the split rewrites `node->src[j]` to
  per-backend input copies that the second split frees (measured:
  `TapOffByteIdentical` logits off by up to 23). Cost within noise on every
  lens verb (9B Q4_K_M, full server); every lens report byte-identical
  (LENSDUMP, 95 reports). With nothing marked the helper is the plain
  reset + alloc. The `[0, 1]` range check stays as a backstop.

- **Qwen 3.5-family vision is gated end-to-end by coherence smokes, not by an
  automated test** — but the two links most likely to fail quietly are now
  pinned separately. **Preprocessing is in `tests/`** as of P5:
  `image-loader-tests::MatchesLlamaCppQwen3VlReference{,Upscaled}` compares the
  whole `Bitmap` against `mtmd_image_preprocessor_dyn_size`, bit-exact, with one
  fixture per branch of smart_resize. The ViT (`qwen3vl_encoder`) has a numeric
  reference — captured encoder-only via `clip_init`/`clip_image_encode` against
  the vendored mtmd source, cosine 0.999875 whole-block and 0.9999 per-token at
  two sizes and both grid parities — but **that** differential still lives in a
  scratch harness, not in `tests/`. End to end, both Qwen recipes are verified
  only by manual smokes on single images — CLI, and (P6) three consecutive
  `/v1/chat/completions` image requests that must come back grounded AND
  byte-identical to each other. The per-slot rope bookkeeping those smokes
  exercise *is* gated automatically and model-free
  (`tests/unit/test_rope_divergence.cpp`). See `plan-qwen35-vision-impl.md`
  §6 (P5, P6) and §8.6. **Those smokes missed two faults**, found 2026-10-02
  by asking for a box (`docs/note-verdict-img-ground.md`): batched decode after
  an image masked KV rows by the rope position (a generated token saw only rows
  0..position — the prompt head and the image's top rows), and the recipe ran
  block M-RoPE where the family is trained interleaved (IMROPE). Fixed:
  `StepContext::kv_rows` (set by `set_decode_inputs` for a diverged slot, read by
  the mask and the KV write index) and `MRopeSections::interleaved`. Text is
  unchanged; every image prefill changed. The end-to-end gate for generation
  after an image is now `test-image-ground <model> <mmproj>` (Qwen-VL only:
  the model's box for two drawn shapes must reach IoU >= 0.5; it fails 2/2 with
  the decode fix switched off). Standalone, like `test-image-prefix-roundtrip`
  — needs the model files, not in ctest.
- **VL sessions are snapshottable; the image-prefix caches are not M-RoPE-safe
  yet.** An M-RoPE image span occupies nx·ny KV rows while advancing the
  sequence position by only max(nx, ny). Since 2026-10-01 a snapshot carries
  that rope coordinate: `capture_slot` appends an **`RPOS` section** (the slot's
  `RopeDivergence{delta, rows_after}`, read through
  `ForwardPassBase::rope_record` / `set_rope_record`) **only for a diverged
  slot**, as the blob's last section, and `restore_slot` re-installs it when the
  blob's section count says it is there — so text blobs and Gemma image blobs
  are byte-identical to before (measured), and a restored Qwen image slot
  resumes bit-identically (`test-image-prefix-roundtrip` on the 35B-A3B: 389
  rows, rope position 29, logits max diff 0). The CLI `--image-prefix-cache`
  and the server's V2 cache still refuse an M-RoPE recipe at setup: they place
  the question by KV rows; porting them to `get_rope_pos` is a separate
  decision (`docs/plan-image-verdict.md` §4).
- **The encoder sits on a decoder's base class.** `GemmaEmbedding2ForwardPass`
  derives from `ForwardPassBase` for the arena, the typed inputs, the embedding
  lookup and the registry factory, and refuses all seven cache/decode methods
  fail-loud. Tolerable for one encoder; **a second encoder is the trigger** to
  give encoders their own small base instead of a second set of refusing stubs.
- **`IEmbeddingOutput` is proven on Gemma only, and a Qwen embedder is not a
  drop-in.** The cross-family rule wants a Qwen recipe too (Qwen3-Embedding,
  a download). Two open questions before that work: (1) the `qwen3` recipe's
  graph is cache-bound and ends in the LM head, so embedding needs a second,
  cache-free causal graph — a new graph in an existing recipe, not just an
  interface; (2) embedding GGUFs share `general.architecture` "qwen3" with chat
  models, and the registry keys on that string — the embedding capability has
  to be decided per FILE (e.g. by `pooling_type`), not per architecture.
- **Image embeddings are Gemma-only (G8, accepted 2026-10-16).**
  - **Gemma-only:** the new code is a Gemma encoder (`gemma4v`) and a Seam B
    host on a Gemma encoder recipe. Seams A and B already have Qwen
    implementations, so nothing here is presumed Gemma-shaped beyond the
    tower itself. The Qwen counterpart (Qwen3-VL-Embedding) would need a
    download.
  - **The CPU backend is not gated for this tower:** its BF16 matmul rounds
    activations, and the worst soft-token rel-L2 is 5.4e-3. Metal is
    bit-identical.
  - **One image per `EmbedInput`:** the model card also interleaves text and
    several images in one embedding, which needs more than one Seam B span
    per build.
- **The window is checked against HF's source, not against an HF vector.**
  transformers' `embedding_gemma2` config defines `sliding_window` (512) as an
  inclusive radius and masks with `abs(q_idx - kv_idx) <= sliding_window`
  (masking_utils, read 2026-10-07) — our band, edge included. (The Gemma 3/4
  configs rewrite a bidirectional window to `W//2+1`; EmbeddingGemma-2 does not
  use them.) The llama.cpp gate cannot see the width — llama.cpp derives the same
  ±512 from the GGUF — so a regression in transformers or the converter would
  pass it; an HF/sentence-transformers vector on the 1948-token prompt would
  close that, and needs a model download.
- **`gemma_embedding2::build_block` copies gemma4's dense block** (attention
  sandwich, QK/V-norm, GeGLU FFN, layer scale) with cache-free attention and
  PLE added. Kept as a copy deliberately — two consumers, different attention
  and an extra signal path. **The third consumer (the Gemma 4 E-series, which
  has PLE and a KV cache) is the point to extract a shared block body.**
- **`transformer_block`'s `ple_residual` hook is dormant.** It adds a residual
  at block entry for G4.3's speculative PLE; real PLE injects after the FFN
  (`layers/ple`). No caller passes it — a deletion candidate.
- **The no-tools chat renderer is not the GGUF template** (found 2026-10-27,
  `docs/plan-tool-calling.md`). Tool requests render byte-identical to each
  checkpoint's template; plain chat still goes through `QwenChatTemplate` /
  `Gemma4ChatTemplate`, which differ from it:
  - **Qwen3.5 thinking:** the family default is "on", but the Qwen3.5
    template's default is "off". The 0.8B card agrees with the template.
  - **History:** past assistant turns after the last user query get no
    `<think>` block.
  - **Whitespace:** content is not `|trim`-med.
  - The same model can therefore think on a tool request and not on a plain
    one, or the reverse. Fixing this means routing plain chat through the
    same measured renderers. That is a decision, not a cleanup.
- **Two GGUFs of one family carry different templates.**
  - Qwen3.8-9B carries the reference Qwen3.5 template.
  - Qwen3.8-27B carries an Unsloth-modified one, with `reasoning_effort` and
    `preserve_thinking` on by default. The two Qwen3.6 GGUFs are
    Unsloth-modified too.
  - The tool format is keyed by template hash for this reason. A re-download
    with another template turns tool calling off until that template is
    measured.
- **Gemma 4 26B's template drops tool parameters named like schema keywords**
  (`type`, `description`, `properties`, `required`, `nullable`) from the
  declaration the model sees. The tool path refuses such tools on that
  checkpoint (T6); the 12B template renders them.
- **GrammarVocab is too permissive at a standalone character class**
  (pre-existing, `grammar_vocab.cpp` "KNOWN BUG"). Any token whose first
  character is in the class is marked valid, even when its tail leaves the
  grammar. The grammar then dies and the slot is forced to stop.
  - A correct fix was measured at ~10× slower decode and was not landed.
  - The tool grammars keep character classes away from decision points;
    whitespace is literals. Free text (XML values, Gemma strings) still uses
    classes, so a model that breaks out mid-value can end in a forced stop.
    The result is then a 502, never a wrong call.
- **Text that spells a special token is tokenized as that token.** A user
  message or a tool result containing `<tool_call>` or `<|im_end|>` becomes
  the control token. This is not new behaviour, but tool results — text from
  outside the conversation — make it reachable without the user typing it.
- **`--fast-compaction` follows one client's wording (2026-12-17).** It looks for
  Qwen Code's compaction prompt opening and directive (unchanged from 0.30.3 to
  0.31.0), and relies on its part reordering. If the client changes either, nothing
  matches and requests are served as without the flag; only the trace route (no
  `compaction-*` on a day with compactions, `max_tokens` 20000) shows it. A change
  that keeps the wording is logged (it was not when the client turned thinking off
  for the shared request, which went unnoticed for two days).

## 13. Keeping this document alive

This document is governed by the **Architecture Doc Protocol** in
[`CLAUDE.md`](../CLAUDE.md): read it at the start of every session, and any
change that alters what it describes must be surfaced to the user for approval
*before* it lands — the doc update then travels in the same change.

Update triggers — if your PR does any of these, touch this file in the same PR:

- adds/removes a directory under `src/`, a model recipe, a server endpoint or
  flag, or a state kind;
- changes a seam named here (the server callback set, Seam A/B, the snapshot
  header contract);
- settles a §12 item (delete the bullet) or adds a new known soft spot;
- adds, removes or changes a client-affecting change class or a registered
  client (§11 client contract).

Numbers in §10 are point-in-time measurements with named provenance; don't
update them casually — re-measure or leave them, never interpolate.
