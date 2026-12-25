# How we do research on Qwenium

*For a new session: read this once, then the notes on where we stand (last section). This file holds only the style of work. Results and open ideas change daily and live in the notes.*

## What we want

Qwenium does few things and does them well: Qwen4-35B-A3B, on an Apple Silicon Mac, as the daily backend of a coding agent. We want **less waiting and less memory at the same quality**.

- **Speed** counts by its share of all the waiting in real use. At the last count writing was about 75 % of it and reading 25 %. Making a step twice as fast that takes 2 % of a round brings 1 %.
- **Memory** counts as what the Mac cannot use for anything else, while the server works and while it is idle.
- **Quality** is not for sale. A faster or smaller model that answers worse is a failed idea.

We judge by our own workload, not by what other engines can do.

## The loop

Every idea goes through the same steps, and it may die at each one. The cheap steps come first.

| | Step | The question | Stop when |
|---|---|---|---|
| 1 | **Map** | Where do the milliseconds or gigabytes go? The parts must add up to the whole. | |
| 2 | **Idea** | What is done twice, waited for, or carried around for nothing? | |
| 3 | **Old verdicts** | Have we tried it? Has anybody published it? | it is closed and nothing has changed since |
| 4 | **Best case** | If it worked perfectly, times its share of the whole: what is it worth? | the best case is under the bar |
| 5 | **Bar and time limit** | Which number means yes? How long may it take? Written down before the first run. | |
| 6 | **Killer test** | What is the smallest test that can kill it? Standalone, no engine code, judged in the idea's favour. | even that misses the bar |
| 7 | **Trial in the model** | Does the gain survive inside the real model? A scratch copy with an on/off switch. | the gain is gone |
| 8 | **Build** | After the user's yes: clean code, docs and tests in Qwenium. | |
| 9 | **Prove** | Same replies? Not slower? Do the tests catch a deliberate mistake? | anything differs that should not |
| 10 | **Commit, then real work** | Does a day of real use show it too? | |

**A quick no is a good result.** Fourteen speed ideas have made it into the engine so far, and more than twenty have not. The expensive ones were those we built first and doubted later: two fused kernels and an expert kernel were written and measured in full before anyone worked out the best case.

**Report after step 6 and wait.** Never run the whole list just because it was planned. At the time limit, stop and say what is there.

### One idea that lived: the sleeping server

1. *Map:* of 22 GB in use, 19 are weights, and the server is idle most of a session.
2. *Idea:* a cookbook on the shelf does not need a photocopy on the table. If the GPU reads the weights from the file's own pages, macOS can take the memory back while nobody cooks.
3. *Bar:* the GPU lets go of at least 80 % by itself, and waking takes under 5 s. Limit: 30 minutes.
4. *Killer test:* a small program, no model code. It maps part of the model file, lets the GPU read it and then waits. All of the memory came back.
5. *Trial:* two edited source files in a scratch build, switched by an environment variable. Same texts, not slower, awake again after 2 s.
6. *Build:* a tested planning function, a server option, docs. The trial had shown a flaw (0.55 GB of unused weights stayed in memory), which the real version fixed.

The test took a quarter of an hour, and building it about twenty minutes.

### One idea that died: the jump at 9 tokens

Checking 9 tokens in one pass costs 44.6 ms, checking 8 only 31.9. That looks like a gift. But when we replayed recorded conversations with a *perfect* kernel, it brought 0.63 %. We stopped there and wrote no kernel.

## Where ideas come from

- **The map.** The largest block is not always the best target. Ask how much of it is avoidable. Arithmetic is rarely the limit; waiting, idle lanes and reading the same memory twice usually are.
- **Mathematics.** Rotate a matrix before rounding it, and large numbers spread out: whole numbers became exact enough. Write a recurrence in blocks, and it fits the matrix units.
- **Hardware.** What does the chip want? Matrix units like tiles of 32 rows. Small tiles that need little fast memory run side by side. For the experts, memory speed is the floor.
- **The model's own shape.** In Qwen4, 8 query heads share one key/value head, so 8 heads times 4 tokens fill a tile. An index key is needed only until its block of 4 is complete, so the block's summary can take its place.
- **Papers and other projects.** Search *before* building. We found several of our ideas in the literature only after we had built them. Say what is known, what is ours, and cite it. Numbers from others are leads, not facts.
- **The user's pictures.** A supermarket cashier with two belts never waits for a customer to pack. That became "let the next check do the bookkeeping of the last one", 2.3 % per round. Take such pictures seriously: translate them into a test, and say honestly which part holds.

The user likes ideas that touch mathematics, hardware or model architecture. Settings, scheduling and client plumbing come last, and very small gains are not worth their code.

## Measuring without fooling ourselves

Each of these cost us time once.

| Trap | What happened | Rule |
|---|---|---|
| A step timed alone | 0.57 ms saved alone, 0.2 ms in the model | time it inside the model before believing it |
| The machine drifts | up to 15 % within an hour | alternate old and new, leave out the first pair, five pairs for gains under 1 ms, mains power |
| Optimistic paper | 4 to 9 % expected, 2.4 % possible | call a best case a best case |
| Judging round by round | +1.7 % became +0.3 % | replay whole conversations: a token not guessed now is guessed next round |
| Different texts | two runs of 400 tokens differ by 5 % in speed | compare speed on the same given text |
| Old constants | a faster kernel made the table of guess costs wrong | measure the costs again after every faster kernel |
| `footprint` for GPU memory | it counts only pages already written | read the Mac's wired memory (`vm_stat`) |
| Tuning and judging on the same data | looks good, does not repeat | choose on some chats, count on another |

Speeds are always in **tok/s**, with the milliseconds per round beside them. Say for every number whether it was measured, calculated or guessed.

## Proving quality

From best to weakest. Always say which one was reached.

1. **Same bits:** the scores are identical.
2. **Same replies:** old and new build, same seed: cold prompt, follow-up, rewind, restart from disk.
3. **Other rounding:** the additions run in another order, with the same error against an exact product. Compare the most likely token and the average surprise per token.
4. **Really rounded** (fewer bits): the average surprise on prose and on code may rise by no more than two standard errors, and the predictions may move by no more than about three times what one harmless rounding does. Otherwise it is dropped, however fast it is.

## Building it into Qwenium

- **Read `docs/architecture.md` first.** New flags, endpoints or interfaces need the user's yes, and the document changes in the same commit.
- **Do not copy the trial over.** Write it again cleanly: a pure function for the thinking part, with a unit test beside it; errors that name what was expected and what came; no special case in code that other models share.
- **Kernels** are patches in `patches/`, never edits in the ggml folder. Other recipes keep their path, and a change to shared code is checked on a Qwen and a Gemma model.
- **Keep a way back:** a switch, or the old binary.
- **Relevant tests, not all tests.** Per change: everything that runs without the big model, the real-model tests that fit, and an old-against-new comparison of replies. Name them before running, and say what was left out. The whole suite runs before a merge to `main`, before the daily server gets a new build, after a ggml change, and when something everyone uses has changed.
- **Break it on purpose** when a guard matters: put in a mistake and see whether a test or the guard stops it.

## The machine and the data

- **One GPU, one model at a time.** Before every run: no server running, take the lock (`mkdir ~/qwenium-traces/gpu.lock`), and give it back afterwards. Another session may be using the GPU: ask the user.
- **The daily server is the user's.** Do not start, stop or rebuild it without their word.
- **GPU memory cannot be swapped.** Too much of it freezes the Mac. Work out the peak before each run and never test close to the limit.
- **Private stays private.** Real conversations are only counted, never read, quoted or sent. No project details in web searches.
- **Independent design.** The speeds of other engines are a yardstick. Trying their open code in a scratch copy is fine; merging it needs the user's yes.

## Working with the user

- **Tell the idea first, then test.** In plain words, with a picture (cook, book, shelf), what it is worth and how long it takes. Wait for the go.
- **Short answers, bottom line first,** numbers in a small table, one question at the end.
- **The user decides** which idea comes next, what gets built, and every commit, push and change to the daily server. **You decide** how to test, and when an idea is dead.
- **Do not simply agree.** If an idea of theirs does not hold, say so, and say what is left of it. If one of your own numbers was wrong, correct it openly.
- **Commits** only when asked, without a co-author line, one idea each, with the measured numbers and what was not tested. Never push unasked.
- **Do not bring back closed ideas** unless something has changed, and then say what.
- **Write it down as you go,** so that a new session can continue: the plan before the run, the result right after it, failures too.

## A note for each experiment

Copy this into `~/qwenium-traces/<name>/PLAN.md` before the first run.

```
# <idea in one line>
Picture:        what it is, in plain words
Share, best:    it touches x % of ..., perfect = y %
Old verdicts:   what we or others found
Bar:            goes on if ..., dropped if ...
Time limit:     30 minutes for the killer test
Steps:          1. killer test  2. trial in the model  3. ...
Quality:        same bits / same replies / surprise test
--- after the run ---
Result:         numbers, measured or calculated
Decision:       built / dropped, and why
Not tested:     ...
Lesson:         what the next idea should know
```

## Where things are

| What | Where |
|---|---|
| Where we stand, closed ideas, next ideas | Claude's memory notes for this project (their index loads by itself in the main folder): start with `project_speed_next.md` and `project_memory_map.md` |
| How the engine is built | `docs/architecture.md` |
| All ideas so far, with numbers and sources | `docs/paper-speedups.md` (local only) |
| Experiments, one folder each | `~/qwenium-traces/` |
| Scratch build of the current sources | `~/qwenium-traces/reading-map/into-qwenium/build`; whole suite: `suite.sh` one folder up |
| Old against new, five replies and memory | `~/qwenium-traces/memory-map/check.sh`; with a flag: `~/qwenium-traces/sleep/check.sh` |
| Speed pairs on the server | `~/qwenium-traces/memory-map/pairs.sh` |
| Quality of rounded weights | `~/qwenium-traces/four-bit/fourbit.cpp`, `run.sh` |
| Rules for guesses: replay chats, same text in the engine, cost per check | `~/qwenium-traces/early-judge/`: `replay.py`, `forced.cpp`, `cost.cpp` |
| Real use, day by day | `~/qwenium-traces/real-day/speeds.py`, `days.py` |
| Recorded expert picks | `~/qwenium-traces/expert-streaming-data/rec` |

The first ten minutes of a new session: read this file, `architecture.md` and the two notes; look at `git status`, the last commits, and whether a server runs; then tell the user in a few lines where we stand, and what you would do next and why.
