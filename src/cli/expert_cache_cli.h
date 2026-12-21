#pragma once
// expert_cache_cli.h — the CLI side of --expert-cache-gb (engine/expert_store.h).
//
// Responsibility: turn the flag into a decision before any weights load
//   (expert_cache_prepare: every refusal, with the numbers), apply the memory
//   cap again once the graphs are reserved (expert_cache_after_reserve), and
//   report what the store did (expert_cache_report). The mechanism is the
//   engine's; this file only calls it in the order the plan requires.
// The decisions themselves live in engine/expert_streaming.h, shared with the server.
// Unit test: the refusals and the arithmetic are tested in tests/unit/test_expert_store.cpp.

#include <string>

#include "cli_args.h"
#include "ggml-backend.h"

class Model;
class ForwardPassBase;
class DecodeGraphCache;

// Before Model::load_tensors(): refuse (return a non-empty message) or arm the
// model (set_expert_cache_bytes). Empty string = go on. No-op without the flag.
std::string expert_cache_prepare(Model& model, const CliArgs& args);

// After the forward pass exists (and the persistent decode graph's cache, if
// --persistent-graph): reserve the main scheduler and the cache's own for the
// largest graphs, then check the REAL total against the cap. The total is the
// largest of: the accounted parts, Metal's own allocation count plus the host-side
// compute buffers, and the OS footprint; all three are printed. Returns a
// non-empty message when it is over (the caller exits). No-op without a store.
// The reservation clears the slots it builds on: call before the first prefill.
std::string expert_cache_after_reserve(Model& model, ForwardPassBase& fp, ggml_backend_sched_t sched,
                                       const CliArgs& args, DecodeGraphCache* cache = nullptr);

// At exit: stores' counters, and the check that the memory it holds is what it
// allocated at the start. Returns a non-empty message when they differ.
std::string expert_cache_report(Model& model);
