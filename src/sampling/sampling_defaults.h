#pragma once

// sampling_defaults.h — what a request that leaves a sampling field out gets.
//
// Fallback order, per field, independently:
//   the request's value  ->  the GGUF's recommended value  ->  the built-in.
//
// The GGUF carries the model author's recommended sampling in optional keys
// (general.sampling.temp / top_k / top_p / min_p, written by llama.cpp's
// converter). llama.cpp adopts them; so does the server, unless started with
// --no-gguf-sampling. Qwen advises against greedy decoding (it loops), and an
// agent client such as Qwen Code leaves `temperature` out of its requests.
//
// Built-ins keep the pre-2026-12-11 behaviour for a model with no sampling
// keys: an absent temperature is greedy (0). min_p's built-in is 0.05 (as in
// llama.cpp) and only matters once temperature > 0; repetition_penalty's is
// 1.0 (off, as in llama.cpp).
//
// Pure functions, no model and no ggml: unit-tested in
// tests/unit/test_sampling_defaults.cpp. The GGUF read itself (the
// GGUFKVBag accessors that fail loud on a wrong-typed key) stays in the
// server, which hands the four optionals here.

#include <optional>
#include <string>

namespace qinf {

// Fully resolved sampling parameters for one request (or the defaults).
struct SamplingParams {
    float temperature        = 0.0f;   // <= 0 => greedy argmax
    int   top_k              = 40;     // 0 => no top-k cutoff
    float top_p              = 0.95f;  // 1 => no nucleus cutoff
    float min_p              = 0.0f;   // 0 => no min-p cutoff
    float repetition_penalty = 1.0f;   // 1 => off
};

// What an absent request field resolves to, and where that came from.
struct SamplingDefaults {
    SamplingParams params;
    // At least one general.sampling.* key was adopted (never with gguf_disabled).
    bool from_gguf = false;
    // --no-gguf-sampling: the GGUF keys were ignored on purpose.
    bool gguf_disabled = false;

    // "source=gguf temp=1 top_k=20 top_p=0.95 min_p=0.05" — the startup line.
    std::string describe() const;
};

// The optional GGUF values (nullopt = key absent).
struct GgufSampling {
    std::optional<float> temperature;
    std::optional<int>   top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
};

// A request's own values (nullopt = the field was left out).
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<int>   top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> repetition_penalty;
};

// Build the defaults. `use_gguf` false (--no-gguf-sampling) ignores `gguf`
// entirely and also drops min_p to 0, so the defaults are exactly the
// pre-change ones. A GGUF value out of range throws std::invalid_argument
// naming the key, the expected range and the actual value.
SamplingDefaults make_sampling_defaults(const GgufSampling& gguf, bool use_gguf);

// Resolve one request. An explicit temperature (including 0) is kept as is:
// 0 stays greedy. A request value out of range throws std::invalid_argument
// naming the parameter, the expected range and the actual value (the route
// answers 400).
SamplingParams resolve_sampling(const SamplingOverrides& req,
                                const SamplingDefaults& defaults);

}  // namespace qinf
