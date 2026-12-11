#include "sampling_defaults.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace qinf {

namespace {

// 0.05 as llama.cpp's default (common_params_sampling::min_p).
constexpr float kBuiltinMinP = 0.05f;

std::string fmt(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", static_cast<double>(v));
    std::string s(buf);
    if (s.find_first_of(".en") == std::string::npos) s += ".0";  // "1" -> "1.0"
    return s;
}

[[noreturn]] void bad(const std::string& what, const std::string& expected, const std::string& actual) {
    throw std::invalid_argument(what + ": expected " + expected + ", actual " + actual);
}

void check_unit_open_closed(const std::string& what, float v) {  // (0, 1]
    if (!(v > 0.0f && v <= 1.0f)) bad(what, "a value in (0, 1]", fmt(v));
}
void check_unit_closed(const std::string& what, float v) {       // [0, 1]
    if (!(v >= 0.0f && v <= 1.0f)) bad(what, "a value in [0, 1]", fmt(v));
}

}  // namespace

std::string SamplingDefaults::describe() const {
    const char* source = from_gguf ? "gguf" : (gguf_disabled ? "builtin (--no-gguf-sampling)" : "builtin");
    return std::string("source=") + source +
           " temp=" + fmt(params.temperature) +
           " top_k=" + std::to_string(params.top_k) +
           " top_p=" + fmt(params.top_p) +
           " min_p=" + fmt(params.min_p);
}

SamplingDefaults make_sampling_defaults(const GgufSampling& gguf, bool use_gguf) {
    SamplingDefaults d;  // built-ins: greedy, top_k 40, top_p 0.95, min_p 0, penalty 1
    d.gguf_disabled = !use_gguf;
    if (!use_gguf) return d;

    d.params.min_p = kBuiltinMinP;
    if (gguf.temperature) {
        if (!(*gguf.temperature >= 0.0f))
            bad("GGUF key general.sampling.temp", "a value >= 0", fmt(*gguf.temperature));
        d.params.temperature = *gguf.temperature;
        d.from_gguf = true;
    }
    if (gguf.top_k) {
        if (*gguf.top_k < 0)
            bad("GGUF key general.sampling.top_k", "a value >= 0", std::to_string(*gguf.top_k));
        d.params.top_k = *gguf.top_k;
        d.from_gguf = true;
    }
    if (gguf.top_p) {
        check_unit_open_closed("GGUF key general.sampling.top_p", *gguf.top_p);
        d.params.top_p = *gguf.top_p;
        d.from_gguf = true;
    }
    if (gguf.min_p) {
        check_unit_closed("GGUF key general.sampling.min_p", *gguf.min_p);
        d.params.min_p = *gguf.min_p;
        d.from_gguf = true;
    }
    return d;
}

SamplingParams resolve_sampling(const SamplingOverrides& req, const SamplingDefaults& defaults) {
    SamplingParams p = defaults.params;
    // temperature, top_k and top_p keep the leniency they always had on the
    // request path (<= 0 temperature is greedy; top_p outside (0,1) and top_k
    // <= 0 switch the cutoff off). The two fields added with the GGUF defaults
    // are range-checked.
    if (req.temperature)        p.temperature = *req.temperature;
    if (req.top_k)              p.top_k = *req.top_k;
    if (req.top_p)              p.top_p = *req.top_p;
    if (req.min_p) {
        check_unit_closed("parameter 'min_p'", *req.min_p);
        p.min_p = *req.min_p;
    }
    if (req.repetition_penalty) {
        if (!(*req.repetition_penalty > 0.0f))
            bad("parameter 'repetition_penalty'", "a value > 0", fmt(*req.repetition_penalty));
        p.repetition_penalty = *req.repetition_penalty;
    }
    return p;
}

}  // namespace qinf
