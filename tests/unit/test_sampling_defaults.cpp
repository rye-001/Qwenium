// Unit tests for src/sampling/sampling_defaults.cpp.
//
// The contract: a sampling field a request leaves out falls back, field by
// field, to the GGUF's recommended value (general.sampling.*), then to the
// built-in. An explicit temperature 0 stays greedy. A model with no sampling
// keys, or a server started with --no-gguf-sampling, keeps the pre-2026-12-11
// behaviour: an absent temperature is greedy.

#include <gtest/gtest.h>

#include <functional>
#include <stdexcept>
#include <string>

#include "../../src/sampling/sampling_defaults.h"

using qinf::GgufSampling;
using qinf::SamplingDefaults;
using qinf::SamplingOverrides;
using qinf::make_sampling_defaults;
using qinf::resolve_sampling;

namespace {

// What llama.cpp reports for Qwen4 / Qwen3.6 (read from the GGUF; no min_p key).
GgufSampling qwen_keys() {
    GgufSampling g;
    g.temperature = 1.0f;
    g.top_k = 20;
    g.top_p = 0.95f;
    return g;
}

std::string error_of(const std::function<void()>& fn) {
    try { fn(); } catch (const std::invalid_argument& e) { return e.what(); }
    return "";
}

}  // namespace

TEST(SamplingDefaults, AbsentFieldsTakeTheGgufValuesAndTheBuiltinMinP) {
    const SamplingDefaults d = make_sampling_defaults(qwen_keys(), /*use_gguf=*/true);
    const auto p = resolve_sampling({}, d);
    EXPECT_FLOAT_EQ(p.temperature, 1.0f);
    EXPECT_EQ(p.top_k, 20);
    EXPECT_FLOAT_EQ(p.top_p, 0.95f);
    EXPECT_FLOAT_EQ(p.min_p, 0.05f);            // no key: llama.cpp's default
    EXPECT_FLOAT_EQ(p.repetition_penalty, 1.0f);  // the hidden 1.1 is gone
    EXPECT_TRUE(d.from_gguf);
}

TEST(SamplingDefaults, RequestBeatsGgufBeatsBuiltinPerField) {
    GgufSampling g = qwen_keys();
    g.min_p = 0.1f;
    const SamplingDefaults d = make_sampling_defaults(g, true);

    SamplingOverrides o;
    o.top_k = 7;                    // only top_k given
    auto p = resolve_sampling(o, d);
    EXPECT_EQ(p.top_k, 7);                      // request
    EXPECT_FLOAT_EQ(p.temperature, 1.0f);       // GGUF
    EXPECT_FLOAT_EQ(p.min_p, 0.1f);             // GGUF min_p beats the built-in 0.05

    o = {};
    o.temperature = 0.3f;
    o.top_p = 0.5f;
    o.min_p = 0.0f;                 // 0 switches min_p off
    o.repetition_penalty = 1.2f;
    p = resolve_sampling(o, d);
    EXPECT_FLOAT_EQ(p.temperature, 0.3f);
    EXPECT_EQ(p.top_k, 20);                     // GGUF
    EXPECT_FLOAT_EQ(p.top_p, 0.5f);
    EXPECT_FLOAT_EQ(p.min_p, 0.0f);
    EXPECT_FLOAT_EQ(p.repetition_penalty, 1.2f);
}

TEST(SamplingDefaults, FieldsFallBackIndependently) {
    GgufSampling g;
    g.top_p = 0.8f;                 // a GGUF with one key only
    const SamplingDefaults d = make_sampling_defaults(g, true);
    const auto p = resolve_sampling({}, d);
    EXPECT_FLOAT_EQ(p.temperature, 0.0f);       // built-in: greedy
    EXPECT_EQ(p.top_k, 40);                     // built-in
    EXPECT_FLOAT_EQ(p.top_p, 0.8f);             // GGUF
    EXPECT_TRUE(d.from_gguf);
}

TEST(SamplingDefaults, ExplicitTemperatureZeroStaysGreedy) {
    const SamplingDefaults d = make_sampling_defaults(qwen_keys(), true);
    SamplingOverrides o;
    o.temperature = 0.0f;
    EXPECT_FLOAT_EQ(resolve_sampling(o, d).temperature, 0.0f);
}

TEST(SamplingDefaults, ModelWithoutKeysIsGreedyAsBefore) {
    const SamplingDefaults d = make_sampling_defaults(GgufSampling{}, true);
    const auto p = resolve_sampling({}, d);
    EXPECT_FLOAT_EQ(p.temperature, 0.0f);       // absent temperature => greedy, unchanged
    EXPECT_EQ(p.top_k, 40);
    EXPECT_FLOAT_EQ(p.top_p, 0.95f);
    EXPECT_FALSE(d.from_gguf);
    EXPECT_EQ(d.describe().rfind("source=builtin temp=0.0 top_k=40 top_p=0.95 min_p=0.05", 0), 0u) << d.describe();
}

TEST(SamplingDefaults, FlagOffIgnoresTheGgufAndMinP) {
    const SamplingDefaults d = make_sampling_defaults(qwen_keys(), /*use_gguf=*/false);
    const auto p = resolve_sampling({}, d);
    EXPECT_FLOAT_EQ(p.temperature, 0.0f);       // greedy again
    EXPECT_EQ(p.top_k, 40);
    EXPECT_FLOAT_EQ(p.top_p, 0.95f);
    EXPECT_FLOAT_EQ(p.min_p, 0.0f);             // no min_p
    EXPECT_FLOAT_EQ(p.repetition_penalty, 1.0f);  // the penalty change stays
    EXPECT_FALSE(d.from_gguf);
    EXPECT_TRUE(d.gguf_disabled);
    // A request value still wins.
    SamplingOverrides o;
    o.temperature = 0.7f;
    EXPECT_FLOAT_EQ(resolve_sampling(o, d).temperature, 0.7f);
}

TEST(SamplingDefaults, DescribeIsTheStartupLine) {
    const SamplingDefaults d = make_sampling_defaults(qwen_keys(), true);
    EXPECT_EQ(d.describe(), "source=gguf temp=1.0 top_k=20 top_p=0.95 min_p=0.05");
    EXPECT_EQ(make_sampling_defaults(qwen_keys(), false).describe().rfind("source=builtin (--no-gguf-sampling)", 0), 0u);
}

TEST(SamplingDefaults, BadRequestValuesFailLoudNamingParameterExpectedActual) {
    const SamplingDefaults d = make_sampling_defaults(GgufSampling{}, true);
    SamplingOverrides o;
    o.min_p = 1.5f;
    std::string m = error_of([&] { resolve_sampling(o, d); });
    EXPECT_NE(m.find("min_p"), std::string::npos) << m;
    EXPECT_LT(m.find("expected"), m.find("actual")) << m;
    EXPECT_NE(m.find("1.5"), std::string::npos) << m;

    o = {};
    o.repetition_penalty = 0.0f;
    m = error_of([&] { resolve_sampling(o, d); });
    EXPECT_NE(m.find("repetition_penalty"), std::string::npos) << m;
    EXPECT_LT(m.find("expected"), m.find("actual")) << m;
}

TEST(SamplingDefaults, BadGgufValuesFailLoudNamingTheKey) {
    GgufSampling g;
    g.top_p = 0.0f;
    std::string m = error_of([&] { make_sampling_defaults(g, true); });
    EXPECT_NE(m.find("general.sampling.top_p"), std::string::npos) << m;
    EXPECT_LT(m.find("expected"), m.find("actual")) << m;

    g = {};
    g.temperature = -1.0f;
    m = error_of([&] { make_sampling_defaults(g, true); });
    EXPECT_NE(m.find("general.sampling.temp"), std::string::npos) << m;

    // A bad key is not looked at when the GGUF is ignored on purpose.
    EXPECT_NO_THROW(make_sampling_defaults(g, false));
}
