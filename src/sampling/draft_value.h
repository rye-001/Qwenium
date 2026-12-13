#pragma once
// draft_value.h — how long a copy draft should be, chosen by what it is worth.
// Used by suffix_path_draft (Qwen4's --speculative suffix). Pure and
// model-free; unit-tested in tests/unit/test_draft_value.cpp.
//
// A draft of d tokens costs one verify pass of K = d + 1 tokens and emits
// 1 + (accepted) tokens. Its value is (1 + E[accepted]) / cost(K), in plain
// decode steps: 1.0 is what an undrafted step gives, so a draft must beat that.
// E[accepted] = the sum over the draft of the probability that everything up to
// that token is accepted. Those probabilities come from a table measured on
// replayed chats, NOT from the path's own shares, which are far too sure of
// themselves (one earlier occurrence gives a share of 1.0 at every depth).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qinf {
namespace draft_value {

// Where in the reply the next token falls. Copying pays very differently.
enum class Region { Thinking = 0, Text = 1, ToolCall = 2 };
constexpr int kRegions = 3;

// The chat format's marker ids (Qwen4: one special token each). -1 = the model
// has no such token.
struct Markers {
    int32_t think_open = -1, think_close = -1;
    int32_t tool_open = -1, tool_close = -1;
    int32_t turn_start = -1;   // <|im_start|>
};

// The region after `prompt ++ generated`: set by the latest marker in it. A
// reply that opens inside its reasoning has that opener at the end of the
// prompt. No marker at all = plain text. Ids only, no tokenizing; the scan
// stops at the first marker from the end.
inline Region region_of(const std::vector<int32_t>& prompt,
                        const std::vector<int32_t>& generated, const Markers& m) {
    const auto read = [&m](int32_t t, Region& r) {
        if (t < 0) return false;
        if (t == m.think_open) r = Region::Thinking;
        else if (t == m.tool_open) r = Region::ToolCall;
        else if (t == m.think_close || t == m.tool_close || t == m.turn_start) r = Region::Text;
        else return false;
        return true;
    };
    Region r = Region::Text;
    for (auto it = generated.rbegin(); it != generated.rend(); ++it)
        if (read(*it, r)) return r;
    for (auto it = prompt.rbegin(); it != prompt.rend(); ++it)
        if (read(*it, r)) return r;
    return r;
}

// Cost of one step that verifies K tokens, in plain decode steps: verify plus
// commit, Qwen4-35B-A3B, M5 Pro (qwen4-copy-spec.md, "Real a": 0.32 at K = 2,
// 0.19 at 4, 0.15 at 8, 0.16 at 16; straight lines between).
constexpr int kMaxVerifyTokens = 16;
inline double verify_cost(int k) {
    static constexpr double kCost[kMaxVerifyTokens + 1] = {
        1.00, 1.00, 1.32, 1.45, 1.57, 1.69, 1.81, 1.93, 2.05,
        2.22, 2.39, 2.55, 2.72, 2.89, 3.06, 3.23, 3.40};
    if (k < 1) return 1.0;
    if (k <= kMaxVerifyTokens) return kCost[k];
    return kCost[kMaxVerifyTokens] + 0.17 * (k - kMaxVerifyTokens);
}

// ── Acceptance table ────────────────────────────────────────────────────────
// P(the next draft token is accepted | all before it were), by region, by how
// long a suffix matches once that token is reached (match + its depth), by the
// share of the matching occurrences that continue with it, and by whether there
// is more than one such occurrence.
constexpr int kMatchBuckets = 6;   // 2, 3-4, 5-8, 9-16, 17-32, 33+
constexpr int kShareBuckets = 3;   // < 0.6, < 1.0, 1.0
constexpr int kCountBuckets = 2;   // one occurrence, several

inline int match_bucket(int m) {
    return m <= 2 ? 0 : m <= 4 ? 1 : m <= 8 ? 2 : m <= 16 ? 3 : m <= 32 ? 4 : 5;
}
inline int share_bucket(double s) { return s < 0.6 ? 0 : s < 0.999 ? 1 : 2; }
inline int count_bucket(int n) { return n > 1 ? 1 : 0; }

struct AcceptTable {
    float p[kRegions][kMatchBuckets][kShareBuckets][kCountBuckets];
};

// Measured 2026-12-13 on 17 recorded Qwen Code chats (757 K output tokens,
// Qwen4 vocabulary): how often a path token matched what the model really
// wrote. Re-measure with the replay in ~/qwenium-traces/tools
// (copyrate_value.cpp + copyrate_value_fit.py) when the model or the client's
// prompts change.
inline constexpr AcceptTable kQwen4Accept = {{
    {   // Thinking: {one occurrence, several} per share < 0.6, < 1.0, 1.0; rows: match 2, 3-4, 5-8, 9-16, 17-32, 33+
        {{0.152f, 0.152f}, {0.400f, 0.400f}, {0.281f, 0.645f}},
        {{0.186f, 0.186f}, {0.485f, 0.485f}, {0.408f, 0.762f}},
        {{0.222f, 0.222f}, {0.475f, 0.476f}, {0.587f, 0.832f}},
        {{0.271f, 0.273f}, {0.507f, 0.508f}, {0.751f, 0.883f}},
        {{0.390f, 0.420f}, {0.488f, 0.495f}, {0.889f, 0.929f}},
        {{0.255f, 0.266f}, {0.618f, 0.647f}, {0.965f, 0.992f}},
    },
    {   // Text: {one occurrence, several} per share < 0.6, < 1.0, 1.0; rows: match 2, 3-4, 5-8, 9-16, 17-32, 33+
        {{0.159f, 0.159f}, {0.417f, 0.416f}, {0.298f, 0.709f}},
        {{0.224f, 0.225f}, {0.491f, 0.491f}, {0.477f, 0.850f}},
        {{0.200f, 0.201f}, {0.518f, 0.522f}, {0.613f, 0.858f}},
        {{0.246f, 0.256f}, {0.494f, 0.502f}, {0.739f, 0.872f}},
        {{0.209f, 0.220f}, {0.460f, 0.457f}, {0.844f, 0.947f}},
        {{0.220f, 0.245f}, {0.467f, 0.470f}, {0.956f, 0.933f}},
    },
    {   // ToolCall: {one occurrence, several} per share < 0.6, < 1.0, 1.0; rows: match 2, 3-4, 5-8, 9-16, 17-32, 33+
        {{0.138f, 0.137f}, {0.554f, 0.554f}, {0.383f, 0.739f}},
        {{0.221f, 0.220f}, {0.515f, 0.514f}, {0.608f, 0.882f}},
        {{0.354f, 0.355f}, {0.554f, 0.554f}, {0.832f, 0.930f}},
        {{0.341f, 0.342f}, {0.570f, 0.570f}, {0.901f, 0.968f}},
        {{0.410f, 0.416f}, {0.677f, 0.680f}, {0.922f, 0.981f}},
        {{0.475f, 0.480f}, {0.585f, 0.586f}, {0.961f, 0.986f}},
    },
}};

// One depth of a suffix path.
struct PathStep {
    double share = 0;   // of the occurrences still on the path, taking this token
    int    count = 0;   // occurrences still on the path before it
};

struct Choice {
    int    length = 0;      // draft tokens to propose (0 = a plain step)
    double value = 1.0;     // (1 + E[accepted]) / cost(length + 1); 1.0 for 0
};

// The most valuable prefix of the path. `floor` is the value a draft must
// exceed (1.0 = break even).
inline Choice best_length(const AcceptTable& table, Region region, int match,
                          const std::vector<PathStep>& path, double floor) {
    Choice best;
    double all_so_far = 1.0, expected = 0.0, best_value = floor;
    for (std::size_t j = 0; j < path.size(); ++j) {
        all_so_far *= table.p[static_cast<int>(region)]
                             [match_bucket(match + static_cast<int>(j))]
                             [share_bucket(path[j].share)]
                             [count_bucket(path[j].count)];
        expected += all_so_far;
        const double value = (1.0 + expected) / verify_cost(static_cast<int>(j) + 2);
        if (value > best_value) {
            best_value = value;
            best.length = static_cast<int>(j) + 1;
            best.value = value;
        }
    }
    return best;
}

}  // namespace draft_value
}  // namespace qinf
