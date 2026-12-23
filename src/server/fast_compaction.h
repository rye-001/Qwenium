// fast_compaction.h — --fast-compaction's decisions: is this request a Qwen Code
// compaction, which slot already holds its conversation, and what to append to
// that slot. Pure and model-free; unit-tested in
// tests/unit/test_fast_compaction.cpp.
//
// Qwen Code asks for a summary in two shapes (ChatCompressionService, read in 0.30.3, 0.30.9 and 0.31.0):
//   Shared  a session's first: the normal prompt plus one user turn holding the
//           compaction prompt. For models named qwen* it comes with thinking off
//           (since about 0.30.9), and Qwen4's prompt opens with the reasoning
//           effort, so it shares no prefix with the slot that holds the
//           conversation. With thinking on it does, as any request.
//   Cold    every later one: the compaction prompt as the system message, no
//           tools, thinking off, the history with thoughts stripped, one
//           directive turn. It shares no prefix with anything either.
// Both are matched turn by turn with what the slots hold.
//
// A "turn" here is the rendered text after one <|im_start|>: "role\ncontent" and,
// unless it is still being generated, "<|im_end|>\n".
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qinf {
namespace compaction {

// The client's texts. If Qwen Code rewords them, nothing matches and every
// request is served as without the flag.
inline constexpr std::string_view kPromptOpening =
    "You are the component that summarizes a conversation when its context window";
inline constexpr std::string_view kNoTools =
    "Do not call tools; tool execution is disabled for this request. ";
inline constexpr std::string_view kDirective =
    "First, reason in your <analysis> block. Then, produce the <state_snapshot> XML.";

// Qwen4's template opens every prompt with this sentence, "...to E.", and the
// tools follow in the same turn. E differs between a conversation and its
// shared request.
inline constexpr std::string_view kEffortOpening = "Reasoning effort is set to ";

// Fewer history turns than this are not evidence of one conversation.
inline constexpr size_t kMinTurns = 4;
// Content parts of one user message that are tried in another order.
inline constexpr size_t kMaxParts = 16;

struct Message {
    std::string role;
    std::string content;   // the text parts joined, as the template renders it
};

enum class Kind { None, Shared, Cold };

struct Request {
    Kind kind = Kind::Cold;
    std::vector<std::string> turns;   // the whole rendered request, generation prompt included
    std::vector<size_t> turn_begin;   // Shared: token position of each turn's <|im_start|>
    // The content arrays (two parts or more) of its user messages.
    std::vector<std::vector<std::string>> user_parts;
};

struct Slot {
    int id = 0;
    bool busy = false;
    std::vector<std::string> turns;   // the slot's retained stream
    std::vector<size_t> turn_begin;   // token position of each turn's <|im_start|>
    size_t n_tokens = 0;              // length of the retained stream
};

struct Limits {
    size_t capacity = 0;      // tokens a slot holds
    size_t tail_tokens = 0;   // the appended instruction (Shared: the request's own last turn)
    size_t reserve = 0;       // room the reply must have
};

struct Cut {
    int slot = 0;
    size_t turns = 0;    // leading slot turns the new prompt keeps
    size_t tokens = 0;   // and their length in tokens
    size_t next = 0;     // the first request turn they do not cover
};

struct Match {
    // Every slot that gives the same answer (identical kept turns); empty when
    // none does, and `reason` then says why. Never holds conversation text.
    std::vector<Cut> cuts;
    std::string reason;
};

namespace detail {

inline bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
inline bool ends_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}
inline std::string_view strip(std::string_view s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string_view::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

inline std::string_view role(std::string_view turn) { return turn.substr(0, turn.find('\n')); }

inline std::string_view content(std::string_view turn) {
    const size_t nl = turn.find('\n');
    if (nl == std::string_view::npos) return {};
    std::string_view c = turn.substr(nl + 1);
    if (ends_with(c, "<|im_end|>\n")) c.remove_suffix(11);
    else if (ends_with(c, "<|im_end|>")) c.remove_suffix(10);
    return c;
}

// An assistant turn without its thinking: the slot holds it, the client strips it.
inline std::string_view without_think(std::string_view c) {
    c = strip(c);
    if (starts_with(c, "<think>")) {
        const size_t end = c.find("</think>");
        if (end != std::string_view::npos) c = strip(c.substr(end + 8));
    }
    return c;
}

// The summary a conversation was compacted to, tags included; empty if none.
inline std::string_view snapshot(std::string_view c) {
    const size_t a = c.find("<state_snapshot>");
    const size_t b = c.rfind("</state_snapshot>");
    if (a == std::string_view::npos || b == std::string_view::npos || b < a) return {};
    return c.substr(a, b + 17 - a);
}

inline bool tile(std::string_view text, const std::vector<std::string>& parts, std::vector<bool>& used,
                 size_t left) {
    if (left == 0) return text.empty();
    for (size_t i = 0; i < parts.size(); ++i) {
        if (used[i] || !starts_with(text, parts[i])) continue;
        used[i] = true;
        const bool ok = tile(text.substr(parts[i].size()), parts, used, left - 1);
        used[i] = false;
        if (ok) return true;
    }
    return false;
}

// `slot` is the same content parts as `request`, in another order. Qwen Code's
// main request moves injected context ahead of the user's text; its cold
// request does not (movePromptContextAheadOfUserText).
inline bool reordered(std::string_view request, std::string_view slot,
                      const std::vector<std::vector<std::string>>& user_parts) {
    if (request.size() != slot.size()) return false;
    for (const auto& parts : user_parts) {
        if (parts.size() > kMaxParts) continue;
        std::string joined;
        for (const auto& p : parts) joined += p;
        if (joined != request) continue;
        std::vector<bool> used(parts.size(), false);
        if (tile(slot, parts, used, parts.size())) return true;
    }
    return false;
}

inline size_t leading_system_turns(const std::vector<std::string>& turns) {
    size_t n = 0;
    while (n < turns.size() && role(turns[n]) == "system") ++n;
    return n;
}

// The leading system turns without the reasoning effort: the tools and the
// agent's own text.
inline std::string system_text(const std::vector<std::string>& turns, size_t lead) {
    std::string out;
    for (size_t i = 0; i < lead; ++i) {
        std::string_view c = content(turns[i]);
        if (i == 0 && starts_with(c, kEffortOpening)) c.remove_prefix(std::min(c.size(), c.find('.')));
        out.append(c).append("\n");
    }
    return out;
}

// A slot that answered a cold compaction request holds the client's rewrite of
// the history under the compaction prompt: not the conversation.
inline bool is_cold_request(const Slot& s, size_t lead) {
    for (size_t i = 0; i < lead; ++i)
        if (starts_with(strip(content(s.turns[i])), kPromptOpening)) return true;
    return false;
}

}  // namespace detail

// `has_tools`: the request offers tools. `thinking_off`: its generation prompt
// closes the think block.
inline Kind recognise(const std::vector<Message>& messages, bool has_tools, bool thinking_off) {
    using namespace detail;
    if (messages.empty() || messages.back().role != "user") return Kind::None;
    const std::string_view last = strip(messages.back().content);
    if (starts_with(last, kPromptOpening) && ends_with(last, kDirective)) {
        const std::string_view before = last.substr(0, last.size() - kDirective.size());
        return ends_with(before, kNoTools) ? Kind::Shared : Kind::None;
    }
    if (last != kDirective || has_tools || !thinking_off || messages.size() < 3) return Kind::None;
    if (messages.front().role != "system" || !starts_with(strip(messages.front().content), kPromptOpening))
        return Kind::None;
    for (size_t i = 1; i < messages.size(); ++i)
        if (messages[i].role == "system") return Kind::None;
    return Kind::Cold;
}

// Splits a token stream into turns at `marker`, the <|im_start|> id: each turn
// is the text of the tokens after one marker, `begin` the marker's position.
// Request and slot are split the same way, so a literal <|im_start|> in content
// (the tokenizer makes it the same id) splits both alike.
inline void split_turns(const std::vector<int32_t>& tokens, int32_t marker,
                        const std::function<std::string(const int32_t*, size_t)>& text,
                        std::vector<std::string>& turns, std::vector<size_t>* begin = nullptr) {
    size_t at = tokens.size();
    for (size_t i = 0; i <= tokens.size(); ++i) {
        if (i < tokens.size() && tokens[i] != marker) continue;
        if (at < i) turns.push_back(text(tokens.data() + at + 1, i - at - 1));
        if (i < tokens.size() && begin) begin->push_back(i);
        at = i;
    }
}

// Which slot holds the request's history. Every turn after the leading system
// turns must be the slot's turn at the same place: equal; or an assistant turn
// equal without its thinking; or a user turn with the same parts in another
// order. The first may also be the same earlier summary inside other text (the
// client rewrites what follows it). The slot may hold more turns after the last one.
// Cold: the client's system turns differ by design, and the slot must hold the
// whole history.
// Shared: the system turns must be equal but for the reasoning effort, and the
// slot may stop or differ before the end (a tool result it was never sent, a last
// reply rendered differently): the request's turns from there on are appended as
// sent. It must hold at least kMinTurns turns and half of the request's tokens.
// The slot that holds the most turns is taken.
inline Match match(const Request& req, const std::vector<Slot>& slots, const Limits& lim) {
    using namespace detail;
    Match out;
    const auto& rt = req.turns;
    const size_t lead = leading_system_turns(rt);
    const bool shared = req.kind == Kind::Shared;
    if (lead == 0 || rt.size() < lead + 2 || role(rt.back()) != "assistant" ||
        role(rt[rt.size() - 2]) != "user" || (!shared && content(rt[rt.size() - 2]) != kDirective) ||
        (shared && req.turn_begin.size() != rt.size())) {
        out.reason = "request: not system turns, history, directive, generation prompt";
        return out;
    }
    const size_t n = rt.size() - lead - 2;
    size_t assistants = 0;
    for (size_t i = 0; i < n; ++i) assistants += role(rt[lead + i]) == "assistant";
    if (n < kMinTurns || assistants == 0) {
        out.reason = "request: history of " + std::to_string(n) + " turns, " + std::to_string(assistants) +
                     " assistant; needs " + std::to_string(kMinTurns) + " turns and 1 assistant";
        return out;
    }

    std::vector<const Slot*> found;
    std::string why;
    const auto note = [&](const Slot& s, const std::string& what) {
        if (!why.empty()) why += "; ";
        why += "slot " + std::to_string(s.id) + ": " + what;
    };
    for (const Slot& s : slots) {
        const size_t slead = leading_system_turns(s.turns);
        if (is_cold_request(s, slead)) continue;
        if (slead == 0 || s.turn_begin.size() != s.turns.size()) continue;   // not a conversation
        if (shared && system_text(rt, lead) != system_text(s.turns, slead)) {
            note(s, "another system prompt");
            continue;
        }
        const size_t have = s.turns.size() - slead < n ? s.turns.size() - slead : n;
        size_t i = 0;
        for (; i < have; ++i) {
            const std::string_view r = rt[lead + i], t = s.turns[slead + i];
            if (role(r) != role(t)) break;
            const std::string_view a = content(r), b = content(t);
            if (role(r) == "assistant") {
                if (without_think(a) == without_think(b)) continue;
            } else if (a == b) {
                continue;
            } else if (role(r) == "user") {
                if (reordered(a, b, req.user_parts)) continue;
                if (i == 0 && !snapshot(a).empty() && snapshot(a) == snapshot(b)) continue;
            }
            break;
        }
        size_t missing = 0;   // tokens of the history turns the slot does not hold
        if (shared && i < n) {
            missing = req.turn_begin[lead + n] - req.turn_begin[lead + i];
            size_t replies = 0;
            for (size_t k = 0; k < i; ++k) replies += role(rt[lead + k]) == "assistant";
            if (i < kMinTurns || replies == 0 || missing > req.turn_begin[lead + n] / 2) {
                note(s, "holds only the first " + std::to_string(i) + " of " + std::to_string(n) +
                            " history turns (" + std::to_string(missing) + " tokens missing)");
                continue;
            }
        } else if (i < have) {
            note(s, "history turn " + std::to_string(i) + " of " + std::to_string(n) + " differs (" +
                        std::string(role(rt[lead + i])) + ")" +
                        (have < n ? ", and the slot stops " + std::to_string(n - have) + " turn(s) short" : ""));
            continue;
        }
        if (!shared && have < n) {   // e.g. the request ends with a tool result not yet sent
            note(s, "stops " + std::to_string(n - have) + " turn(s) short of the request's " + std::to_string(n));
            continue;
        }
        if (s.busy) {
            note(s, "holds the conversation but is busy");
            continue;
        }
        const size_t keep = slead + i;
        const size_t tokens = keep < s.turns.size() ? s.turn_begin[keep] : s.n_tokens;
        const size_t tail = missing + lim.tail_tokens;
        if (tokens + tail + lim.reserve > lim.capacity) {
            note(s, "too full: " + std::to_string(tokens) + " kept + " + std::to_string(tail) +
                        " appended + " + std::to_string(lim.reserve) + " reserved > " +
                        std::to_string(lim.capacity));
            continue;
        }
        if (!out.cuts.empty() && lead + i != out.cuts[0].next) {   // the slot that holds more of the history
            if (lead + i < out.cuts[0].next) continue;
            found.clear();
            out.cuts.clear();
        }
        found.push_back(&s);
        out.cuts.push_back({s.id, keep, tokens, lead + i});
    }
    for (size_t k = 1; k < found.size(); ++k) {
        bool same = out.cuts[k].turns == out.cuts[0].turns;
        for (size_t i = 0; same && i < out.cuts[0].turns; ++i) same = found[k]->turns[i] == found[0]->turns[i];
        if (!same) {
            out.reason = "tie: slots " + std::to_string(found[0]->id) + " and " + std::to_string(found[k]->id) +
                         " both hold the history with different text";
            out.cuts.clear();
            return out;
        }
    }
    if (out.cuts.empty()) out.reason = why.empty() ? "no slot holds a conversation" : why;
    return out;
}

// What the last kept turn still lacks: a reply the slot generated has no end yet.
inline std::string turn_end(std::string_view last_kept) {
    if (detail::ends_with(last_kept, "<|im_end|>\n")) return {};
    return detail::ends_with(last_kept, "<|im_end|>") ? "\n" : "<|im_end|>\n";
}

// What follows the kept turns of a cold match: one user turn saying what the
// client's shared request says (its own system text, no tools, the directive),
// and a reply that starts after an empty think block. (After a shared match the
// request's own turns follow, from Cut::next on.)
inline std::string instruction_tail(const Request& request, std::string_view last_kept) {
    using namespace detail;
    std::string out = turn_end(last_kept);
    out += "<|im_start|>user\n";
    const size_t lead = leading_system_turns(request.turns);
    if (lead > 0) out += content(request.turns[lead - 1]);
    out += "\n\n";
    out += kNoTools;
    out += kDirective;
    out += "<|im_end|>\n<|im_start|>assistant\n<think></think>";
    return out;
}

// Makes a compaction reply open its <state_snapshot>: the client accepts a
// summary only inside that tag and otherwise asks for it all over again. Some
// replies write <summary> in its place. Fed every token the slot's sampler
// picks; right after the reply's first </analysis> it returns the opening's
// tokens instead, whatever was sampled. Where the model writes them itself,
// nothing changes. The reply is then sampled as before, its closing tag too.
class SnapshotOpener {
public:
    using TokenText = std::function<std::string(int32_t)>;
    using Encode = std::function<std::vector<int32_t>(const std::string&)>;

    SnapshotOpener(const Encode& encode, TokenText text)
        : spaced_(encode("\n\n<state_snapshot>")), bare_(encode("<state_snapshot>")), text_(std::move(text)) {}

    // The token the reply continues with, given the one sampled for it.
    int32_t next(int32_t sampled) {
        if (done_) return sampled;
        if (forced_ == nullptr) {
            tail_ += text_(sampled);
            const size_t at = tail_.find(kAnalysisEnd);
            if (at == std::string::npos) {
                if (tail_.size() >= kAnalysisEnd.size()) tail_.erase(0, tail_.size() - kAnalysisEnd.size() + 1);
                return sampled;
            }
            // A token may end the tag and go on: with blanks, or with other
            // text, and then the reply is left as it is.
            const std::string_view rest = std::string_view(tail_).substr(at + kAnalysisEnd.size());
            if (!detail::strip(rest).empty()) done_ = true;
            else forced_ = rest.empty() ? &spaced_ : &bare_;
            return sampled;
        }
        const int32_t out = (*forced_)[at_++];
        changed_ = changed_ || out != sampled;
        done_ = at_ == forced_->size();
        return out;
    }

    // The token the opening forces for the next emitted token, or -1 while it forces none.
    int32_t forced_next() const { return (!done_ && forced_ != nullptr) ? (*forced_)[at_] : -1; }

    // True once the opening is written, and whether the model would have
    // written something else.
    bool opened() const { return done_ && forced_ != nullptr; }
    bool changed() const { return changed_; }

private:
    static constexpr std::string_view kAnalysisEnd = "</analysis>";
    std::vector<int32_t> spaced_, bare_;
    TokenText text_;
    std::string tail_;
    const std::vector<int32_t>* forced_ = nullptr;
    size_t at_ = 0;
    bool changed_ = false, done_ = false;

public:
    SnapshotOpener(const SnapshotOpener&) = delete;   // forced_ points into it
    SnapshotOpener& operator=(const SnapshotOpener&) = delete;
};

}  // namespace compaction
}  // namespace qinf
