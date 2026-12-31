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
// unless it is still being generated, "<|im_end|>\n". Muse writes its chats another
// way (several addressed messages a turn): Format names what differs, and its
// messages are first put into turns of this shape (atem_turns), so that one set of
// rules decides for both.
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

// What the two chat formats write differently.
struct Format {
    std::string_view turn_start;    // the special token every turn begins with
    std::string_view turn_end;      // what a generated reply still lacks
    std::string_view user_open;     // a user turn up to its content
    std::string_view user_close;    // its end and the generation prompt of a reply without thinking
    // What such a reply begins with, forced on it (SnapshotOpener). Empty where the
    // generation prompt itself closes the thinking.
    std::string_view first_words;
    // How much of the summary's opening tag SnapshotOpener writes. Muse has ">" and the
    // line break after it as one token: given the bracket alone it ends its reply there.
    std::string_view snapshot_tag;
    // The shared request is rendered with the conversation's own thinking level, so it
    // is the slot's stream plus one turn: the ordinary prefix reuse finds it, in memory
    // or on disk. False: it is matched like a cold one.
    bool shared_is_prefix;
    bool addressed;                 // atem_turns applies
};
inline constexpr Format kChatMl{"<|im_start|>", "<|im_end|>\n", "<|im_start|>user\n",
                                "<|im_end|>\n<|im_start|>assistant\n<think></think>", "", "<state_snapshot>", false, false};
inline constexpr Format kAtem{"<|start|>", "<|eot|>", "<|start|>user<|message|>",
                              "<|eot|><|start|>assistant", " to=user<|message|>", "<state_snapshot", true, true};

struct Message {
    std::string role;
    std::string content;   // the text parts joined, as the template renders it
};

enum class Kind { None, Shared, Cold };

struct Request {
    Kind kind = Kind::Cold;
    std::vector<std::string> turns;   // the whole rendered request, generation prompt included
    std::vector<size_t> turn_begin;   // token position of each turn's <|im_start|>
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

// Muse's messages, as split_turns cuts them ("role recipient<|message|>text<|eom|>"),
// as turns of the shape above, in place:
//   - the assistant's messages in a row are one turn; what it said to itself stands in a
//     think block, the others keep their recipient;
//   - the system message becomes two: the fixed text around the client's instructions
//     without the thinking level, then the instructions (and the tools);
//   - a tool's name leads its result.
inline void atem_turns(std::vector<std::string>& turns, std::vector<size_t>& begin) {
    using namespace detail;
    constexpr std::string_view kMessage = "<|message|>", kEom = "<|eom|>", kEot = "<|eot|>", kEnd = "<|im_end|>\n";
    constexpr std::string_view kIdentityEnd = "\n\nKnowledge cutoff: ", kDate = "Current date: ",
                               kStrength = "\n\nReasoning strength: ";
    std::vector<std::string> out;
    std::vector<size_t> at;
    std::string thought, said;
    bool open = false, ended = false;   // an assistant turn is being collected; its last message has its end
    const auto flush = [&] {
        if (!open) return;
        out.push_back("assistant\n" + (thought.empty() ? std::string() : "<think>" + thought + "</think>") + said +
                      (ended ? std::string(kEnd) : std::string()));
        thought.clear();
        said.clear();
        open = false;
    };
    for (size_t i = 0; i < turns.size(); ++i) {
        const std::string_view raw = turns[i];
        const size_t bar = raw.find(kMessage);
        const std::string_view head = raw.substr(0, bar);
        std::string_view body = bar == std::string_view::npos ? std::string_view() : raw.substr(bar + kMessage.size());
        const bool has_end = ends_with(body, kEom) || ends_with(body, kEot);
        if (has_end) body.remove_suffix(ends_with(body, kEom) ? kEom.size() : kEot.size());
        if (starts_with(head, "assistant")) {
            if (!open) at.push_back(begin[i]);
            open = true;
            ended = has_end;
            const std::string_view to = head.substr(9);
            if (to == " to=self") thought += body;
            else said += std::string(to) + (bar == std::string_view::npos ? "" : "\n") + std::string(body) + "\n";
            continue;
        }
        flush();
        const std::string end(has_end ? kEnd : std::string_view());
        const size_t space = head.find(' ');
        const std::string role(head.substr(0, space));
        const size_t cutoff = body.find(kIdentityEnd), level = body.rfind(kStrength);
        if (role == "system" && out.empty() && cutoff != std::string_view::npos && level != std::string_view::npos) {
            size_t from = body.find("\n\n", cutoff + kIdentityEnd.size());
            if (from <= level && starts_with(body.substr(std::min(body.size(), from + 2)), kDate))
                from = body.find("\n\n", from + 2);
            const size_t after = body.find(".", level);
            if (from <= level && after != std::string_view::npos) {
                const std::string_view own = from == level ? std::string_view() : body.substr(from + 2, level - from - 2);
                out.push_back("system\n" + std::string(body.substr(0, cutoff)) + std::string(body.substr(after)) + std::string(kEnd));
                out.push_back("system\n" + std::string(own) + end);
                at.insert(at.end(), 2, begin[i]);
                continue;
            }
        }
        out.push_back(role + "\n" + (space == std::string_view::npos ? "" : std::string(head.substr(space + 1)) + "\n") +
                      std::string(body) + end);
        at.push_back(begin[i]);
    }
    flush();
    turns = std::move(out);
    begin = std::move(at);
}

// A user's content part as the chat shows it: Muse's template breaks up what could be
// taken for its own marks.
inline std::string shown_part(const Format& f, std::string part) {
    if (!f.addressed) return part;
    for (const auto& [from, to] : {std::pair<std::string_view, std::string_view>{"<|", "< |"},
                                   {"<image>", "< image>"}, {"<video>", "< video>"}})
        for (size_t p = 0; (p = part.find(from, p)) != std::string::npos; p += to.size()) part.replace(p, from.size(), to);
    return part;
}

// split_turns, and for Muse atem_turns.
inline void read_turns(const Format& f, const std::vector<int32_t>& tokens, int32_t marker,
                       const std::function<std::string(const int32_t*, size_t)>& text,
                       std::vector<std::string>& turns, std::vector<size_t>& begin) {
    split_turns(tokens, marker, text, turns, &begin);
    if (f.addressed) atem_turns(turns, begin);
}

// Which slot holds the request's history. Every turn after the leading system
// turns must be the slot's turn at the same place: equal; or an assistant turn
// equal without its thinking; or a user turn with the same parts in another
// order. The first may also be the same earlier summary inside other text (the
// client rewrites what follows it). The slot may hold more turns after the last one.
// Cold: the client's system turns differ by design, and every turn of the history
// that the slot has must match.
// Shared: the system turns must be equal but for the reasoning effort, and the
// slot may also differ before the end (a last reply rendered differently).
// Either slot may stop before the end (a tool result it was never sent): the
// request's turns from there on are appended as sent. It must hold at least
// kMinTurns turns, 1 of them the assistant's, and half of the request's tokens.
// The slot that holds the most turns is taken.
inline Match match(const Request& req, const std::vector<Slot>& slots, const Limits& lim) {
    using namespace detail;
    Match out;
    const auto& rt = req.turns;
    const size_t lead = leading_system_turns(rt);
    const bool shared = req.kind == Kind::Shared;
    if (lead == 0 || rt.size() < lead + 2 || role(rt.back()) != "assistant" ||
        role(rt[rt.size() - 2]) != "user" || (!shared && content(rt[rt.size() - 2]) != kDirective) ||
        req.turn_begin.size() != rt.size()) {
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
        if (i < n && (shared || i == have)) {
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
inline std::string turn_end(std::string_view last_kept, const Format& f = kChatMl) {
    if (detail::ends_with(last_kept, "<|im_end|>\n")) return {};
    return detail::ends_with(last_kept, "<|im_end|>") ? "\n" : std::string(f.turn_end);
}

// What follows the history of a cold match: one user turn saying what the
// client's shared request says (its own system text, no tools, the directive),
// and a reply that starts after an empty think block. The history turns the slot
// does not hold, Cut::next on, come before it as sent. (After a shared match all
// of the request's own turns follow, from Cut::next on.)
inline std::string instruction_tail(const Request& request, std::string_view last_kept, const Format& f = kChatMl) {
    using namespace detail;
    std::string out = turn_end(last_kept, f);
    out += f.user_open;
    const size_t lead = leading_system_turns(request.turns);
    if (lead > 0) out += content(request.turns[lead - 1]);
    out += "\n\n";
    out += kNoTools;
    out += kDirective;
    out += f.user_close;
    return out;
}

// Makes a compaction reply open its <state_snapshot>: the client accepts a
// summary only inside that tag and otherwise asks for it all over again. Some
// replies write <summary> in its place. Fed every token the slot's sampler
// picks; right after the reply's first </analysis> it returns the opening's
// tokens instead, whatever was sampled. Where the model writes them itself,
// nothing changes. The reply is then sampled as before, its closing tag too.
// Format's first_words are written before anything the model picks.
class SnapshotOpener {
public:
    using TokenText = std::function<std::string(int32_t)>;
    using Encode = std::function<std::vector<int32_t>(const std::string&)>;

    SnapshotOpener(const Encode& encode, TokenText text, const Format& f = kChatMl)
        : spaced_(encode("\n\n" + std::string(f.snapshot_tag))), bare_(encode(std::string(f.snapshot_tag))), text_(std::move(text)) {
        if (!f.first_words.empty()) first_ = encode(std::string(f.first_words));
    }

    // The token the reply continues with, given the one sampled for it.
    int32_t next(int32_t sampled) {
        if (first_at_ < first_.size()) return first_[first_at_++];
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
    int32_t forced_next() const {
        if (first_at_ < first_.size()) return first_[first_at_];
        return (!done_ && forced_ != nullptr) ? (*forced_)[at_] : -1;
    }

    // True once the opening is written, and whether the model would have
    // written something else.
    bool opened() const { return done_ && forced_ != nullptr; }
    bool changed() const { return changed_; }

private:
    static constexpr std::string_view kAnalysisEnd = "</analysis>";
    std::vector<int32_t> spaced_, bare_, first_;
    size_t first_at_ = 0;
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
