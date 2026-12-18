// test_fast_compaction.cpp — --fast-compaction's decisions, model-free.
//
// Pins src/server/fast_compaction.h on conversations shaped like Qwen Code's:
// what counts as a compaction request, which slot holds its history (and which
// must never be taken for it), and what is appended to that slot.

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "../../src/server/fast_compaction.h"

using namespace qinf::compaction;

namespace {

const std::string kPrompt = std::string(kPromptOpening) + " is about to overflow. Write a <state_snapshot>.";
const std::string kSharedAsk = kPrompt + "\n\n" + std::string(kNoTools) + std::string(kDirective);

std::string turn(const std::string& role, const std::string& content) {
    return role + "\n" + content + (role == "tool" ? "\n" : "") + "<|im_end|>\n";
}

const std::string kSnap = "<state_snapshot><goal>g</goal></state_snapshot>";
const std::string kReminder = "<system-reminder>files</system-reminder>";
const std::string kTyped = "please fix the parser";

// The history both sides share, as the slot holds it (thinking kept, the
// user's text after the injected context).
std::vector<std::string> history() {
    return {turn("user", "startup\n" + kSnap + "\nResume from here."),
            turn("assistant", "<think>\nhm\n</think>\n\nGot it."),
            turn("user", kReminder + kTyped),
            turn("assistant", "<think>\nlook\n</think>\n\n<tool_call>\n<function=read>\n</function>\n</tool_call>"),
            turn("tool", "<tool_response>\nint x;\n</tool_response>"),
            turn("assistant", "<think></think>Done.")};
}

// The same history as the cold request renders it: no thinking, the old
// summary's closing text rewritten, the user's parts in the order typed.
Request cold_request(size_t n = 6) {
    Request r;
    r.turns = {turn("system", "Reasoning effort is set to off."), turn("system", kPrompt),
               turn("user", "startup\n" + kSnap),
               turn("assistant", "<think></think>Got it."),
               turn("user", kTyped + kReminder),
               turn("assistant", "<think></think><tool_call>\n<function=read>\n</function>\n</tool_call>"),
               turn("tool", "<tool_response>\nint x;\n</tool_response>"),
               turn("assistant", "<think></think>Done.")};
    r.turns.resize(2 + n);
    r.turns.push_back(turn("user", std::string(kDirective)));
    r.turns.push_back("assistant\n<think></think>");
    r.user_parts = {{kTyped, kReminder}};
    return r;
}

Slot slot(int id, std::vector<std::string> body, const std::string& system = "you are an agent, with tools") {
    Slot s;
    s.id = id;
    s.turns = {turn("system", system)};
    for (auto& t : body) s.turns.push_back(std::move(t));
    for (size_t i = 0; i < s.turns.size(); ++i) s.turn_begin.push_back(i * 100);
    s.n_tokens = s.turns.size() * 100;
    return s;
}

const Limits kRoom{100000, 1000, 8000};

std::vector<Message> cold_messages() {
    return {{"system", "\n" + kPrompt}, {"user", "startup"}, {"assistant", "Got it."},
            {"user", std::string(kDirective)}};
}

}  // namespace

// ── recognise ────────────────────────────────────────────────────────────────

TEST(FastCompactionRecognise, ColdAndShared) {
    EXPECT_EQ(recognise(cold_messages(), false, true), Kind::Cold);
    const std::vector<Message> shared = {{"system", "agent"}, {"user", "hi"}, {"assistant", "yo"},
                                         {"user", kSharedAsk}};
    EXPECT_EQ(recognise(shared, true, false), Kind::Shared);
}

TEST(FastCompactionRecognise, ColdNeedsNoToolsThinkingOffAndOneSystemMessage) {
    EXPECT_EQ(recognise(cold_messages(), true, true), Kind::None);
    EXPECT_EQ(recognise(cold_messages(), false, false), Kind::None);
    auto m = cold_messages();
    m.insert(m.begin() + 1, {"system", "more"});
    EXPECT_EQ(recognise(m, false, true), Kind::None);
}

TEST(FastCompactionRecognise, RewordedClientIsNotRecognised) {
    auto m = cold_messages();
    m.front().content = "You summarize conversations.";
    EXPECT_EQ(recognise(m, false, true), Kind::None);
    m = cold_messages();
    m.back().content = "First, think. Then, produce the <state_snapshot> XML.";
    EXPECT_EQ(recognise(m, false, true), Kind::None);
    // Shared without the no-tools sentence.
    EXPECT_EQ(recognise({{"user", kPrompt + "\n\n" + std::string(kDirective)}}, true, false), Kind::None);
    // A user merely quoting the directive.
    EXPECT_EQ(recognise({{"user", "what does this mean: " + std::string(kDirective)}}, true, false), Kind::None);
}

// ── match ────────────────────────────────────────────────────────────────────

TEST(FastCompactionMatch, LiveSlotWithThinkingReorderedPartsAndRewrittenSummary) {
    const Match m = match(cold_request(), {slot(2, history())}, kRoom);
    ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
    EXPECT_EQ(m.cuts[0].slot, 2);
    EXPECT_EQ(m.cuts[0].turns, 7u);
    EXPECT_EQ(m.cuts[0].tokens, 700u);
}

TEST(FastCompactionMatch, SlotMayHoldMoreTurnsAfter) {
    auto body = history();
    body.push_back(turn("user", "one more"));
    body.push_back("assistant\n<think>\nstill going");
    const Match m = match(cold_request(), {slot(0, body)}, kRoom);
    ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
    EXPECT_EQ(m.cuts[0].turns, 7u);
    EXPECT_EQ(m.cuts[0].tokens, 700u);
}

TEST(FastCompactionMatch, GeneratedLastReplyWithoutItsEnd) {
    auto body = history();
    body.back() = "assistant\n<think>\nthen\n</think>\n\nDone.";
    const Match m = match(cold_request(), {slot(0, body)}, kRoom);
    ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
    EXPECT_EQ(m.cuts[0].tokens, 700u);
}

TEST(FastCompactionMatch, AnotherConversationFallsBack) {
    // A subagent: the same startup turn, its own task.
    const std::vector<std::string> sub = {history()[0], history()[1], turn("user", "search the repo"),
                                          history()[3], history()[4], history()[5]};
    const Match m = match(cold_request(), {slot(1, sub)}, kRoom);
    EXPECT_TRUE(m.cuts.empty());
    EXPECT_EQ(m.reason, "slot 1: history turn 2 of 6 differs (user)");
}

TEST(FastCompactionMatch, EditedHistoryFallsBack) {
    for (size_t at : {1u, 3u, 4u, 5u}) {
        auto body = history();
        const size_t end = body[at].rfind("<|im_end|>");
        body[at].insert(end, "x");
        EXPECT_TRUE(match(cold_request(), {slot(0, body)}, kRoom).cuts.empty()) << "turn " << at;
    }
    auto body = history();
    body.erase(body.begin() + 3, body.begin() + 5);
    EXPECT_TRUE(match(cold_request(), {slot(0, body)}, kRoom).cuts.empty());
    // A slot that stops short of the request.
    body = history();
    body.pop_back();
    EXPECT_TRUE(match(cold_request(), {slot(0, body)}, kRoom).cuts.empty());
}

TEST(FastCompactionMatch, AShortSlotIsToldApartFromADifferentOne) {
    // The request ends with a tool result the slot has not been sent.
    auto body = history();
    body.resize(4);
    Match m = match(cold_request(), {slot(0, body)}, kRoom);
    EXPECT_TRUE(m.cuts.empty());
    EXPECT_EQ(m.reason, "slot 0: stops 2 turn(s) short of the request's 6");
    // Short and different: the difference is what is reported.
    body[2] = turn("user", "something else");
    m = match(cold_request(), {slot(0, body)}, kRoom);
    EXPECT_EQ(m.reason, "slot 0: history turn 2 of 6 differs (user), and the slot stops 2 turn(s) short");
}

TEST(FastCompactionSplit, TurnsAndWhereTheyStart) {
    const std::vector<int32_t> t = {5, 9, 1, 2, 9, 3, 9, 9, 4};
    std::vector<std::string> turns;
    std::vector<size_t> begin;
    split_turns(t, 9, [](const int32_t* p, size_t n) {
        std::string s;
        for (size_t i = 0; i < n; ++i) s += std::to_string(p[i]);
        return s;
    }, turns, &begin);
    EXPECT_EQ(turns, (std::vector<std::string>{"12", "3", "", "4"}));   // tokens before the first marker: none
    EXPECT_EQ(begin, (std::vector<size_t>{1, 4, 6, 7}));
}

TEST(FastCompactionMatch, FirstTurnMayDifferOnlyAroundTheSameSummary) {
    auto body = history();
    body[0] = turn("user", "startup\n<state_snapshot><goal>other</goal></state_snapshot>");
    EXPECT_TRUE(match(cold_request(), {slot(0, body)}, kRoom).cuts.empty());
    body[0] = turn("user", "another first prompt");
    EXPECT_TRUE(match(cold_request(), {slot(0, body)}, kRoom).cuts.empty());
    // Only the first: a later user turn with the same summary but other text.
    body = history();
    Request r = cold_request();
    r.turns[4] = turn("user", "a" + kSnap);
    body[2] = turn("user", "b" + kSnap);
    EXPECT_TRUE(match(r, {slot(0, body)}, kRoom).cuts.empty());
}

TEST(FastCompactionMatch, UserTurnMayOnlyReorderItsOwnParts) {
    Request r = cold_request();
    r.user_parts.clear();   // sent as one string: no other order exists
    EXPECT_TRUE(match(r, {slot(0, history())}, kRoom).cuts.empty());
    auto body = history();
    std::string other = kTyped + kReminder;
    std::swap(other[0], other[1]);   // same length, same characters
    body[2] = turn("user", other);
    EXPECT_TRUE(match(cold_request(), {slot(0, body)}, kRoom).cuts.empty());
    // Three parts, one of them a prefix of another.
    r = cold_request();
    r.turns[4] = turn("user", "ab" "a" "c");
    r.user_parts = {{"ab", "a", "c"}};
    body = history();
    body[2] = turn("user", "a" "c" "ab");
    EXPECT_EQ(match(r, {slot(0, body)}, kRoom).cuts.size(), 1u);
}

TEST(FastCompactionMatch, DifferentKeptTextInTwoSlotsIsATie) {
    const Match m = match(cold_request(), {slot(0, history()), slot(1, history(), "another agent")}, kRoom);
    EXPECT_TRUE(m.cuts.empty());
    EXPECT_EQ(m.reason, "tie: slots 0 and 1 both hold the history with different text");
}

TEST(FastCompactionMatch, AForkThatSharesTheKeptTurnsIsNotATie) {
    auto fork = history();
    fork.push_back(turn("user", "suggest a next step"));
    const Match m = match(cold_request(), {slot(0, history()), slot(1, fork)}, kRoom);
    ASSERT_EQ(m.cuts.size(), 2u) << m.reason;
    EXPECT_EQ(m.cuts[0].tokens, m.cuts[1].tokens);
}

TEST(FastCompactionMatch, AnEarlierColdRequestsSlotIsNotACandidate) {
    // It holds the history too, under the compaction prompt; with it counted, a
    // retried compaction would tie with the live slot.
    Slot old = slot(0, history(), kPrompt);
    EXPECT_TRUE(match(cold_request(), {old}, kRoom).cuts.empty());
    const Match m = match(cold_request(), {old, slot(1, history())}, kRoom);
    ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
    EXPECT_EQ(m.cuts[0].slot, 1);
}

TEST(FastCompactionMatch, TooFullAndBusy) {
    Match m = match(cold_request(), {slot(0, history())}, Limits{9699, 1000, 8000});
    EXPECT_TRUE(m.cuts.empty());
    EXPECT_EQ(m.reason, "slot 0: too full: 700 kept + 1000 appended + 8000 reserved > 9699");
    EXPECT_EQ(match(cold_request(), {slot(0, history())}, Limits{9700, 1000, 8000}).cuts.size(), 1u);
    Slot s = slot(0, history());
    s.busy = true;
    m = match(cold_request(), {s}, kRoom);
    EXPECT_TRUE(m.cuts.empty());
    EXPECT_EQ(m.reason, "slot 0: holds the conversation but is busy");
}

TEST(FastCompactionMatch, ShortHistoryAndOtherShapesFallBack) {
    EXPECT_TRUE(match(cold_request(3), {slot(0, history())}, kRoom).cuts.empty());
    EXPECT_EQ(match(cold_request(4), {slot(0, history())}, kRoom).cuts.size(), 1u);
    Request r = cold_request();
    r.turns.pop_back();
    EXPECT_TRUE(match(r, {slot(0, history())}, kRoom).cuts.empty());
    EXPECT_EQ(match(cold_request(), {}, kRoom).reason, "no slot holds a conversation");
}

// ── what is appended ─────────────────────────────────────────────────────────

TEST(FastCompactionTail, SaysWhatTheSharedRequestSays) {
    const std::string tail = instruction_tail(cold_request(), history().back());
    EXPECT_EQ(tail, "<|im_start|>user\n" + kSharedAsk + "<|im_end|>\n<|im_start|>assistant\n<think></think>");
}

TEST(FastCompactionTail, ClosesAnUnfinishedLastTurn) {
    const std::string rest = "<|im_start|>user\n" + kSharedAsk + "<|im_end|>\n<|im_start|>assistant\n<think></think>";
    EXPECT_EQ(instruction_tail(cold_request(), "assistant\n<think></think>Done."), "<|im_end|>\n" + rest);
    EXPECT_EQ(instruction_tail(cold_request(), "assistant\n<think></think>Done.<|im_end|>"), "\n" + rest);
}

TEST(FastCompactionTail, CloseThinkOnlyWhereOneWasOpened) {
    std::string p = "x<|im_start|>assistant\n<think>";
    EXPECT_TRUE(close_think(p));
    EXPECT_EQ(p, "x<|im_start|>assistant\n<think></think>");
    EXPECT_FALSE(close_think(p));
    EXPECT_EQ(p, "x<|im_start|>assistant\n<think></think>");
}

// ── the reply's opening tag ──────────────────────────────────────────────────

namespace {

// A vocabulary of text pieces; the reply's opening is cut as the model cuts it.
struct Pieces {
    std::vector<std::string> text;
    int32_t id(const std::string& t) {
        for (size_t i = 0; i < text.size(); ++i)
            if (text[i] == t) return static_cast<int32_t>(i);
        text.push_back(t);
        return static_cast<int32_t>(text.size() - 1);
    }
    SnapshotOpener opener() {
        return SnapshotOpener(
            [this](const std::string& s) {
                std::vector<int32_t> out;
                if (s.substr(0, 2) == "\n\n") out.push_back(id("\n\n"));
                for (const char* t : {"<", "state", "_snapshot", ">"}) out.push_back(id(t));
                return out;
            },
            [this](int32_t i) { return text[i]; });
    }
    // Samples `sampled` one after another; returns the text really written.
    std::string run(SnapshotOpener& o, const std::vector<std::string>& sampled) {
        std::string out;
        for (const auto& t : sampled) out += text[o.next(id(t))];
        return out;
    }
};

}  // namespace

TEST(FastCompactionOpener, ReplacesAnotherTagAfterTheAnalysis) {
    Pieces v;
    auto o = v.opener();
    EXPECT_EQ(v.run(o, {"<", "analysis", ">", "a", "</", "analysis", ">"}), "<analysis>a</analysis>");
    EXPECT_FALSE(o.opened());
    EXPECT_EQ(v.run(o, {"\n\n", "<", "summary", ">", "\n"}), "\n\n<state_snapshot>");
    EXPECT_TRUE(o.opened());
    EXPECT_TRUE(o.changed());
    EXPECT_EQ(v.run(o, {"x", "</", "analysis", ">", "y"}), "x</analysis>y") << "once per reply";
}

TEST(FastCompactionOpener, ChangesNothingWhenTheModelWritesIt) {
    Pieces v;
    auto o = v.opener();
    const std::vector<std::string> reply = {"a", "</", "analysis", ">", "\n\n", "<", "state", "_snapshot", ">", "\n", "b"};
    std::string all;
    for (const auto& t : reply) all += t;
    EXPECT_EQ(v.run(o, reply), all);
    EXPECT_TRUE(o.opened());
    EXPECT_FALSE(o.changed());
}

TEST(FastCompactionOpener, TheTagMayEndInsideAToken) {
    Pieces v;
    auto blank = v.opener();
    EXPECT_EQ(v.run(blank, {".</", "analysis", ">\n\n", "<", "summary", ">", "\n"}), ".</analysis>\n\n<state_snapshot>");
    auto text = v.opener();
    EXPECT_EQ(v.run(text, {"</analysis", "><", "state", "_snapshot", ">"}), "</analysis><state_snapshot>") << "left alone";
    EXPECT_FALSE(text.opened());
}

TEST(FastCompactionOpener, AReplyThatWouldEndAfterItsAnalysisGoesOn) {
    Pieces v;
    auto o = v.opener();
    EXPECT_EQ(v.run(o, {"</", "analysis", ">", "<|im_end|>", "q", "q", "q", "q"}), "</analysis>\n\n<state_snapshot>");
}

TEST(FastCompactionOpener, WithoutAnAnalysisTheReplyIsLeftAlone) {
    Pieces v;
    auto o = v.opener();
    const std::vector<std::string> reply = {"<", "analysis", ">", "long ", "text ", "</", "summary", ">", "end"};
    std::string all;
    for (const auto& t : reply) all += t;
    EXPECT_EQ(v.run(o, reply), all);
    EXPECT_FALSE(o.opened());
}
