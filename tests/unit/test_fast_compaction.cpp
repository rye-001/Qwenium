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
    for (size_t i = 0; i < r.turns.size(); ++i) r.turn_begin.push_back(i * 100);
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
    EXPECT_EQ(recognise(shared, true, true), Kind::Shared);    // Qwen Code since about 0.30.9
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
}

TEST(FastCompactionMatch, WhatAShortSlotNeverSawIsLeftToAppend) {
    // The request ends with a tool result and a reply the slot does not have.
    auto body = history();
    body.resize(4);
    Match m = match(cold_request(), {slot(0, body)}, kRoom);
    ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
    EXPECT_EQ(m.cuts[0].turns, 5u);       // the slot's system turn and four of the history
    EXPECT_EQ(m.cuts[0].tokens, 500u);
    EXPECT_EQ(m.cuts[0].next, 6u);        // behind the request's two system turns: the tool result
    // Another slot that holds all of it is the better one, whichever comes first.
    for (bool first : {true, false}) {
        const Slot a = slot(0, body), b = slot(1, history());
        m = match(cold_request(), first ? std::vector<Slot>{a, b} : std::vector<Slot>{b, a}, kRoom);
        ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
        EXPECT_EQ(m.cuts[0].slot, 1);
    }
    // What is appended needs room too.
    m = match(cold_request(), {slot(0, body)}, Limits{9699, 1000, 8000});
    EXPECT_EQ(m.reason, "slot 0: too full: 500 kept + 1200 appended + 8000 reserved > 9699");
    EXPECT_EQ(match(cold_request(), {slot(0, body)}, Limits{9700, 1000, 8000}).cuts.size(), 1u);
}

TEST(FastCompactionMatch, AShortSlotWithTooLittleOrAnotherTurnFallsBack) {
    // Three turns are no evidence; four of a much longer history are too few.
    auto body = history();
    body.resize(3);
    EXPECT_EQ(match(cold_request(), {slot(0, body)}, kRoom).reason,
              "slot 0: holds only the first 3 of 6 history turns (300 tokens missing)");
    Request longer = cold_request();
    longer.turns.insert(longer.turns.end() - 2, 8, turn("tool", "x"));
    for (size_t i = longer.turn_begin.size(); i < longer.turns.size(); ++i) longer.turn_begin.push_back(i * 100);
    body = history();
    body.resize(4);
    EXPECT_EQ(match(longer, {slot(0, body)}, kRoom).reason,
              "slot 0: holds only the first 4 of 14 history turns (1000 tokens missing)");
    // Short and different, in the middle or in its last turn: never cut before the difference.
    body[3] = turn("assistant", "<think></think>something else");
    EXPECT_EQ(match(cold_request(), {slot(0, body)}, kRoom).reason,
              "slot 0: history turn 3 of 6 differs (assistant), and the slot stops 2 turn(s) short");
    body = history();
    body.resize(4);
    body[2] = turn("user", "something else");
    const Match m = match(cold_request(), {slot(0, body)}, kRoom);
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

// ── match: a session's first request (Shared) ───────────────────────────────

namespace {

const std::string kAgent = "you are an agent, with tools";
const std::string kTools = "\n\n# Tools\n\n<tools>\nread, write.\n</tools>";

// The conversation's own prompt with another reasoning effort, then `more`, then the ask. 100 tokens a turn.
Request shared_request(const std::vector<std::string>& more = {}) {
    Request r;
    r.kind = Kind::Shared;
    r.turns = {turn("system", "Reasoning effort is set to off." + kTools), turn("system", kAgent)};
    for (std::string t : history()) {   // the same text; the client may leave the thinking out
        if (t == history()[3]) t = turn("assistant", "<think></think><tool_call>\n<function=read>\n</function>\n</tool_call>");
        r.turns.push_back(t);
    }
    for (const auto& t : more) r.turns.push_back(t);
    r.turns.push_back(turn("user", kSharedAsk));
    r.turns.push_back("assistant\n<think></think>");
    for (size_t i = 0; i < r.turns.size(); ++i) r.turn_begin.push_back(i * 100);
    return r;
}

// As the conversation's requests left it: its effort first, then the agent's system turn.
Slot live(int id, std::vector<std::string> body, const std::string& system = kAgent, const std::string& tools = kTools) {
    Slot s = slot(id, std::move(body), system);
    s.turns.insert(s.turns.begin(), turn("system", "Reasoning effort is set to high." + tools));
    s.turn_begin.push_back(s.turn_begin.size() * 100);
    s.n_tokens = s.turns.size() * 100;
    return s;
}

}  // namespace

TEST(FastCompactionShared, TheConversationIsFoundThoughItsEffortDiffers) {
    const Match m = match(shared_request(), {live(1, history())}, kRoom);
    ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
    EXPECT_EQ(m.cuts[0].slot, 1);
    EXPECT_EQ(m.cuts[0].turns, 8u);
    EXPECT_EQ(m.cuts[0].tokens, 800u);
    EXPECT_EQ(m.cuts[0].next, 8u);        // the ask
}

TEST(FastCompactionShared, WhatTheSlotNeverSawIsLeftToAppend) {
    // The slot stops at the reply that made a call; the request brings the result.
    const std::vector<std::string> more = {turn("assistant", "<think></think><tool_call>b</tool_call>"),
                                           turn("tool", "result")};
    auto body = history();
    body.push_back("assistant\n<think>\nhm\n</think>\n\n<tool_call>b</tool_call>");
    Match m = match(shared_request(more), {live(0, body)}, kRoom);
    ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
    EXPECT_EQ(m.cuts[0].tokens, 900u);
    EXPECT_EQ(m.cuts[0].next, 9u);        // the result, then the ask
    // The client renders that reply differently: cut before it.
    body.back() = "assistant\n<think>\nhm\n</think>\n\n<tool_call>b </tool_call>";
    m = match(shared_request(more), {live(0, body)}, kRoom);
    ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
    EXPECT_EQ(m.cuts[0].tokens, 800u);
    EXPECT_EQ(m.cuts[0].next, 8u);
}

TEST(FastCompactionShared, AnotherAgentOrTooLittleOfItIsServedAsSent) {
    Match m = match(shared_request(), {live(0, history(), "you are a helper")}, kRoom);
    EXPECT_TRUE(m.cuts.empty());
    EXPECT_EQ(m.reason, "slot 0: another system prompt");
    m = match(shared_request(), {live(0, history(), kAgent, "\n\n# Tools\n\n<tools>\nread.\n</tools>")}, kRoom);
    EXPECT_EQ(m.reason, "slot 0: another system prompt");   // other tools
    // A helper of the same kind: the startup turns, then its own task.
    auto body = history();
    body[2] = turn("user", "search the repo");
    m = match(shared_request(), {live(0, body)}, kRoom);
    EXPECT_TRUE(m.cuts.empty());
    EXPECT_EQ(m.reason, "slot 0: holds only the first 2 of 6 history turns (400 tokens missing)");
    // Four turns, but less than half of a long conversation.
    body = history();
    body.resize(4);
    m = match(shared_request(std::vector<std::string>(8, turn("tool", "x"))), {live(0, body)}, kRoom);
    EXPECT_TRUE(m.cuts.empty());
    EXPECT_EQ(m.reason, "slot 0: holds only the first 4 of 14 history turns (1000 tokens missing)");
}

TEST(FastCompactionShared, TheSlotThatHoldsMostOfItIsTaken) {
    auto shorter = history();
    shorter.pop_back();   // a fork taken one turn earlier
    for (bool first : {true, false}) {
        const Slot a = live(0, shorter), b = live(1, history());
        const Match m = match(shared_request(), first ? std::vector<Slot>{a, b} : std::vector<Slot>{b, a}, kRoom);
        ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
        EXPECT_EQ(m.cuts[0].slot, 1);
    }
}

TEST(FastCompactionShared, RoomIsCountedWithWhatIsAppended) {
    const std::vector<std::string> more = {turn("tool", "result")};
    const Match m = match(shared_request(more), {live(0, history())}, Limits{9899, 1000, 8000});
    EXPECT_TRUE(m.cuts.empty());
    EXPECT_EQ(m.reason, "slot 0: too full: 800 kept + 1100 appended + 8000 reserved > 9899");
    EXPECT_EQ(match(shared_request(more), {live(0, history())}, Limits{9900, 1000, 8000}).cuts.size(), 1u);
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

TEST(FastCompactionTail, TheEndAKeptTurnStillLacks) {
    EXPECT_EQ(turn_end("assistant\nDone.<|im_end|>\n"), "");
    EXPECT_EQ(turn_end("assistant\nDone.<|im_end|>"), "\n");
    EXPECT_EQ(turn_end("assistant\nDone."), "<|im_end|>\n");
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

// ── Muse's format ────────────────────────────────────────────────────────────

namespace {

const std::string kSystemEnd = ".\n\nUse the appropriate recipient for each message.<|eot|>";

std::string muse_system(const std::string& own, const std::string& level, const std::string& date = "") {
    return "system<|message|>You are a model by M\n\nKnowledge cutoff: 2026-02-28." + date + "\n\n" + own +
           "\n\nReasoning strength: " + level + kSystemEnd;
}
std::string to(const std::string& who, const std::string& text, const std::string& end = "<|eom|>") {
    return "assistant to=" + who + "<|message|>" + text + end;
}
std::string muse_tool(const std::string& name, const std::string& text) {
    return "tool " + name + "<|message|><tool_output name=\"" + name + "\">\n" + text + "\n</tool_output><|eot|>";
}

struct Cut_ { std::vector<std::string> turns; std::vector<size_t> begin; };
Cut_ muse(std::vector<std::string> raw) {
    Cut_ c;
    for (size_t i = 0; i < raw.size(); ++i) c.begin.push_back(i * 10);
    c.turns = std::move(raw);
    atem_turns(c.turns, c.begin);
    return c;
}

// The chat as the slot holds it: thoughts kept, the last reply without its end.
std::vector<std::string> muse_chat() {
    return {muse_system("you are an agent\n\ntools: read", "256"), "user<|message|>" + kReminder + kTyped + "<|eot|>",
            to("self", "look first"), to("commentary", "I look."), to("read", "<call a>", "<|eot|>"),
            muse_tool("read", "int x;"), to("self", "aha"), to("read", "<call b>", "<|eot|>"),
            muse_tool("read", "int y;"), to("self", "done"), to("user", "Fixed.", "")};
}
Slot muse_slot(int id, std::vector<std::string> raw) {
    Slot s;
    s.id = id;
    s.n_tokens = raw.size() * 10;
    Cut_ c = muse(std::move(raw));
    s.turns = std::move(c.turns);
    s.turn_begin = std::move(c.begin);
    return s;
}
// The client's cold request for it: another system text, no thoughts, the parts as typed.
Request muse_cold(std::vector<std::string> history) {
    std::vector<std::string> raw = {muse_system(kPrompt, "8", "\n\nCurrent date: 2026-12-29.")};
    raw.insert(raw.end(), history.begin(), history.end());
    raw.push_back("user<|message|>" + std::string(kDirective) + "<|eot|>");
    raw.push_back("assistant");
    Request r;
    Cut_ c = muse(std::move(raw));
    r.turns = std::move(c.turns);
    r.turn_begin = std::move(c.begin);
    r.user_parts = {{kTyped, kReminder}};
    return r;
}
std::vector<std::string> muse_history() {
    return {"user<|message|>" + kTyped + kReminder + "<|eot|>", to("commentary", "I look."), to("read", "<call a>", "<|eot|>"),
            muse_tool("read", "int x;"), to("read", "<call b>", "<|eot|>"), muse_tool("read", "int y;"),
            to("user", "Fixed.", "<|eot|>")};
}

}  // namespace

TEST(FastCompactionMuse, MessagesBecomeTurns) {
    const Cut_ c = muse(muse_chat());
    ASSERT_EQ(c.turns.size(), 8u);   // two of the system message, then u a t a t a
    EXPECT_EQ(detail::content(c.turns[1]), "you are an agent\n\ntools: read");
    EXPECT_EQ(c.turns[0].find("256"), std::string::npos) << c.turns[0];   // the level is not part of it
    EXPECT_EQ(detail::without_think(detail::content(c.turns[3])), "to=commentary\nI look.\n to=read\n<call a>")
        << c.turns[3];
    EXPECT_EQ(c.begin, (std::vector<size_t>{0, 0, 10, 20, 50, 60, 80, 90}));
    EXPECT_FALSE(turn_end(c.turns.back(), kAtem).empty());   // the reply still lacks its end
    EXPECT_EQ(turn_end(c.turns.back(), kAtem), "<|eot|>");
    EXPECT_TRUE(turn_end(c.turns[3], kAtem).empty());
}

TEST(FastCompactionMuse, TheConversationIsFoundWithItsThoughtsAndLevel) {
    const Match m = match(muse_cold(muse_history()), {muse_slot(3, muse_chat())}, kRoom);
    ASSERT_EQ(m.cuts.size(), 1u) << m.reason;
    EXPECT_EQ(m.cuts[0].slot, 3);
    EXPECT_EQ(m.cuts[0].tokens, 110u);   // all of it
    // The slot went on after the last turn of the request: cut where that turn ends.
    auto more = muse_chat();
    more.back() += "<|eot|>";
    more.push_back("user<|message|>one more<|eot|>");
    more.push_back(to("self", "hm", ""));
    const Match cut = match(muse_cold(muse_history()), {muse_slot(0, more)}, kRoom);
    ASSERT_EQ(cut.cuts.size(), 1u) << cut.reason;
    EXPECT_EQ(cut.cuts[0].tokens, 110u);
}

TEST(FastCompactionMuse, AnythingElseIsServedAsSent) {
    const auto refused = [](std::vector<std::string> history, std::vector<std::string> chat) {
        return match(muse_cold(std::move(history)), {muse_slot(0, std::move(chat))}, kRoom).cuts.empty();
    };
    auto h = muse_history();
    h[2] = to("read", "<call z>", "<|eot|>");                      // another call
    EXPECT_TRUE(refused(h, muse_chat()));
    h = muse_history();
    h[2] = to("write", "<call a>", "<|eot|>");                     // the same text to another tool
    EXPECT_TRUE(refused(h, muse_chat()));
    h = muse_history();
    h[3] = muse_tool("read", "int z;");                             // another result
    EXPECT_TRUE(refused(h, muse_chat()));
    auto chat = muse_chat();
    chat[0] = muse_system(kPrompt, "256");                          // a slot that answered a cold request
    EXPECT_TRUE(refused(muse_history(), chat));
}

TEST(FastCompactionMuse, TheInstructionIsAMuseTurn) {
    EXPECT_EQ(instruction_tail(muse_cold(muse_history()), "assistant\nFixed.\n", kAtem),
              "<|eot|><|start|>user<|message|>" + kPrompt + "\n\n" + std::string(kNoTools) + std::string(kDirective) +
                  "<|eot|><|start|>assistant");
}

TEST(FastCompactionMuse, TheReplyIsToldWhereToBegin) {
    const std::vector<std::string> words = {" to=", "user", "<|message|>", "x", "</analysis>", "\n\n<state_snapshot", "<state_snapshot"};
    std::vector<std::string> asked;
    const auto encode = [&](const std::string& t) {
        asked.push_back(t);
        if (t == " to=user<|message|>") return std::vector<int32_t>{0, 1, 2};
        return std::vector<int32_t>{t[0] == '\n' ? 5 : 6};
    };
    SnapshotOpener o(encode, [&](int32_t id) { return words[id]; }, kAtem);
    // The tag without its bracket, which Muse joins with the line break.
    EXPECT_EQ(asked, (std::vector<std::string>{"\n\n<state_snapshot", "<state_snapshot", " to=user<|message|>"}));
    for (int32_t want : {0, 1, 2}) {
        EXPECT_EQ(o.forced_next(), want);
        EXPECT_EQ(o.next(3), want);   // whatever was sampled
    }
    EXPECT_EQ(o.forced_next(), -1);
    EXPECT_EQ(o.next(3), 3);
    EXPECT_EQ(o.next(4), 4);
    EXPECT_EQ(o.forced_next(), 5);
    EXPECT_EQ(o.next(3), 5);
    EXPECT_TRUE(o.opened());
    EXPECT_TRUE(o.changed());
}
