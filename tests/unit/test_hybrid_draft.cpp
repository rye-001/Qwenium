// HybridDraft without a model: which of copy, drafter and nothing a step takes.
#include <gtest/gtest.h>

#include "sampling/hybrid_draft.h"

#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using qinf::DraftContext;
using qinf::HybridDraft;
using qinf::IDraftSource;
using Source = HybridDraft::Source;

namespace {

struct FakeCopy : IDraftSource {
    ValuedDraft next;
    bool valued = true;
    std::vector<int32_t> propose(const DraftContext&) override { return {}; }
    bool values_drafts() const override { return valued; }
    ValuedDraft propose_valued(const DraftContext&) override { return next; }
    bool needs_hidden_state() const override { return false; }
};

// A table that believes the drafter's probability bucket: 0.1 ... 0.995.
qinf::DrafterAcceptTable table() {
    const float by_bucket[7] = {0.1f, 0.4f, 0.6f, 0.77f, 0.9f, 0.97f, 0.995f};
    qinf::DrafterAcceptTable t{};
    for (auto& row : t.p)
        for (int i = 0; i < 7; ++i) row[i] = by_bucket[i];
    return t;
}

struct Rig {
    FakeCopy* copy;
    int calls = 0;
    qinf::DrafterGuess guess;
    qinf::DrafterAcceptTable t = table();
    std::unique_ptr<HybridDraft> hybrid;
    const std::vector<int32_t> prompt{1, 2}, generated{3};
    const std::vector<float> hidden;

    explicit Rig(double theta = 1.3, bool shared = false) {
        auto c = std::make_unique<FakeCopy>();
        copy = c.get();
        qinf::HybridDraftConfig cfg;
        cfg.theta = theta;
        cfg.table = &t;
        cfg.shared = shared;
        hybrid = std::make_unique<HybridDraft>(
            std::move(c), [this](uint32_t, int32_t pending) { ++calls; EXPECT_EQ(pending, 3); return guess; }, cfg);
    }
    std::vector<int32_t> propose() { return hybrid->propose({prompt, generated, hidden, 0, 0, -1}); }
};

}  // namespace

TEST(HybridDraft, AGoodCopyDraftIsUsedWithoutTheDrafter) {
    Rig r;
    r.copy->next = {{10, 11, 12, 13}, {0.99, 0.98, 0.97, 0.96}};
    EXPECT_EQ(r.propose(), (std::vector<int32_t>{10, 11, 12, 13}));
    EXPECT_EQ(r.calls, 0);
    EXPECT_EQ(r.hybrid->last_source(0), Source::Copy);
}

TEST(HybridDraft, TheDrafterRunsWhenCopyHasNothingAndWins) {
    Rig r;
    r.guess = {{20, 21, 22}, {0.999f, 0.999f, 0.999f}};
    EXPECT_EQ(r.propose(), (std::vector<int32_t>{20, 21, 22}));
    EXPECT_EQ(r.calls, 1);
    EXPECT_EQ(r.hybrid->last_source(0), Source::Drafter);
}

TEST(HybridDraft, AWeakCopyDraftStillBeatsAWeakerDrafter) {
    Rig r(10.0);
    r.copy->next = {{10, 11}, {0.9, 0.8}};
    r.guess = {{20}, {0.1f}};
    EXPECT_EQ(r.propose(), (std::vector<int32_t>{10, 11}));
    EXPECT_EQ(r.hybrid->last_source(0), Source::Copy);
}

TEST(HybridDraft, NothingWhenNeitherPays) {
    Rig r;
    r.copy->next = {{10}, {0.05}};
    r.guess = {{20}, {0.1f}};
    EXPECT_TRUE(r.propose().empty());
    EXPECT_EQ(r.hybrid->last_source(0), Source::None);
}

TEST(HybridDraft, TheDraftIsCutAtItsMostValuableLength) {
    Rig r;
    r.guess = {{20, 21, 22, 23}, {0.999f, 0.1f, 0.1f, 0.1f}};
    EXPECT_EQ(r.propose(), (std::vector<int32_t>{20}));
}

TEST(HybridDraft, SeveralSlotsUseCopyAlone) {
    Rig r;
    r.copy->next = {{10}, {0.5}};
    const auto v = r.hybrid->propose_valued({r.prompt, r.generated, r.hidden, 0, 0, -1});
    EXPECT_EQ(v.tokens, (std::vector<int32_t>{10}));
    EXPECT_EQ(r.calls, 0);
}

TEST(HybridDraft, SharedTheDrafterGuessesForASlotOfSeveral) {
    Rig r(1.3, /*shared=*/true);
    const auto ask = [&] { return r.hybrid->propose_valued({r.prompt, r.generated, r.hidden, 0, 0, -1}); };
    r.guess = {{20, 21}, {0.999f, 0.6f}};
    auto v = ask();   // nothing to copy: its guesses, uncut, with their chances
    EXPECT_EQ(v.tokens, (std::vector<int32_t>{20, 21}));
    ASSERT_EQ(v.accept.size(), 2u);
    EXPECT_NEAR(v.accept[1], 0.995 * 0.6, 1e-6);
    EXPECT_EQ(r.hybrid->last_source(0), Source::Drafter);
    EXPECT_EQ(r.calls, 1);
    r.copy->next = {{10, 11, 12, 13}, {0.99, 0.98, 0.97, 0.96}};
    EXPECT_EQ(ask().tokens.front(), 10);   // a good copy: the drafter is not asked
    EXPECT_EQ(r.hybrid->last_source(0), Source::Copy);
    EXPECT_EQ(r.calls, 1);
    r.copy->next = {{10}, {0.5}};
    r.guess = {{20}, {0.1f}};
    EXPECT_EQ(ask().tokens, (std::vector<int32_t>{10}));   // asked, and worse
    EXPECT_EQ(r.calls, 2);
}

TEST(HybridDraft, ACopySourceWithoutValuesIsRefused) {
    auto c = std::make_unique<FakeCopy>();
    c->valued = false;
    const qinf::DrafterAcceptTable t = table();
    qinf::HybridDraftConfig cfg;
    cfg.table = &t;
    EXPECT_THROW(HybridDraft(std::move(c), [](uint32_t, int32_t) { return qinf::DrafterGuess{}; }, cfg),
                 std::runtime_error);
}

TEST(DrafterAcceptTable, Buckets) {
    using T = qinf::DrafterAcceptTable;
    EXPECT_EQ(T::depth_bucket(0), 0);
    EXPECT_EQ(T::depth_bucket(6), 2);
    EXPECT_EQ(T::prob_bucket(0.0), 0);
    EXPECT_EQ(T::prob_bucket(0.3), 1);
    EXPECT_EQ(T::prob_bucket(0.995), 6);
}

// ── Sampled guesses: the choice must not read a drawn token ─────────────────

namespace {

qinf::DrafterGuess drawn_guess(std::vector<int32_t> tokens, std::vector<float> probs, std::vector<float> plan) {
    qinf::DrafterGuess g;
    for (std::size_t j = 0; j < tokens.size(); ++j)
        g.spread.push_back({{tokens[j], tokens[j] + 100}, {0.5f, 0.5f}});
    g.tokens = std::move(tokens);
    g.probs = std::move(probs);
    g.plan = std::move(plan);
    return g;
}

// A Rig with sampled guesses on: `drawn` is what the drafter hands back.
struct DrawnRig {
    Rig rig;
    qinf::DrafterGuess drawn;
    int sampled_calls = 0;
    float last_temperature = -1.0f;
    explicit DrawnRig(double theta = 1.3) : rig(theta) {
        rig.hybrid->enable_sampled_guesses(
            [this](uint32_t, int32_t pending, float temperature, std::mt19937_64&) {
                ++sampled_calls;
                last_temperature = temperature;
                EXPECT_EQ(pending, 3);
                return drawn;
            }, 1);
    }
    IDraftSource::DrawnDraft propose(float temperature = 1.0f) {
        qinf::DraftContext ctx{rig.prompt, rig.generated, rig.hidden, 0, 0, -1};
        ctx.temperature = temperature;
        return rig.hybrid->propose_drawn(ctx);
    }
};

}  // namespace

TEST(HybridDrawn, LengthAndSourceReadThePlanNotTheDrawnProbabilities) {
    // Same plan, wildly different draws: the same length, the same source.
    DrawnRig a, b;
    a.drawn = drawn_guess({20, 21, 22, 23}, {0.99f, 0.99f, 0.99f, 0.99f}, {0.999f, 0.999f, 0.1f, 0.1f});
    b.drawn = drawn_guess({90, 91, 92, 93}, {0.001f, 0.001f, 0.001f, 0.001f}, {0.999f, 0.999f, 0.1f, 0.1f});
    const auto da = a.propose(), db = b.propose();
    EXPECT_EQ(da.tokens.size(), db.tokens.size());
    EXPECT_EQ(da.spread.size(), da.tokens.size());
    EXPECT_EQ(da.tokens, (std::vector<int32_t>{20, 21}));
    EXPECT_EQ(db.tokens, (std::vector<int32_t>{90, 91}));
    EXPECT_EQ(a.rig.hybrid->last_source(0), Source::Drafter);
    EXPECT_EQ(b.rig.hybrid->last_source(0), Source::Drafter);
}

TEST(HybridDrawn, ACopyDraftWinsOrLosesOnThePlanToo) {
    // The drawn token's probability is high, the plan is weak: copy wins, whatever was drawn.
    DrawnRig r(10.0);
    r.rig.copy->next = {{10, 11}, {0.9, 0.8}};
    r.drawn = drawn_guess({20}, {0.999f}, {0.1f});
    const auto d = r.propose();
    EXPECT_EQ(d.tokens, (std::vector<int32_t>{10, 11}));
    EXPECT_TRUE(d.spread.empty());   // a copy draft is a certain guess
    EXPECT_EQ(r.rig.hybrid->last_source(0), Source::Copy);
}

TEST(HybridDrawn, ACopyDraftWorthTakingNeverRunsTheDrafter) {
    DrawnRig r;
    r.rig.copy->next = {{10, 11, 12, 13}, {0.99, 0.98, 0.97, 0.96}};
    const auto d = r.propose();
    EXPECT_EQ(d.tokens.size(), 4u);
    EXPECT_TRUE(d.spread.empty());
    EXPECT_EQ(r.sampled_calls, 0);
}

TEST(HybridDrawn, TemperatureZeroAndTheOffSwitchUseTheMatchRule) {
    DrawnRig r;
    r.drawn = drawn_guess({20, 21}, {0.9f, 0.9f}, {0.999f, 0.999f});
    int plain_calls = 0;
    // Temperature 0: the plain drafter is asked, no spread comes back.
    Rig plain;
    plain.guess = {{30, 31}, {0.999f, 0.999f}};
    plain.hybrid->enable_sampled_guesses([&](uint32_t, int32_t, float, std::mt19937_64&) {
        ++plain_calls;
        return qinf::DrafterGuess{};
    }, 1);
    qinf::DraftContext ctx{plain.prompt, plain.generated, plain.hidden, 0, 0, -1};
    ctx.temperature = 0.0f;
    const auto d = plain.hybrid->propose_drawn(ctx);
    EXPECT_EQ(d.tokens, (std::vector<int32_t>{30, 31}));
    EXPECT_TRUE(d.spread.empty());
    EXPECT_EQ(plain_calls, 0);
    // Never enabled: propose_drawn is propose.
    Rig off;
    off.guess = {{30, 31}, {0.999f, 0.999f}};
    qinf::DraftContext c2{off.prompt, off.generated, off.hidden, 0, 0, -1};
    c2.temperature = 1.0f;
    EXPECT_EQ(off.hybrid->propose_drawn(c2).tokens, (std::vector<int32_t>{30, 31}));
    // propose() itself never draws.
    EXPECT_EQ(r.rig.propose().size(), 0u);
    EXPECT_EQ(r.sampled_calls, 0);
}

TEST(HybridDrawn, TheDrafterIsAskedAtTheRequestsTemperature) {
    DrawnRig r;
    r.drawn = drawn_guess({20, 21}, {0.9f, 0.9f}, {0.999f, 0.999f});
    r.propose(0.7f);
    EXPECT_EQ(r.sampled_calls, 1);
    EXPECT_FLOAT_EQ(r.last_temperature, 0.7f);
}

TEST(HybridDrawn, MismatchedSpreadOrPlanIsRefused) {
    DrawnRig r;
    r.drawn = drawn_guess({20, 21}, {0.9f, 0.9f}, {0.999f});
    EXPECT_THROW(r.propose(), std::runtime_error);
    r.drawn = drawn_guess({20, 21}, {0.9f, 0.9f}, {0.999f, 0.999f});
    r.drawn.spread.pop_back();
    EXPECT_THROW(r.propose(), std::runtime_error);
    EXPECT_THROW(Rig().hybrid->enable_sampled_guesses({}, 1), std::runtime_error);
}

TEST(HybridDrawn, TheMtpHeadConfigPaysForASharpFirstGuessAndNotAFlatOne) {
    const qinf::HybridDraftConfig cfg = qinf::HybridDraftConfig::for_mtp_head(false);
    EXPECT_DOUBLE_EQ(cfg.theta, 1.3);
    EXPECT_LE(cfg.drafter_cost, 0.2);
    ASSERT_EQ(cfg.table, &qinf::kQwen4MtpAccept);
    for (float plan : {0.999f, 0.1f}) {
        auto c = std::make_unique<FakeCopy>();
        HybridDraft h(std::move(c), [&](uint32_t, int32_t) {
            return qinf::DrafterGuess{{20}, {plan}};
        }, cfg);
        const std::vector<int32_t> prompt{1, 2}, generated{3};
        const std::vector<float> hidden;
        const auto got = h.propose({prompt, generated, hidden, 0, 0, -1});
        EXPECT_EQ(got.size(), plan > 0.9f ? 1u : 0u);
    }
}

TEST(HybridDrawn, EachSlotDrawsFromItsOwnSeededGenerator) {
    // The drafter gets the slot's generator: the same seed repeats the draws,
    // another seed does not, and one slot's draws leave the other's alone.
    auto draws_of = [](uint64_t seed0, uint64_t seed1, int rounds) {
        std::vector<std::vector<uint64_t>> got(2);
        auto c = std::make_unique<FakeCopy>();
        qinf::HybridDraftConfig cfg;
        cfg.table = &qinf::kQwen4MtpAccept;
        cfg.theta = 1e9;   // never take copy as it is
        HybridDraft h(std::move(c), [](uint32_t, int32_t) { return qinf::DrafterGuess{}; }, cfg);
        h.enable_sampled_guesses([&](uint32_t slot, int32_t, float, std::mt19937_64& rng) {
            got[slot].push_back(rng());
            return qinf::DrafterGuess{};
        }, 99);
        h.seed_slot(0, seed0);
        h.seed_slot(1, seed1);
        const std::vector<int32_t> prompt{1}, generated{3};
        const std::vector<float> hidden;
        for (int i = 0; i < rounds; ++i)
            for (uint32_t slot : {0u, 1u}) {
                qinf::DraftContext ctx{prompt, generated, hidden, slot, 0, -1};
                ctx.temperature = 1.0f;
                h.propose_drawn(ctx);
            }
        return got;
    };
    const auto a = draws_of(5, 6, 4), b = draws_of(5, 6, 4), c = draws_of(7, 6, 4);
    EXPECT_EQ(a, b);
    EXPECT_NE(a[0], c[0]);
    EXPECT_EQ(a[1], c[1]);   // slot 1 kept its seed
}

// ── Second options ───────────────────────────────────────────────────────────
namespace {

// Two places, two candidates: 40 or 41, then 50 or 51; the drafter is unsure at the first place.
qinf::GuessLattice two_places() {
    return {2, {40, 41, 50, 51}, {0.2f, 0.0f, 0.0f, 0.0f, /* second place behind 40 */ 3.0f, 0.0f, /* behind 41 */ 0.0f, 3.0f}};
}
qinf::OptionOdds believed() {
    const float mid[11] = {0.01f, 0.03f, 0.07f, 0.15f, 0.25f, 0.4f, 0.6f, 0.77f, 0.9f, 0.97f, 0.995f};
    qinf::OptionOdds o{};
    for (auto& place : o.p)
        for (auto& rank : place)
            for (int b = 0; b < 11; ++b) rank[b] = mid[b];
    return o;
}

struct TreeRig {
    FakeCopy* copy = nullptr;
    qinf::DrafterAcceptTable t = table();
    qinf::OptionOdds odds = believed();
    std::unique_ptr<HybridDraft> hybrid;
    const std::vector<int32_t> prompt{1, 2}, generated{3};
    const std::vector<float> hidden;
    explicit TreeRig(bool with_odds = true) {
        auto c = std::make_unique<FakeCopy>();
        copy = c.get();
        qinf::HybridDraftConfig cfg;
        cfg.table = &t;
        cfg.shared = true;
        cfg.options = with_odds ? &odds : nullptr;
        hybrid = std::make_unique<HybridDraft>(std::move(c), [](uint32_t, int32_t) {
            qinf::DrafterGuess g{{40, 50}, {0.55f, 0.95f}, {}, {}};
            g.lattice = two_places();
            return g;
        }, cfg);
    }
    DraftContext ctx(bool options) const {
        DraftContext c{prompt, generated, hidden, 0, 0, -1};
        c.options = options;
        return c;
    }
};

}  // namespace

TEST(HybridTree, AnUnsurePlaceGetsBothWordsWhereThePassCanCheckThem) {
    TreeRig r;
    const auto d = r.hybrid->propose_drawn(r.ctx(true));
    EXPECT_EQ(d.tokens, (std::vector<int32_t>{40, 50, 41, 51}));
    EXPECT_EQ(d.parent, (std::vector<int32_t>{-1, 0, -1, 2}));
    EXPECT_TRUE(d.spread.empty());
    EXPECT_EQ(r.hybrid->last_source(0), Source::Drafter);
}

TEST(HybridTree, ARowWhereItCannotOrWithoutOdds) {
    TreeRig r, none(false);
    EXPECT_EQ(r.hybrid->propose(r.ctx(true)), (std::vector<int32_t>{40, 50})) << "asked for a row";
    EXPECT_TRUE(r.hybrid->propose_drawn(r.ctx(false)).parent.empty());
    EXPECT_TRUE(none.hybrid->propose_drawn(none.ctx(true)).parent.empty());
    EXPECT_TRUE(none.hybrid->propose_valued(none.ctx(true)).parent.empty());
}

TEST(HybridTree, OneSlotOfSeveralGetsThemTooWithTheirChances) {
    TreeRig r;
    const auto d = r.hybrid->propose_valued(r.ctx(true));
    EXPECT_EQ(d.parent, (std::vector<int32_t>{-1, 0, -1, 2, 0, 2}));
    ASSERT_EQ(d.accept.size(), 6u);
    for (size_t j = 1; j < d.accept.size(); ++j) EXPECT_LE(d.accept[j], d.accept[j - 1]);
}

TEST(HybridTree, AGoodCopyDraftStaysARow) {
    TreeRig r;
    r.copy->next = {{7, 8, 9, 10}, {0.99, 0.98, 0.97, 0.96}};
    const auto d = r.hybrid->propose_drawn(r.ctx(true));
    EXPECT_EQ(d.tokens, (std::vector<int32_t>{7, 8, 9, 10}));
    EXPECT_TRUE(d.parent.empty());
    EXPECT_EQ(r.hybrid->last_source(0), Source::Copy);
}
