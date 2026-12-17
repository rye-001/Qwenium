// HybridDraft without a model: which of copy, drafter and nothing a step takes.
#include <gtest/gtest.h>

#include "sampling/hybrid_draft.h"

#include <memory>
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

    explicit Rig(double theta = 1.3) {
        auto c = std::make_unique<FakeCopy>();
        copy = c.get();
        qinf::HybridDraftConfig cfg;
        cfg.theta = theta;
        cfg.table = &t;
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
