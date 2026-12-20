// FeatureTapRowsInput: slot·rows + position % rows, per row of the step.
#include <gtest/gtest.h>

#include "graph_inputs/feature_tap_rows_input.h"

#include <stdexcept>

TEST(FeatureTapRowsInput, APrefillStepUsesTheSlotAndFirstRowGiven) {
    FeatureTapRowsInput in(8, /*slot=*/1, /*first_row=*/6);
    const std::vector<int32_t> tokens{1, 2, 3};
    StepContext step;
    step.tokens = &tokens;
    EXPECT_EQ(in.columns(step), (std::vector<int64_t>{14, 15, 8}));
}

TEST(FeatureTapRowsInput, ADecodeStepTakesSlotAndPositionPerRow) {
    FeatureTapRowsInput in(8, 0, 0);
    const std::vector<int32_t> tokens{1, 2};
    const std::vector<uint32_t> slots{0, 2};
    const std::vector<int32_t> positions{9, 3};
    StepContext step;
    step.tokens = &tokens;
    step.slots = &slots;
    step.positions = &positions;
    EXPECT_EQ(in.columns(step), (std::vector<int64_t>{1, 19}));
}

TEST(FeatureTapRowsInput, AStepWiderThanTheRingKeepsTheLastRows) {
    FeatureTapRowsInput in(2, 0, 0);
    const std::vector<int32_t> tokens{1, 2, 3};
    StepContext step;
    step.tokens = &tokens;
    EXPECT_EQ(in.columns(step), (std::vector<int64_t>{1, 0}));
}

TEST(FeatureTapRowsInput, MismatchedSlotsAreRefused) {
    FeatureTapRowsInput in(8, 0, 0);
    const std::vector<int32_t> tokens{1, 2};
    const std::vector<uint32_t> slots{0};
    const std::vector<int32_t> positions{0, 1};
    StepContext step;
    step.tokens = &tokens;
    step.slots = &slots;
    step.positions = &positions;
    EXPECT_THROW(in.columns(step), std::runtime_error);
}

TEST(FeatureTapRowsInput, ASecondRingHasItsOwnGraphSlot) {
    FeatureTapRowsInput a(8, 0, 0);
    FeatureTapRowsInput b(8, 0, 0, "mtp_ring_rows");
    EXPECT_STREQ(a.slot_name(), "feature_tap_rows");
    EXPECT_STREQ(b.slot_name(), "mtp_ring_rows");
}
