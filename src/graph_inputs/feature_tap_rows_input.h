#pragma once
// feature_tap_rows_input.h — typed graph input: where each row of a step goes in
// the feature ring.
//
// Responsibility: fill the I64 "feature_tap_rows" tensor consumed by the
//   ggml_set_rows write of the tapped layers: column = slot·ring_rows +
//   kv_row % ring_rows. A step with slots and positions (decode, batched
//   verify) takes the KV row of each (StepContext::row_kv); a prefill step takes the
//   slot and first row given at construction. A value, so a persistent decode
//   graph is refilled each step.
//   A pass wider than the ring writes only its last ring_rows rows.
// Unit test: tests/unit/test_feature_tap_rows_input.cpp

#include "graph_input.h"

#include <cstdint>
#include <vector>

class FeatureTapRowsInput : public GraphInput {
public:
    // `name`: the graph tensor this fills. A second ring (the MTP head's
    // residuals) takes its own name so both can live in one graph.
    FeatureTapRowsInput(uint32_t ring_rows, uint32_t prefill_slot, uint32_t prefill_first_row,
                        const char* name = slot_)
        : ring_rows_(ring_rows), slot_id_(prefill_slot), row0_(prefill_first_row), name_(name) {}

    void set_input(const StepContext& step) override;
    const char* slot_name() const override { return name_; }

    // The columns for `step` (the last ring_rows of them). Public for the test.
    std::vector<int64_t> columns(const StepContext& step) const;

    static constexpr const char* slot_ = "feature_tap_rows";

private:
    uint32_t ring_rows_, slot_id_, row0_;
    const char* name_;
};
