#pragma once
// expert_stop_rule.h — spin or sleep while the CPU waits for the GPU at an expert stop.
//
// Responsibility: decide, from how often the recent stops had a cache miss, how the service thread of
//   the Metal node hook (ExpertStore, patch 0009) should wait for the GPU's signal. Pure; no ggml.
//   The choice is timing only: it never changes a result.
//
// Why there is a choice (M5 Pro 48 GB, Qwen4 IQ4_XS, 40 layers, persistent decode graph, real reads;
//   ~/qwenium-traces/expert-streaming-data/stage5/). Spinning on the event sees the signal fastest (a
//   stop costs ~100 us when the CPU has no work) but the core is then busy and the GPU resumes ~500 us
//   late after a stop that had to read; sleeping costs ~157 us a stop and has no such penalty.
//   Live decode tok/s at 51 / 102 / 128 / 170 / 218 of 256 experts cached:
//        plain stop        19.3  26.4  29.5  33.1  37.6
//        signal, sleep     20.4  28.1  31.7  35.9  40.7
//        signal, spin      15.2  25.0  30.9  38.3  44.2
//   share of stops with at least one miss:  88 / 57 / 42 / 25 / 7 %
//   Spin wins where fewer than about 1/3 of the stops miss (25 %: +7 % over sleep; 42 %: -3 %).
//
// Unit test: tests/unit/test_expert_stop_rule.cpp

namespace qinf::engine {

class ExpertStopRule {
public:
    // Spin while the average share of stops with a miss is below this. Between the 25 % where spin
    // won and the 42 % where sleep won (table above).
    static constexpr double kSpinBelowMissShare = 1.0 / 3.0;
    // Weight of the newest stop in the average: a window of about 32 stops, one pass of a 40-layer
    // model, so a change of load shows within a step or two.
    static constexpr double kWeight = 1.0 / 32.0;

    // Starts as "every stop missed": sleep, until the stops show that misses are rare.
    ExpertStopRule() = default;

    // One stop of the cache path: did it read at least one expert?
    void observe(bool had_miss) { share_ += kWeight * ((had_miss ? 1.0 : 0.0) - share_); }

    // Spin for the next stop?
    bool spin() const { return share_ < kSpinBelowMissShare; }

    // The average (for tests and the log).
    double miss_share() const { return share_; }

private:
    double share_ = 1.0;
};

}  // namespace qinf::engine
