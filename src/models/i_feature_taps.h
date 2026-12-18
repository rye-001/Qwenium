#pragma once
// i_feature_taps.h — the capability a recipe offers to expose hidden features
// of chosen layers to a drafter (DFlash2). Sits next to i_mtp_draftable.h.
//
// The consumer asks for a tap kind and a layer list; the recipe answers
// supported, or refuses by name. Off by default: a recipe that was not asked
// builds exactly the graph it built before. Once on, every pass (prefill
// chunk, head-less chunk, decode, persistent decode, verify, verify_batch)
// writes its rows into the recipe's FeatureRing; nothing is read back.
//
// Cross-family check (on paper, not implemented): for a Gemma 4 recipe,
// LayerInput of layer L is its residual stream entering L, one row per token,
// written the same way; AttnInput is the normed input of its attention
// sublayer. Qwen4 offers AttnInput only (its HcMix.mixed).

#include "../state/feature_ring.h"

#include <cstdint>
#include <vector>

enum class FeatureTapKind { LayerInput, AttnInput };

class IFeatureTaps {
public:
    virtual ~IFeatureTaps() = default;

    virtual bool supports_feature_tap(FeatureTapKind kind) const = 0;

    // Turn the taps on: ring ring_rows deep, one tensor per layer in the order
    // of `layers`. Fails loud on an unsupported kind or layer. Once, before any
    // pass.
    virtual void enable_feature_taps(FeatureTapKind kind, const std::vector<uint32_t>& layers,
                                     uint32_t ring_rows) = 0;

    // nullptr when off.
    virtual FeatureRing* feature_ring() = 0;
};
