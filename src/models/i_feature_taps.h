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
// LayerInput of layer L is the residual stream entering L, one row per token;
// AttnInput is the normed input of its attention sublayer. Qwen4 offers
// AttnInput (its HcMix.mixed), Muse Glimmer LayerInput; on paper a Gemma 4
// recipe could give either the same way.

#include "../state/feature_ring.h"

#include <cstdint>
#include <stdexcept>
#include <string>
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

protected:
    // A prompt pass that stops after `last_layer` (ForwardPassBase::set_truncate_after_layer; -1 =
    // it does not) would leave the ring rows of the later tapped layers unwritten and still count
    // them as written. tap_of_layer[il] >= 0: layer il is tapped.
    static void require_cut_reaches_taps(const char* recipe, int last_layer, const std::vector<int32_t>& tap_of_layer) {
        if (last_layer < 0) return;
        for (size_t il = tap_of_layer.size(); il-- > static_cast<size_t>(last_layer) + 1;)
            if (tap_of_layer[il] >= 0)
                throw std::runtime_error(std::string(recipe) + " prefill: slot 'truncate_after_layer': expected -1 or at least " +
                                         std::to_string(il) + " (the last layer the drafter's feature taps read), actual " +
                                         std::to_string(last_layer));
    }
};
