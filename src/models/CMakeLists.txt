# Model recipes: Qwen2/3 and Qwen3.5.
# Each file composes layer modules (src/layers/) into a complete forward pass.
# Phase 1 (PR 1.6): mechanical move of Qwen3ForwardPass and Qwen35ForwardPass
# from src/engine/ to here. Logic is unchanged.

add_library(qinf-models STATIC
    forward_pass_base.cpp
    kept_graphs.cpp       # a few finished graphs, run again by shape
    short_list_file.cpp   # the small copy of an output matrix (--short-list)
    qwen3.cpp
    qwen35.cpp
    qwen35_family.cpp
    qwen36.cpp
    qwen4.cpp
    qwen4_mtp.cpp         # Qwen4's NextN block as a drafter (IMtpHead)
    qwen4_rows.cpp        # Qwen4's slots take memory as they fill (make_room)
    gemma3.cpp
    gemma4.cpp           # tokenizer/chat surface + G4.8 stub
    gemma_embedding2.cpp # encoder: EmbeddingGemma-2 (no cache, no decode)
    muse_glimmer.cpp     # Muse Glimmer 1.5 (dense; gate on the attention output, window layers)
    model_registry.cpp
    dflash2_drafter.cpp  # DFlash2 drafter (never a target; not in the registry)
    mtp_head_drafter.cpp # guesses from a recipe's own MTP head (IMtpHead)
)

target_include_directories(qinf-models PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src
    $<TARGET_PROPERTY:ggml,INTERFACE_INCLUDE_DIRECTORIES>
)

target_link_libraries(qinf-models PUBLIC
    ggml
    sampling             # token_dist.h, top_k_by_logit (the drafters)
    qinf-engine
    qinf-layers
    qinf-state
    qinf-graph-inputs
)

set_target_properties(qinf-models PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)
