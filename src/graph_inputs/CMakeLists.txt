# Typed graph inputs: self-describing contracts over graph slots.
# See docs/plan-typed-graph-inputs.md. Phase 1 — extraction only.

add_library(qinf-graph-inputs STATIC
    graph_input.cpp
    tokens_input.cpp
    positions_input.cpp
    mrope_positions_input.cpp
    attn_mask_input.cpp
    bidirectional_mask_input.cpp
    gather_indices_input.cpp
    kv_write_indices_input.cpp
    sparse_head_input.cpp
    output_ids_input.cpp
    image_embeddings_input.cpp
    image_embedding_section.cpp
    routing_replay_input.cpp
    ngram_rows_input.cpp
    ngram_row_prefetch.cpp
    qsa_plan_input.cpp
    feature_tap_rows_input.cpp
    replay_rows_input.cpp
)

target_include_directories(qinf-graph-inputs PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/src
    $<TARGET_PROPERTY:ggml,INTERFACE_INCLUDE_DIRECTORIES>
)

target_link_libraries(qinf-graph-inputs PUBLIC ggml qinf-session)

set_target_properties(qinf-graph-inputs PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)
