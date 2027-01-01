# tests/CMakeLists.txt
include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
)
FetchContent_MakeAvailable(googletest)

# Define the unit test executable
add_executable(unit-tests
    unit/test_tokenizer.cpp
    unit/test_vocab_file_loading.cpp
    unit/test_qwen35_metadata.cpp
    unit/test_qwen35_tensor_loading.cpp
    unit/test_model.cpp
    unit/test_qwen35_tokenizer.cpp
    unit/test_qwen35_hybrid_cache.cpp
    unit/test_qwen35_forward_attn.cpp
    unit/test_qwen35_generation.cpp
    unit/test_graph_input.cpp
    unit/test_tokens_input.cpp
    unit/test_positions_input.cpp
    unit/test_mrope_positions_input.cpp
    unit/test_mrope_image_positions.cpp
    unit/test_gather_indices_input.cpp
    unit/test_sparse_head_input.cpp
    unit/test_routing_trace.cpp
    unit/test_routing_replay_input.cpp
)

# Absolute path to the repo's model directory, so model-file tests can find a
# default checkout-local model instead of a relative path that never resolves
# from ctest's working directory. Env vars (QWEN3_MODEL_PATH, ...) still win.
target_compile_definitions(unit-tests PRIVATE
    QINF_MODELS_DIR="${PROJECT_SOURCE_DIR}/models")

# Link libraries for unit tests
target_link_libraries(unit-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-graph-inputs
    qinf-engine
    sampling
    ggml
)

# Discover and add unit tests to CTest
include(GoogleTest)
gtest_discover_tests(unit-tests)

# AttnMaskInput — dedicated gtest executable using gtest_main, so the
# causal / sliding-window / image-span-bidi (Phase 4) mask gate actually runs.
add_executable(attn-mask-input-tests
    unit/test_attn_mask_input.cpp
)
target_link_libraries(attn-mask-input-tests PRIVATE
    GTest::gtest_main
    qinf-graph-inputs
    ggml
)
target_compile_features(attn-mask-input-tests PRIVATE cxx_std_17)
gtest_discover_tests(attn-mask-input-tests)

add_executable(bidirectional-mask-input-tests
    unit/test_bidirectional_mask_input.cpp
)
target_link_libraries(bidirectional-mask-input-tests PRIVATE
    GTest::gtest_main
    qinf-graph-inputs
    ggml
)
target_compile_features(bidirectional-mask-input-tests PRIVATE cxx_std_17)
gtest_discover_tests(bidirectional-mask-input-tests)

# GrammarVocab — standalone non-GTest harness. test_grammar_vocab.cpp defines
# its own int main() (g_pass/g_fail counters, no RUN_ALL_TESTS). It lived in the
# unit-tests aggregate, where its main() hijacked the linker and silently
# suppressed every gtest TEST() in the other unit-tests sources (and broke
# gtest_discover_tests). Kept as its own executable so both run independently.
add_executable(grammar-vocab-tests
    unit/test_grammar_vocab.cpp
)
target_link_libraries(grammar-vocab-tests PRIVATE
    sampling
)
target_compile_features(grammar-vocab-tests PRIVATE cxx_std_17)
add_test(NAME grammar-vocab-tests COMMAND grammar-vocab-tests)

# Speculative decoding — standalone non-GTest harness (its own int main()).
# prompt_lookup.h / speculative.h are header-only under src/sampling, reachable
# via the sampling target's PUBLIC include dir.
add_executable(speculative-tests
    unit/test_speculative.cpp
)
target_link_libraries(speculative-tests PRIVATE
    sampling
)
target_compile_features(speculative-tests PRIVATE cxx_std_17)
add_test(NAME speculative-tests COMMAND speculative-tests)

# Draft-source seam (Phase 1 of the MTP plan). Header-only under src/sampling,
# same standalone-harness style as speculative-tests.
add_executable(draft-source-tests
    unit/test_draft_source.cpp
)
target_link_libraries(draft-source-tests PRIVATE
    sampling
)
target_compile_features(draft-source-tests PRIVATE cxx_std_17)
add_test(NAME draft-source-tests COMMAND draft-source-tests)

# SuffixDecoding — the third draft source (session-scoped, adaptive-length
# lookup). Header+impl under src/sampling, same standalone-harness style as
# speculative-tests / draft-source-tests. Model-free: pure token-vector tests.
add_executable(suffix-decoding-tests
    unit/test_suffix_decoding.cpp
)
target_link_libraries(suffix-decoding-tests PRIVATE
    sampling
)
target_compile_features(suffix-decoding-tests PRIVATE cxx_std_17)
add_test(NAME suffix-decoding-tests COMMAND suffix-decoding-tests)

# SuffixPathDraft — Qwen4's copy drafter. Model-free: pure token-vector tests.
add_executable(suffix-path-draft-tests
    unit/test_suffix_path_draft.cpp
)
target_link_libraries(suffix-path-draft-tests PRIVATE
    GTest::gtest_main
    sampling
)
target_compile_features(suffix-path-draft-tests PRIVATE cxx_std_17)
gtest_discover_tests(suffix-path-draft-tests)

# Draft length by expected value and the region tracker (sampling/draft_value.h).
add_executable(draft-value-tests
    unit/test_draft_value.cpp
)
target_link_libraries(draft-value-tests PRIVATE
    GTest::gtest_main
    sampling
)
target_compile_features(draft-value-tests PRIVATE cxx_std_17)
gtest_discover_tests(draft-value-tests)

add_executable(draft-config-tests
    unit/test_draft_config.cpp
)
target_link_libraries(draft-config-tests PRIVATE
    GTest::gtest_main
    sampling
)
target_compile_features(draft-config-tests PRIVATE cxx_std_17)
gtest_discover_tests(draft-config-tests)

# Sampler semantics, co-located with src/sampling/sampling.cpp. Pins "greedy
# means argmax" -- see the comment at the top of the test file.
add_executable(sampling-tests
    unit/test_sampling.cpp
)
target_link_libraries(sampling-tests PRIVATE
    GTest::gtest_main
    sampling
)
target_compile_features(sampling-tests PRIVATE cxx_std_17)
gtest_discover_tests(sampling-tests)

# Request > GGUF-recommended > built-in sampling fallback. Pure (no model).
add_executable(sampling-defaults-tests
    unit/test_sampling_defaults.cpp
)
target_link_libraries(sampling-defaults-tests PRIVATE
    GTest::gtest_main
    sampling
)
target_compile_features(sampling-defaults-tests PRIVATE cxx_std_17)
gtest_discover_tests(sampling-defaults-tests)

# Define the integration test executable
add_executable(integration-tests
    integration/test_e2e_generation.cpp
)

# Link libraries for integration tests
target_link_libraries(integration-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    sampling
    ggml
)

# Discover and add integration tests to CTest
gtest_discover_tests(integration-tests)

# Byte-identical differential harness (compile-identical on main + branch).
add_executable(logits-dump
    diff/logits_dump.cpp
)
target_link_libraries(logits-dump PRIVATE
    qinf-orchestration
    qinf-models
    qinf-engine
    sampling
    ggml
)

# Teacher-forced logits of a text at every position (two builds that are not
# bit-identical are compared on top-1 agreement and KL; see the file header).
add_executable(tf-logits-dump
    diff/tf_logits_dump.cpp
)
target_link_libraries(tf-logits-dump PRIVATE
    qinf-orchestration
    qinf-models
    qinf-engine
    ggml
)

# The small copy of an output matrix for qwenium-server --short-list, made once per model file from example texts.
if(APPLE)
    add_executable(make-short-list
        ${PROJECT_SOURCE_DIR}/scripts/make_short_list.cpp
    )
    target_link_libraries(make-short-list PRIVATE
        qinf-orchestration
        qinf-models
        qinf-loader
        qinf-engine
        ggml
        "-framework Accelerate"
    )
endif()

# What checking guesses costs on a setup, for qwenium-server --tune guess-profile.
add_executable(make-guess-profile
    ${PROJECT_SOURCE_DIR}/scripts/make_guess_profile.cpp
)
target_link_libraries(make-guess-profile PRIVATE
    qinf-server
    qinf-orchestration
    qinf-models
    qinf-loader
    qinf-engine
    qinf-state
    sampling
    ggml
)

# Define the standalone order management test (Non-GTest)
add_executable(order-mngmt-test
    integration/test_order_management_generation.cpp
)

# Link libraries
target_link_libraries(order-mngmt-test PRIVATE
    qinf-models
    qinf-engine
    sampling
    ggml
)

# Define the standalone order management test (Non-GTest)
add_executable(parallel-order-mngmt-test
    integration/test_parallel_order_management.cpp
)

# Link libraries
target_link_libraries(parallel-order-mngmt-test PRIVATE
    qinf-models
    qinf-engine
    sampling
    ggml
)

# TokenTrie unit tests (GTest, no model needed)
add_executable(token-trie-tests
    unit/test_token_trie.cpp
)

target_link_libraries(token-trie-tests PRIVATE
    GTest::gtest_main
    sampling
)

gtest_discover_tests(token-trie-tests)

# DecodePlan truth-table tests (GTest, no model needed). Enumerates the
# resolver's input combinations and asserts the resolved plan — the
# "first-class" half of the consolidation. Drops the self-tautology
# rejections from the resolver and re-asserts them here on resolved values.
add_executable(decode-plan-tests
    unit/test_decode_plan.cpp
)

target_link_libraries(decode-plan-tests PRIVATE
    qinf-orchestration
    GTest::gtest_main
    qinf-models
)

target_compile_features(decode-plan-tests PRIVATE cxx_std_17)
gtest_discover_tests(decode-plan-tests)

# Parallel grammar test (Non-GTest)
add_executable(parallel-grammar-test
    integration/test_parallel_grammar.cpp
)

target_link_libraries(parallel-grammar-test PRIVATE
    qinf-models
    qinf-engine
    sampling
    ggml
)

# POST /v1/embeddings (src/server/embedding_service.cpp compiled directly, as
# the server executable does). Handler contract always; the loaded model end to
# end with EMBEDDINGGEMMA2_MODEL_PATH.
add_executable(embedding-service-tests
    unit/test_embedding_service.cpp
    ${PROJECT_SOURCE_DIR}/src/server/embedding_service.cpp
)
target_include_directories(embedding-service-tests PRIVATE ${PROJECT_SOURCE_DIR}/src/server)
target_compile_definitions(embedding-service-tests PRIVATE
    QINF_TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")
target_link_libraries(embedding-service-tests PRIVATE
    GTest::gtest_main nlohmann_json::nlohmann_json httplib::httplib
    qinf-orchestration qinf-models qinf-engine qinf-server qinf-vision qinf-image ggml)
target_compile_features(embedding-service-tests PRIVATE cxx_std_17)
gtest_discover_tests(embedding-service-tests)

# HTTP Server Integration Test (GTest)
add_executable(http-server-test
    integration/test_http_server.cpp
    unit/test_chat_request.cpp
)

target_link_libraries(http-server-test PRIVATE
    qinf-routes
    inference_server
    httplib::httplib
    nlohmann_json::nlohmann_json
    GTest::gtest
    GTest::gtest_main
    Threads::Threads
)

target_compile_features(http-server-test PRIVATE cxx_std_17)
gtest_discover_tests(http-server-test)

# Chat-endpoint image-input parsing gate (server image_url data URIs). No model
# file / encoder — pure request parsing + fail-loud guards. Compiles the server
# parse module directly (header-only consumers + nlohmann json).
add_executable(image-data-uri-tests
    unit/test_image_data_uri.cpp
)
target_link_libraries(image-data-uri-tests PRIVATE
    qinf-server
    GTest::gtest_main
    nlohmann_json::nlohmann_json
)
target_compile_features(image-data-uri-tests PRIVATE cxx_std_17)
gtest_discover_tests(image-data-uri-tests)

# Tool requests rendered in each measured template's own format, byte for byte
# against the captured HF / llama.cpp renderings (docs/plan-tool-calling.md G1).
add_executable(tool-format-tests
    unit/test_tool_format.cpp
)
target_compile_definitions(tool-format-tests PRIVATE
    QINF_TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")
target_link_libraries(tool-format-tests PRIVATE qinf-loader sampling GTest::gtest_main)
target_compile_features(tool-format-tests PRIVATE cxx_std_17)
gtest_discover_tests(tool-format-tests)

# A tool reply streamed (server/tool_stream) equals the non-streamed parse on
# every measured template (docs/plan-streamed-tool-calls.md G1).
add_executable(tool-stream-tests
    unit/test_tool_stream.cpp
)
target_compile_definitions(tool-stream-tests PRIVATE
    QINF_TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")
target_link_libraries(tool-stream-tests PRIVATE qinf-server GTest::gtest_main)
target_compile_features(tool-stream-tests PRIVATE cxx_std_17)
gtest_discover_tests(tool-stream-tests)

# qwenium-server's flag table (server/server_options.h). No model.
# The file of --tune guess-profile (server/guess_profile).
add_executable(guess-profile-tests
    unit/test_guess_profile.cpp
)
target_link_libraries(guess-profile-tests PRIVATE qinf-server sampling GTest::gtest_main)
target_compile_features(guess-profile-tests PRIVATE cxx_std_17)
gtest_discover_tests(guess-profile-tests)

add_executable(server-options-tests
    unit/test_server_options.cpp
)
target_link_libraries(server-options-tests PRIVATE qinf-server-options GTest::gtest_main)
target_compile_features(server-options-tests PRIVATE cxx_std_17)
gtest_discover_tests(server-options-tests)

# How an ended reply reaches the client (server/reply_end.h): the
# /v1/completions stream's finish_reason, the cut-off note.
add_executable(reply-end-tests
    unit/test_reply_end.cpp
)
target_link_libraries(reply-end-tests PRIVATE qinf-server GTest::gtest_main)
target_compile_features(reply-end-tests PRIVATE cxx_std_17)
gtest_discover_tests(reply-end-tests)

# The stream heartbeat (server/stream_heartbeat.h), including a client that
# disconnects from a real socket.
add_executable(stream-heartbeat-tests
    unit/test_stream_heartbeat.cpp
)
target_link_libraries(stream-heartbeat-tests PRIVATE
    qinf-server
    inference_server
    httplib::httplib
    GTest::gtest_main
    Threads::Threads
)
target_compile_features(stream-heartbeat-tests PRIVATE cxx_std_17)
gtest_discover_tests(stream-heartbeat-tests)

# /health once the server cannot answer (server/health.h), over a real socket.
add_executable(health-tests
    unit/test_health.cpp
)
target_include_directories(health-tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(health-tests PRIVATE
    httplib::httplib
    nlohmann_json::nlohmann_json
    inference_server
    GTest::gtest_main
    Threads::Threads
)
target_compile_features(health-tests PRIVATE cxx_std_17)
gtest_discover_tests(health-tests)

# --host values and the busy-port check (server/listen_address.h), real sockets.
add_executable(listen-address-tests
    unit/test_listen_address.cpp
)
target_include_directories(listen-address-tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(listen-address-tests PRIVATE GTest::gtest_main Threads::Threads)
target_compile_features(listen-address-tests PRIVATE cxx_std_17)
gtest_discover_tests(listen-address-tests)

# Chat-request tool fields refused by name (docs/plan-tool-calling.md P0).
add_executable(tool-request-tests
    unit/test_tool_request.cpp
)
target_link_libraries(tool-request-tests PRIVATE
    qinf-server
    GTest::gtest_main
    nlohmann_json::nlohmann_json
)
target_compile_features(tool-request-tests PRIVATE cxx_std_17)
gtest_discover_tests(tool-request-tests)

# ServerVision's accessors (prepare_image, encoder, marker ids, projector_tag,
# projection_dim) on one (model, mmproj) pair per projector family; each leg
# self-skips without its files. server_vision.cpp is in no library (only the
# server executable compiles it), so it is compiled here directly.
add_executable(server-vision-tests
    unit/test_server_vision.cpp
    ${PROJECT_SOURCE_DIR}/src/server/server_vision.cpp
)
target_compile_definitions(server-vision-tests PRIVATE
    QINF_TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")
target_include_directories(server-vision-tests PRIVATE ${PROJECT_SOURCE_DIR}/src/server)
target_link_libraries(server-vision-tests PRIVATE
    GTest::gtest_main
    inference_server
    qinf-snapshot
    qinf-orchestration
    qinf-image
    qinf-vision
    qinf-models
    qinf-loader
    qinf-engine
    qinf-state
    sampling
    ggml
)
target_compile_features(server-vision-tests PRIVATE cxx_std_17)
gtest_discover_tests(server-vision-tests)

# Session snapshot seams (Phase 0). Model-free — links only qinf-session.
add_executable(session-tests
    unit/test_session_manifest.cpp
    unit/test_conv_store.cpp
)
target_include_directories(session-tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(session-tests PRIVATE
    GTest::gtest_main
    qinf-session
)
target_compile_features(session-tests PRIVATE cxx_std_17)
gtest_discover_tests(session-tests)

# L1 control-state sections (Phase 1a). Model-free — links sampling + qinf-state
# (both pull qinf-session). Proves RNG/grammar/token sections round-trip bitwise.
add_executable(l1-section-tests
    unit/test_l1_sections.cpp
)
target_link_libraries(l1-section-tests PRIVATE
    GTest::gtest_main
    sampling
    qinf-state
)
target_compile_features(l1-section-tests PRIVATE cxx_std_17)
gtest_discover_tests(l1-section-tests)

# Image-embedding V1 sections + persistent store (vision). Model-free — links
# core (pulls qinf-graph-inputs + qinf-session). Byte round-trip + store
# hit/miss/version-gating semantics.
add_executable(image-embedding-section-tests
    unit/test_image_embedding_section.cpp
)
target_link_libraries(image-embedding-section-tests PRIVATE
    GTest::gtest_main
    qinf-engine
)
target_compile_features(image-embedding-section-tests PRIVATE cxx_std_17)
gtest_discover_tests(image-embedding-section-tests)

# Inference server warm chat-prefix routing (--chat-prefix-cache). Model-free —
# The scheduler drives a fake engine here, so this links only
# gtest. Pins warm_prefix_pick: strict-prefix-append, longest-match, free-slot
# eligibility. The model-on-Metal transparency gate is server_chat_cache_smoke.sh.
add_executable(inference-server-tests
    unit/test_inference_server.cpp
    unit/test_slot_choice.cpp
    unit/test_request_trace.cpp
)
target_link_libraries(inference-server-tests PRIVATE
    GTest::gtest_main
    inference_server
)
target_include_directories(inference-server-tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(inference-server-tests PRIVATE cxx_std_17)
gtest_discover_tests(inference-server-tests)

# Per-slot recurrent-checkpoint set (--slot-checkpoints): placement, cap,
# eviction, deepest-at-or-below, legacy pair. Pure and model-free.
add_executable(slot-checkpoints-tests
    unit/test_slot_checkpoints.cpp
)
target_link_libraries(slot-checkpoints-tests PRIVATE
    GTest::gtest_main
)
target_compile_features(slot-checkpoints-tests PRIVATE cxx_std_17)
gtest_discover_tests(slot-checkpoints-tests)

# The engine-call list of one text prefill (interleaved prefill): must equal the
# monolithic path's calls and chunk offsets. Pure and model-free.
add_executable(prefill-plan-tests
    unit/test_prefill_plan.cpp
)
target_link_libraries(prefill-plan-tests PRIVATE
    GTest::gtest_main
)
target_compile_features(prefill-plan-tests PRIVATE cxx_std_17)
gtest_discover_tests(prefill-plan-tests)

# --fast-compaction: recognising a client's compaction request, matching it to
# the slot that holds its history, the appended turn. Pure and model-free.
add_executable(fast-compaction-tests
    unit/test_fast_compaction.cpp
)
target_link_libraries(fast-compaction-tests PRIVATE
    GTest::gtest_main
)
target_compile_features(fast-compaction-tests PRIVATE cxx_std_17)
gtest_discover_tests(fast-compaction-tests)

# --draft-sampling sampled next to the snapshot opener (server/sampled_verify.h). Model-free.
add_executable(sampled-verify-tests unit/test_sampled_verify.cpp)
target_link_libraries(sampled-verify-tests PRIVATE GTest::gtest_main sampling)
target_include_directories(sampled-verify-tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(sampled-verify-tests PRIVATE cxx_std_17)
gtest_discover_tests(sampled-verify-tests)

# Prefix library (Phase 4 L2 service surface). Model-free — links core (pulls
# qinf-session for CompatHeader + snapshot_io). Key stability, hit/miss, the
# fail-loud header refusal (the Phase 4 non-negotiable), eviction, atomic store.
add_executable(prefix-library-tests
    unit/test_prefix_library.cpp
)
target_link_libraries(prefix-library-tests PRIVATE
    GTest::gtest_main
    qinf-engine
)
target_compile_features(prefix-library-tests PRIVATE cxx_std_17)
gtest_discover_tests(prefix-library-tests)

# L1 session round-trip (Phase 1b). Model-based standalone harness (takes a GGUF
# path as argv[1]); NOT auto-discovered — run manually against a Qwen and a Gemma
# recipe. Captures mid-decode, restores via feed_tokens, asserts token-stable
# continuation (gate A) + bitwise restore-vs-restore on CPU (gate B).
add_executable(test-l1-session-roundtrip
    integration/test_l1_session_roundtrip.cpp
)
target_link_libraries(test-l1-session-roundtrip PRIVATE
    qinf-models
    qinf-state
    qinf-engine
    sampling
    ggml
)
target_compile_features(test-l1-session-roundtrip PRIVATE cxx_std_17)

# L2 session round-trip (Phase 3). Model-based standalone harness (GGUF argv[1]).
# Gate 1 fidelity=byte (vs live), Gate 2 substitutability=token-stable (vs L1
# feed_tokens), Gate 3 build_path_tag fail-loud. Run on Qwen35 (KV+recurrent) and
# Gemma3 (KV only).
add_executable(test-l2-session-roundtrip
    integration/test_l2_session_roundtrip.cpp
)
target_link_libraries(test-l2-session-roundtrip PRIVATE
    qinf-models
    qinf-state
    qinf-engine
    sampling
    ggml
)
target_compile_features(test-l2-session-roundtrip PRIVATE cxx_std_17)

# Prefix-library round-trip (Phase 4). Model-based standalone harness (GGUF
# argv[1]). Gate 1 fidelity=byte (WARM==LIVE), Gate 2 substitutability=token-
# stable (WARM==REF prefill-from-scratch), Gate 3 header mismatch fail-loud. Run
# on Qwen35 (KV+recurrent) and Gemma3 (KV only).
add_executable(test-prefix-library-roundtrip
    integration/test_prefix_library_roundtrip.cpp
)
target_link_libraries(test-prefix-library-roundtrip PRIVATE
    qinf-models
    qinf-state
    qinf-engine
    sampling
    ggml
)
target_compile_features(test-prefix-library-roundtrip PRIVATE cxx_std_17)

# Image-prefix round-trip (Vision V2). Model-based standalone harness; takes a
# GGUF model AND an mmproj (argv[1], argv[2]). Captures the post-image-prefill
# KV blob under the image-extended key, then proves WARM (load blob, skip
# encode+image-prefill) == LIVE (chunked-from-scratch) BYTE. Links vision +
# the consumer-compiled multimodal_prefill (same arrangement as the CLI). Run on
# a Gemma3 (SigLIP) AND a Gemma4 (gemma4uv) image path.
add_executable(test-image-prefix-roundtrip
    integration/test_image_prefix_roundtrip.cpp
)
target_link_libraries(test-image-prefix-roundtrip PRIVATE
    qinf-snapshot
    qinf-orchestration
    qinf-image
    qinf-models
    qinf-vision
    qinf-state
    qinf-engine
    sampling
    ggml
)
target_compile_features(test-image-prefix-roundtrip PRIVATE cxx_std_17)

# Generation after an image (Qwen-VL): the model's own box vs the drawn shape.
# docs/note-verdict-img-ground.md. Usage: test-image-ground <model> <mmproj>
add_executable(test-image-ground
    integration/test_image_ground.cpp
)
target_link_libraries(test-image-ground PRIVATE
    qinf-orchestration
    qinf-image
    qinf-models
    qinf-vision
    qinf-state
    qinf-engine
    sampling
    ggml
)
target_compile_features(test-image-ground PRIVATE cxx_std_17)

# Grammar regression tests (non-GTest standalone executables)
add_subdirectory(grammar)

# ── Phase 3 unit tests ────────────────────────────────────────────────────────

# DeltaNetState tests (PR 3.D.1) — no model file needed.
add_executable(deltanet-state-tests
    unit/test_deltanet_state.cpp
)

target_link_libraries(deltanet-state-tests PRIVATE
    GTest::gtest_main
    qinf-state
    ggml
)

target_compile_features(deltanet-state-tests PRIVATE cxx_std_17)
gtest_discover_tests(deltanet-state-tests)

# DeltaNetLayer tests (PR 3.D.2-4) — no model file needed.
add_executable(deltanet-tests
    unit/test_deltanet.cpp
)

target_link_libraries(deltanet-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    qinf-state
    ggml
)

target_compile_features(deltanet-tests PRIVATE cxx_std_17)
gtest_discover_tests(deltanet-tests)

# GATED_DELTA_NET in blocks of tokens on Metal (patches/0017) against the
# recurrence in double precision. No model file needed.
add_executable(gated-delta-net-blocks-tests
    unit/test_gated_delta_net_blocks.cpp
)

target_link_libraries(gated-delta-net-blocks-tests PRIVATE
    GTest::gtest_main
    ggml
)
if(GGML_USE_METAL)
    target_link_libraries(gated-delta-net-blocks-tests PRIVATE ggml-metal)
endif()

target_compile_features(gated-delta-net-blocks-tests PRIVATE cxx_std_17)
gtest_discover_tests(gated-delta-net-blocks-tests)

# PR 4.2.A — equivalence test for ggml_deltanet_post_state (qinf-patched ggml op).
# Exercises the fused op against the chained 4-op reference (rms_norm + mul +
# silu + mul). Parameterized over CPU and Metal backends; the Metal case
# self-skips when GGML_USE_METAL is OFF. No model file needed.
add_executable(deltanet-post-state-tests
    unit/test_deltanet_post_state.cpp
)

target_link_libraries(deltanet-post-state-tests PRIVATE
    GTest::gtest_main
    ggml
)

if(GGML_USE_METAL)
    target_link_libraries(deltanet-post-state-tests PRIVATE ggml-metal)
endif()

target_compile_features(deltanet-post-state-tests PRIVATE cxx_std_17)
gtest_discover_tests(deltanet-post-state-tests)

# ggml_deltanet_gates and the sigmoid post-state op (patches 0007/0008): bitwise
# against the plain chain on Metal, tolerance on CPU. No model file needed.
add_executable(deltanet-gates-tests
    unit/test_deltanet_gates.cpp
)

target_link_libraries(deltanet-gates-tests PRIVATE
    GTest::gtest_main
    ggml
)

if(GGML_USE_METAL)
    target_link_libraries(deltanet-gates-tests PRIVATE ggml-metal)
endif()

target_compile_features(deltanet-gates-tests PRIVATE cxx_std_17)
gtest_discover_tests(deltanet-gates-tests)

# MUL_MAT_ID on the expert shapes of patches 0010 and 0011 (and the shapes next to them)
# against an exact product. No model file needed.
add_executable(expert-lanes-tests
    unit/test_expert_lanes.cpp
)

target_link_libraries(expert-lanes-tests PRIVATE
    GTest::gtest_main
    ggml
)

if(GGML_USE_METAL)
    target_link_libraries(expert-lanes-tests PRIVATE ggml-metal)
endif()

target_compile_features(expert-lanes-tests PRIVATE cxx_std_17)
gtest_discover_tests(expert-lanes-tests)

# A Q4_1 matrix times 2 to 16 tokens (patch 0023) against exact sums. No model file needed.
add_executable(mul-mat-few-tests
    unit/test_mul_mat_few.cpp
)

target_link_libraries(mul-mat-few-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    ggml
)

if(GGML_USE_METAL)
    target_link_libraries(mul-mat-few-tests PRIVATE ggml-metal)
endif()

target_compile_features(mul-mat-few-tests PRIVATE cxx_std_17)
gtest_discover_tests(mul-mat-few-tests)

# TOP_K's order on Metal (patch 0012): columns in order, whatever the length of the row. No model file needed.
add_executable(top-k-order-tests
    unit/test_top_k_order.cpp
)

target_link_libraries(top-k-order-tests PRIVATE
    GTest::gtest_main
    ggml
)

if(GGML_USE_METAL)
    target_link_libraries(top-k-order-tests PRIVATE ggml-metal)
endif()

target_compile_features(top-k-order-tests PRIVATE cxx_std_17)
gtest_discover_tests(top-k-order-tests)

# PR 4.2.B — equivalence test for ggml_deltanet_pre_state (qinf-patched ggml op).
# Exercises the fused op against the chained 4-op reference (l2_norm × 2 +
# repeat_4d × 2). Parameterized over CPU and Metal backends; the Metal case
# self-skips when GGML_USE_METAL is OFF. No model file needed.
add_executable(deltanet-pre-state-tests
    unit/test_deltanet_pre_state.cpp
)

target_link_libraries(deltanet-pre-state-tests PRIVATE
    GTest::gtest_main
    ggml
)

if(GGML_USE_METAL)
    target_link_libraries(deltanet-pre-state-tests PRIVATE ggml-metal)
endif()

target_compile_features(deltanet-pre-state-tests PRIVATE cxx_std_17)
gtest_discover_tests(deltanet-pre-state-tests)

# MoELayer tests (PR 3.M.1-3) and its one-visit op ggml_moe_swiglu — no model file needed.
add_executable(moe-tests
    unit/test_moe.cpp
    unit/test_moe_swiglu.cpp
)

target_link_libraries(moe-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    ggml
)
if(GGML_USE_METAL)
    target_link_libraries(moe-tests PRIVATE ggml-metal)
endif()

target_compile_features(moe-tests PRIVATE cxx_std_17)
gtest_discover_tests(moe-tests)

# Qwen36ForwardPass smoke tests (PR 3.I.2).
# Model-file tests self-skip when QWEN36_MODEL_PATH is unset.
add_executable(forward-tests-qwen36
    unit/test_qwen36_forward.cpp
)

target_link_libraries(forward-tests-qwen36 PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(forward-tests-qwen36 PRIVATE cxx_std_17)
gtest_discover_tests(forward-tests-qwen36)

# Qemmi-Lens attention tap (docs/plan-qemmi-lens.md P1/A1) — the ForwardPassBase
# tap seam gated off-path byte-identical, on-path live-softmax, fail-loud.
# Hosted on qwen36 (the pinned lens model); self-skips when QWEN36_MODEL_PATH unset.
add_executable(forward-pass-base-tests
    unit/test_forward_pass_base.cpp
)

target_link_libraries(forward-pass-base-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(forward-pass-base-tests PRIVATE cxx_std_17)
gtest_discover_tests(forward-pass-base-tests)

# readout (src/engine/readout.cpp): one step with what a client reads back —
# bitwise against the hand-written sequence, per recipe leg (Qwen + Gemma), and
# every override restored after return and after throw. Model legs self-skip.
add_executable(readout-tests
    unit/test_readout.cpp
)

target_link_libraries(readout-tests PRIVATE
    GTest::gtest_main
    qinf-orchestration
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(readout-tests PRIVATE cxx_std_17)
gtest_discover_tests(readout-tests)

# embed (src/engine/embed.cpp): framing, pooling, normalisation (always), and
# the gemma-embedding2 gate — token ids and cosine >= 0.9999 against llama.cpp's
# embeddings (tests/fixtures/embed/) — when EMBEDDINGGEMMA2_MODEL_PATH is set.
add_executable(embed-tests
    unit/test_embed.cpp
)
target_compile_definitions(embed-tests PRIVATE
    QINF_TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")
target_link_libraries(embed-tests PRIVATE
    GTest::gtest_main
    qinf-orchestration
    qinf-models
    qinf-engine
    qinf-vision
    qinf-image
    ggml
)
target_compile_features(embed-tests PRIVATE cxx_std_17)
gtest_discover_tests(embed-tests)

# worst_case_reserve (src/engine/worst_case_reserve.cpp): slots empty after the
# reservation, and a later step bitwise-identical to an unreserved pass.
add_executable(worst-case-reserve-tests
    unit/test_worst_case_reserve.cpp
)
target_link_libraries(worst-case-reserve-tests PRIVATE
    GTest::gtest_main
    qinf-orchestration
    qinf-models
    qinf-engine
    ggml
)
target_compile_features(worst-case-reserve-tests PRIVATE cxx_std_17)
gtest_discover_tests(worst-case-reserve-tests)

# feed_tokens Phase 1 — qwen36 head-less state-advance + mid-decode
# differential (docs/plan-feed-tokens.md). Self-skips when model absent.
add_executable(feed-tokens-tests-qwen36
    unit/test_qwen36_feed_tokens.cpp
)

target_link_libraries(feed-tokens-tests-qwen36 PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(feed-tokens-tests-qwen36 PRIVATE cxx_std_17)
gtest_discover_tests(feed-tokens-tests-qwen36)

# feed_tokens Phase 2 — qwen35 head-less state-advance + mid-decode
# differential (docs/plan-feed-tokens.md). Self-skips when model absent.
add_executable(feed-tokens-tests-qwen35
    unit/test_qwen35_feed_tokens.cpp
)

target_link_libraries(feed-tokens-tests-qwen35 PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(feed-tokens-tests-qwen35 PRIVATE cxx_std_17)
gtest_discover_tests(feed-tokens-tests-qwen35)

# feed_tokens Phase 3 — gemma3–4 head-less state-advance + per-recipe
# KV-append mid-decode differential (docs/plan-feed-tokens.md). One
# parameterized harness; each recipe self-skips when its model is absent.
add_executable(feed-tokens-tests-gemma
    unit/test_gemma_feed_tokens.cpp
)

target_link_libraries(feed-tokens-tests-gemma PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(feed-tokens-tests-gemma PRIVATE cxx_std_17)
gtest_discover_tests(feed-tokens-tests-gemma)

# Gemma batched decode — per-recipe two-tier differential (Tier-1 single-slot
# bitwise vs single-token run_prefill; Tier-2 multi-slot token-stable) for the
# new build_decoding_graph. One parameterized harness.
# docs/plan-gemma-batched-decode.md. Self-skips when the model is absent.
add_executable(batched-decode-tests-gemma
    unit/test_gemma_batched_decode.cpp
)

target_link_libraries(batched-decode-tests-gemma PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(batched-decode-tests-gemma PRIVATE cxx_std_17)
gtest_discover_tests(batched-decode-tests-gemma)

# Decode KV write: Cpy vs SetRows differential — P1 gate of
# docs/plan-persistent-decode-graph.md. Pure-unit KvWriteIndicesInput tests
# run unconditionally; the Qwen3.5 + Gemma3 bitwise model differentials
# self-skip when their model is absent.
add_executable(kv-write-setrows-tests
    unit/test_kv_write_setrows.cpp
)

target_link_libraries(kv-write-setrows-tests PRIVATE
    GTest::gtest_main
    qinf-snapshot
    qinf-models
    qinf-graph-inputs
    qinf-engine
    ggml
)

target_compile_features(kv-write-setrows-tests PRIVATE cxx_std_17)
gtest_discover_tests(kv-write-setrows-tests)

# Decode n_kv bucketing: exact vs bucketed (8 / 256) — P2 gate of
# docs/plan-persistent-decode-graph.md. Bitwise per-step logits, Qwen3.5 +
# Gemma3; self-skips when the model is absent.
add_executable(decode-kv-bucket-tests
    unit/test_decode_kv_bucket.cpp
)

target_link_libraries(decode-kv-bucket-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(decode-kv-bucket-tests PRIVATE cxx_std_17)
gtest_discover_tests(decode-kv-bucket-tests)

# Persistent decode graph reuse — P3 gate of docs/plan-persistent-decode-graph.md.
# Reused graph == same-shape rebuilt graph, bitwise (isolates reuse from the
# bucketing fork); + reuse/rebuild counters cross a bucket boundary. Self-skips.
add_executable(decode-graph-cache-tests
    unit/test_decode_graph_cache.cpp
)

target_link_libraries(decode-graph-cache-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(decode-graph-cache-tests PRIVATE cxx_std_17)
gtest_discover_tests(decode-graph-cache-tests)

# Qwen4 persistent decode graph at exact width: reuse vs per-step rebuild, bitwise,
# >= 240 steps, short/long context, 1-2 slots, invalidation. Self-skips without the GGUF.
add_executable(qwen4-decode-graph-reuse-tests
    unit/test_qwen4_decode_graph_reuse.cpp
)

target_link_libraries(qwen4-decode-graph-reuse-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_definitions(qwen4-decode-graph-reuse-tests PRIVATE
    QINF_MODELS_DIR="${PROJECT_SOURCE_DIR}/models")
target_compile_features(qwen4-decode-graph-reuse-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen4-decode-graph-reuse-tests)

# Qwen4's fused DeltaNet gates: plain ops for passes that read intermediates,
# bitwise the same logits either way. Self-skips without the GGUF.
add_executable(qwen4-fused-gates-tests
    unit/test_qwen4_fused_gates.cpp
)

target_link_libraries(qwen4-fused-gates-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_definitions(qwen4-fused-gates-tests PRIVATE
    QINF_MODELS_DIR="${PROJECT_SOURCE_DIR}/models")
target_compile_features(qwen4-fused-gates-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen4-fused-gates-tests)

# Qwen4 copy speculation: deferred commit equals plain decode of the accepted
# tokens. Self-skips without the GGUF.
add_executable(qwen4-copy-speculation-tests
    unit/test_qwen4_copy_speculation.cpp
)

target_link_libraries(qwen4-copy-speculation-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    qinf-loader
    ggml
)

target_compile_definitions(qwen4-copy-speculation-tests PRIVATE
    QINF_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
    QINF_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_compile_features(qwen4-copy-speculation-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen4-copy-speculation-tests)

# Qwen4 prefills/decode steps with no complete QSA block yet. Self-skips without the GGUF.
add_executable(qwen4-short-prefill-tests
    unit/test_qwen4_short_prefill.cpp
)

target_link_libraries(qwen4-short-prefill-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    qinf-loader
    ggml
)

target_compile_definitions(qwen4-short-prefill-tests PRIVATE
    QINF_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
    QINF_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_compile_features(qwen4-short-prefill-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen4-short-prefill-tests)

# Reading Qwen4's attention and stopping its prompt pass early (engine/readout).
# Real model; self-skips when absent.
add_executable(qwen4-readout-tests
    unit/test_qwen4_readout.cpp
)
target_link_libraries(qwen4-readout-tests PRIVATE
    GTest::gtest_main qinf-orchestration qinf-models qinf-engine qinf-loader ggml)
target_compile_definitions(qwen4-readout-tests PRIVATE
    QINF_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
    QINF_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_compile_features(qwen4-readout-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen4-readout-tests)

# Qwen4 slots that take memory as they fill: the same bits as slots with all their
# room. Real model; self-skips when absent.
add_executable(qwen4-slot-room-tests
    unit/test_qwen4_slot_room.cpp
)
target_link_libraries(qwen4-slot-room-tests PRIVATE
    GTest::gtest_main qinf-models qinf-engine qinf-loader qinf-snapshot ggml)
target_compile_definitions(qwen4-slot-room-tests PRIVATE
    QINF_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
    QINF_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_compile_features(qwen4-slot-room-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen4-slot-room-tests)

# Prefill output-ID slice (last-token LM-head elision). No-model fail-loud
# unit tests run unconditionally; the qwen35 + gemma3 bit-identical /
# composition differentials self-skip when their model is absent.
add_executable(out-ids-slice-tests
    unit/test_out_ids_slice.cpp
)

target_link_libraries(out-ids-slice-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-graph-inputs
    qinf-engine
    ggml
)

target_compile_features(out-ids-slice-tests PRIVATE cxx_std_17)
gtest_discover_tests(out-ids-slice-tests)

# Qwen 3.6 hparam + inventory validation tests (PR 3.I.1).
# Pure-unit tests (no model file) run unconditionally.
# Model-file integration tests self-skip when QWEN_MODEL_PATH is unset.
add_executable(hparams-tests-qwen36
    unit/test_qwen36_hparams.cpp
)

target_link_libraries(hparams-tests-qwen36 PRIVATE
    GTest::gtest_main
    qinf-loader
    qinf-models
)

target_compile_features(hparams-tests-qwen36 PRIVATE cxx_std_17)
gtest_discover_tests(hparams-tests-qwen36)

# Qwen35Config unit tests — no model file needed.
# Covers: from_metadata happy path; each invariant violation → fail-loud message;
#         is_full_attention_layer / is_ssm_layer correctness against inline arithmetic.
add_executable(config-tests-qwen35
    unit/test_qwen35_config.cpp
)

target_link_libraries(config-tests-qwen35 PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
)

target_compile_features(config-tests-qwen35 PRIVATE cxx_std_17)
gtest_discover_tests(config-tests-qwen35)

# Qwen35MoEConfig unit tests — no model file needed.
# Covers: from_metadata happy path; each invariant violation → fail-loud message.
add_executable(config-tests-qwen36
    unit/test_qwen36_config.cpp
)

target_link_libraries(config-tests-qwen36 PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
)

target_compile_features(config-tests-qwen36 PRIVATE cxx_std_17)
gtest_discover_tests(config-tests-qwen36)

# MTP/NextN inventory validation (Phase 2 of the MTP plan) — synthetic metadata.
add_executable(mtp-inventory-tests
    unit/test_mtp_inventory.cpp
)
target_link_libraries(mtp-inventory-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
)
target_compile_features(mtp-inventory-tests PRIVATE cxx_std_17)
gtest_discover_tests(mtp-inventory-tests)

# --mmap-weights: which stretches of the mapped files become GPU buffers — arithmetic, no model file.
add_executable(mapped-weights-tests
    unit/test_mapped_weights.cpp
)
target_link_libraries(mapped-weights-tests PRIVATE
    GTest::gtest_main
    qinf-engine
)
target_compile_features(mapped-weights-tests PRIVATE cxx_std_17)
gtest_discover_tests(mapped-weights-tests)

# Q4_K matrices written out as Q4_1 while a model loads — made-up numbers, no model file.
add_executable(ready-scales-tests
    unit/test_ready_scales.cpp
)
target_link_libraries(ready-scales-tests PRIVATE
    GTest::gtest_main
    qinf-engine
    qinf-models
)
target_compile_features(ready-scales-tests PRIVATE cxx_std_17)
gtest_discover_tests(ready-scales-tests)

# qwen35 NextN / MTP head recognition (Qwen3.8 ships one, Qwen3.5 does not)
# — synthetic metadata, no GGUF needed.
add_executable(qwen35-nextn-tests
    unit/test_qwen35_nextn.cpp
)
target_link_libraries(qwen35-nextn-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
)
target_compile_features(qwen35-nextn-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen35-nextn-tests)

# MTP/NextN head graph (Phase 3) — needs the real MTP GGUF in models/;
# skips when absent. Run from the repo root (relative model path).
add_executable(mtp-head-tests
    unit/test_mtp_head.cpp
)
target_link_libraries(mtp-head-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)
target_compile_features(mtp-head-tests PRIVATE cxx_std_17)
gtest_discover_tests(mtp-head-tests)

# Norm helper unit tests — no model file needed.
add_executable(norm-tests
    unit/test_norm.cpp
)

target_link_libraries(norm-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    ggml
)

target_compile_features(norm-tests PRIVATE cxx_std_17)
gtest_discover_tests(norm-tests)

# ── Phase 2 unit tests ────────────────────────────────────────────────────────

# Layer and state interface tests (no model file needed).
# Covers: LayerState, KVCache conformance + truncate_to_position,
#         RecurrentState checkpoint/restore, AttentionLayer both phases,
#         FFN Phase parameter, kv_cache build/position/truncate.
add_executable(layer-tests
    unit/test_layer_state.cpp
    unit/test_kv_cache_simple.cpp
    unit/test_kv_cache_window.cpp
    unit/test_recurrent_state.cpp
    unit/test_attention.cpp
    unit/test_ffn.cpp
)

target_link_libraries(layer-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    qinf-state
    qinf-session
    ggml
)

target_compile_features(layer-tests PRIVATE cxx_std_17)
gtest_discover_tests(layer-tests)

# DecodePolicy — run-time policy of a forward pass (no model, no backend).
add_executable(decode-policy-tests
    unit/test_decode_policy.cpp
)

target_link_libraries(decode-policy-tests PRIVATE
    GTest::gtest_main
)

target_compile_features(decode-policy-tests PRIVATE cxx_std_17)
gtest_discover_tests(decode-policy-tests)

# Qwen 3.5-family shared recipe parts (typed-input declarations; model-free).
add_executable(qwen35-family-tests
    unit/test_qwen35_family.cpp
)

target_link_libraries(qwen35-family-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(qwen35-family-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen35-family-tests)

# DecodeShapeKey — the recipe-supplied persistent-decode shape key (no model).
add_executable(decode-shape-key-tests
    unit/test_decode_shape_key.cpp
)

target_link_libraries(decode-shape-key-tests PRIVATE
    GTest::gtest_main
)

target_compile_features(decode-shape-key-tests PRIVATE cxx_std_17)
gtest_discover_tests(decode-shape-key-tests)

# GraphArena — context lifetime, testable without a model or a backend.
add_executable(graph-arena-tests
    unit/test_graph_arena.cpp
)

target_link_libraries(graph-arena-tests PRIVATE
    GTest::gtest_main
    ggml
)

target_compile_features(graph-arena-tests PRIVATE cxx_std_17)
gtest_discover_tests(graph-arena-tests)

# KeptGraphs — finished graphs kept by shape: which entry a key gets, and that a kept graph runs again. CPU, no model.
add_executable(kept-graphs-tests
    unit/test_kept_graphs.cpp
)

target_link_libraries(kept-graphs-tests PRIVATE
    GTest::gtest_main
    qinf-models
    ggml
)

target_compile_features(kept-graphs-tests PRIVATE cxx_std_17)
gtest_discover_tests(kept-graphs-tests)

# Graph-compute fail-loud check (pure status logic — no GPU, no model).
add_executable(graph-compute-tests
    unit/test_graph_compute.cpp
)

target_link_libraries(graph-compute-tests PRIVATE
    GTest::gtest_main
    ggml
)

target_compile_features(graph-compute-tests PRIVATE cxx_std_17)
gtest_discover_tests(graph-compute-tests)



# Chat template unit tests (PR G1.7).
# QwenChatTemplate / GemmaChatTemplate live in qinf-loader; the registry
# dispatch tests additionally need qinf-models (lookup_chat_template,
# register_builtin_models). core + ggml are transitive deps of
# qinf-models headers (forward_pass_base.h pulls in ggml.h).
add_executable(chat-template-tests
    unit/test_chat_template.cpp
)
target_link_libraries(chat-template-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-loader
    qinf-engine
    ggml
)
target_compile_features(chat-template-tests PRIVATE cxx_std_17)
gtest_discover_tests(chat-template-tests)

# Gemma tokenizer unit tests (PR G1.3) — no model file needed.
add_executable(gemma-tokenizer-tests
    unit/test_tokenizer_gemma.cpp
)
target_link_libraries(gemma-tokenizer-tests PRIVATE
    GTest::gtest_main
    qinf-loader
)
target_compile_features(gemma-tokenizer-tests PRIVATE cxx_std_17)
gtest_discover_tests(gemma-tokenizer-tests)

# ── G4.7: Gemma 4 tokenizer + chat template tests ────────────────────────────
# Covers gemma4_tokenizer_config() shape, encode/decode round-trip with
# BOS=2 / EOS=106, and registry dispatch ("gemma4" → GemmaChatTemplate +
# gemma4_tokenizer_config()).  No model file required.
add_executable(gemma4-tokenizer-tests
    unit/test_tokenizer_gemma4.cpp
)
target_link_libraries(gemma4-tokenizer-tests PRIVATE
    GTest::gtest_main
    qinf-loader
    qinf-models
)
target_compile_definitions(gemma4-tokenizer-tests PRIVATE
    QINF_TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")
target_compile_features(gemma4-tokenizer-tests PRIVATE cxx_std_17)
gtest_discover_tests(gemma4-tokenizer-tests)

# Qwen4 tokenizer: `qwen4` pre = Qwen35 segmentation + ignore_merges.
# Toy vocabulary, no model file.
add_executable(qwen4-tokenizer-tests
    unit/test_tokenizer_qwen4.cpp
)
target_link_libraries(qwen4-tokenizer-tests PRIVATE
    GTest::gtest_main
    qinf-loader
    qinf-models
)
target_compile_definitions(qwen4-tokenizer-tests PRIVATE
    QINF_TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")
target_compile_features(qwen4-tokenizer-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen4-tokenizer-tests)

# Muse Glimmer tokenizer: `inkling2` pre = GPT-4o segmentation + ignore_merges.
# Toy vocabularies; the last test wants MUSE_MODEL_PATH (metadata only).
add_executable(muse-tokenizer-tests
    unit/test_tokenizer_muse.cpp
)
target_link_libraries(muse-tokenizer-tests PRIVATE
    GTest::gtest_main
    qinf-loader
    qinf-models
)
target_compile_definitions(muse-tokenizer-tests PRIVATE
    QINF_TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")
target_compile_features(muse-tokenizer-tests PRIVATE cxx_std_17)
gtest_discover_tests(muse-tokenizer-tests)

# Muse Glimmer recipe: config and inventory without a model; the forward pass
# with MUSE_MODEL_PATH.
add_executable(muse-glimmer-tests
    unit/test_muse_glimmer.cpp
)
target_link_libraries(muse-glimmer-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-snapshot
    qinf-loader
    qinf-engine
    ggml
)
target_compile_features(muse-glimmer-tests PRIVATE cxx_std_17)
gtest_discover_tests(muse-glimmer-tests)

add_executable(gemma4-chat-template-tests
    unit/test_chat_template_gemma4.cpp
)
target_link_libraries(gemma4-chat-template-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-loader
    qinf-engine
    ggml
)
target_compile_features(gemma4-chat-template-tests PRIVATE cxx_std_17)
gtest_discover_tests(gemma4-chat-template-tests)

# Gemma4Config + inventory validator unit tests ──────────────────────
# Pure-unit (no model file). Synthesizes A4B-shaped metadata + tensor
# inventory in memory and exercises Gemma4Config::from_metadata + the
# widened validate_gemma4_inventory.
add_executable(gemma4-recipe-tests
    unit/test_gemma4_recipe.cpp
)
target_link_libraries(gemma4-recipe-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-loader
    qinf-engine
    ggml
)
target_compile_features(gemma4-recipe-tests PRIVATE cxx_std_17)
gtest_discover_tests(gemma4-recipe-tests)

# GGUFKVBag unit tests — no model file needed.
# Covers: round-trip set/get for each scalar type; missing-key / wrong-type
# fail-loud; optional accessor (nullopt / value / wrong-type throw); contains().
add_executable(gguf-kv-bag-tests
    unit/test_gguf_kv_bag.cpp
)

target_link_libraries(gguf-kv-bag-tests PRIVATE
    GTest::gtest_main
    qinf-engine
)

target_compile_features(gguf-kv-bag-tests PRIVATE cxx_std_17)
gtest_discover_tests(gguf-kv-bag-tests)

# Loader unit tests — no model file needed for construction / tokenizer / ASCII.
# GGUFKVBagLoaderTest suite additionally exercises raw_kv population from a
# real GGUF; those tests self-skip when QWEN35_MODEL_PATH is unset.
add_executable(loader-tests
    unit/test_gguf_loader.cpp
)

target_link_libraries(loader-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-loader
    qinf-engine
    ggml
)

target_compile_features(loader-tests PRIVATE cxx_std_17)
gtest_discover_tests(loader-tests)

# Model registry tests — no model file needed.
add_executable(model-registry-tests
    unit/test_model_registry.cpp
)

target_link_libraries(model-registry-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-loader
    qinf-engine
    ggml
)

target_compile_features(model-registry-tests PRIVATE cxx_std_17)
gtest_discover_tests(model-registry-tests)

# Multimodal-only refusal — no model file needed.
add_executable(multimodal-check-tests
    unit/test_multimodal_check.cpp
)

target_link_libraries(multimodal-check-tests PRIVATE
    GTest::gtest_main
    qinf-loader
    qinf-engine
    ggml
)

target_compile_features(multimodal-check-tests PRIVATE cxx_std_17)
gtest_discover_tests(multimodal-check-tests)

# Gemma 4 channel-stream filter — pure string logic, no model file needed.
add_executable(channel-filter-tests
    unit/test_channel_filter.cpp
)

target_link_libraries(channel-filter-tests PRIVATE
    GTest::gtest_main
    qinf-loader
)

target_compile_features(channel-filter-tests PRIVATE cxx_std_17)
gtest_discover_tests(channel-filter-tests)

# Vision loader (Phase 2.1) — requires ./mmproj-BF16.gguf to be present;
# self-skips otherwise. See docs/plan-gemma-vision-impl.md.
add_executable(vision-loader-tests
    unit/test_vision_loader.cpp
)

target_link_libraries(vision-loader-tests PRIVATE
    GTest::gtest_main
    qinf-vision
    qinf-loader
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(vision-loader-tests PRIVATE cxx_std_17)
gtest_discover_tests(vision-loader-tests)

# SigLIP encoder (Gemma 3 vision, Phase 2.3/2.4) — SigLIP ViT forward-graph +
# differential gate. Requires ./mmproj-BF16.gguf; self-skips otherwise. Renamed
# from vision-encoder-tests when the encoder class became SiglipEncoder (Seam A).
add_executable(siglip-encoder-tests
    unit/test_siglip_encoder.cpp
)

target_link_libraries(siglip-encoder-tests PRIVATE
    GTest::gtest_main
    qinf-vision
    qinf-loader
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(siglip-encoder-tests PRIVATE cxx_std_17)
if(GGML_USE_METAL)
    target_link_libraries(siglip-encoder-tests PRIVATE ggml-metal)
    target_compile_definitions(siglip-encoder-tests PRIVATE QINF_TEST_HAS_METAL)
endif()
gtest_discover_tests(siglip-encoder-tests)

# Gemma 4 unified-vision encoder (gemma4uv) — blockless projector graph smoke +
# loader-acceptance gate. Requires ./mmproj-gemma-4-12B-it-Q8_0.gguf; self-skips
# otherwise. The bit-level differential vs llama.cpp is DISABLED pending a
# captured reference (plan §8 gate 1).
add_executable(gemma4uv-encoder-tests
    unit/test_gemma4uv_encoder.cpp
)

target_link_libraries(gemma4uv-encoder-tests PRIVATE
    GTest::gtest_main
    qinf-vision
    qinf-loader
    qinf-models
    qinf-engine
    ggml
)

target_compile_features(gemma4uv-encoder-tests PRIVATE cxx_std_17)
if(GGML_USE_METAL)
    target_link_libraries(gemma4uv-encoder-tests PRIVATE ggml-metal)
    target_compile_definitions(gemma4uv-encoder-tests PRIVATE QINF_TEST_HAS_METAL)
endif()
gtest_discover_tests(gemma4uv-encoder-tests)

# Multimodal prefill orchestrator (Phase 5 vision). Compiles the orchestrator
# source directly (it lives in src/engine/ but is not in the qinf-engine lib — same
# arrangement as decode_step.cpp — because it bridges qinf-vision + qinf-models
# which both sit above `core`). Self-skips without a Gemma 3 text model + mmproj.
add_executable(multimodal-prefill-tests
    unit/test_multimodal_prefill.cpp
    # cli host-side image pipeline, compiled directly (cli is an exe, not a lib)
    # so the e2e gate can decode a real image + expand the marker stream.
)
target_link_libraries(multimodal-prefill-tests PRIVATE
    qinf-orchestration
    qinf-image
    GTest::gtest_main
    qinf-vision
    qinf-models
    qinf-loader
    qinf-engine
    ggml
)
target_compile_features(multimodal-prefill-tests PRIVATE cxx_std_17)
if(GGML_USE_METAL)
    target_link_libraries(multimodal-prefill-tests PRIVATE ggml-metal)
    target_compile_definitions(multimodal-prefill-tests PRIVATE QINF_TEST_HAS_METAL)
endif()
gtest_discover_tests(multimodal-prefill-tests)

# Phase 6 host-side image pipeline — no model file needed. Both compile their
# src/cli/ sources directly (the cli builds an executable, not a lib).
add_executable(image-loader-tests
    unit/test_image_loader.cpp
    ${PROJECT_SOURCE_DIR}/src/vision/image_preprocess.cpp
)
target_link_libraries(image-loader-tests PRIVATE GTest::gtest_main qinf-image)
target_compile_features(image-loader-tests PRIVATE cxx_std_17)
gtest_discover_tests(image-loader-tests)

# The chat loop's input rules (src/cli/chat_input.cpp compiled directly — the
# cli builds an executable, not a lib). No model: pure stream logic.
add_executable(chat-input-tests
    unit/test_chat_input.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/chat_input.cpp
)
target_link_libraries(chat-input-tests PRIVATE GTest::gtest_main)
target_compile_features(chat-input-tests PRIVATE cxx_std_17)
gtest_discover_tests(chat-input-tests)

# The CLI's pre-prefill prompt-size guard (src/cli/prompt_budget.h — header
# only, so nothing to compile alongside it). Pure comparison; the modes that
# call it are covered end to end by the integration tests.
add_executable(prompt-budget-tests
    unit/test_prompt_budget.cpp
)
target_link_libraries(prompt-budget-tests PRIVATE GTest::gtest_main)
target_compile_features(prompt-budget-tests PRIVATE cxx_std_17)
gtest_discover_tests(prompt-budget-tests)

# The CLI's --embed path (src/cli/embed_mode.cpp compiled directly). Pure
# helpers always; end to end against the llama.cpp fixture with
# EMBEDDINGGEMMA2_MODEL_PATH.
add_executable(embed-mode-tests
    unit/test_embed_mode.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/embed_mode.cpp
)
target_include_directories(embed-mode-tests PRIVATE ${PROJECT_SOURCE_DIR}/src/cli)
target_compile_definitions(embed-mode-tests PRIVATE
    QINF_TEST_FIXTURES_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures")
target_link_libraries(embed-mode-tests PRIVATE
    GTest::gtest_main qinf-orchestration qinf-models qinf-engine qinf-vision qinf-image ggml)
target_compile_features(embed-mode-tests PRIVATE cxx_std_17)
gtest_discover_tests(embed-mode-tests)

# Per-slot rows-vs-positions bookkeeping on ForwardPassBase (pure arithmetic —
# a stub recipe that only counts KV rows; no ggml graph, no model file).
add_executable(rope-divergence-tests
    unit/test_rope_divergence.cpp
)
target_link_libraries(rope-divergence-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-graph-inputs
    qinf-engine
    sampling
    ggml
)
target_compile_features(rope-divergence-tests PRIVATE cxx_std_17)
gtest_discover_tests(rope-divergence-tests)

# The chunk loops' hint about the next chunk (ForwardPassBase::announce_next_chunk;
# a stub recipe on the CPU backend, no model file).
add_executable(prefill-chunk-hint-tests
    unit/test_prefill_chunk_hint.cpp
)
target_link_libraries(prefill-chunk-hint-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-graph-inputs
    qinf-engine
    sampling
    ggml
)
target_compile_features(prefill-chunk-hint-tests PRIVATE cxx_std_17)
gtest_discover_tests(prefill-chunk-hint-tests)

# Preprocessing recipes (pure data — no ggml, no IO, no model file).
add_executable(image-preprocess-tests
    unit/test_image_preprocess.cpp
    ${PROJECT_SOURCE_DIR}/src/vision/image_preprocess.cpp
)
target_link_libraries(image-preprocess-tests PRIVATE GTest::gtest_main)
target_compile_features(image-preprocess-tests PRIVATE cxx_std_17)
gtest_discover_tests(image-preprocess-tests)

add_executable(image-prompt-tests
    unit/test_image_prompt.cpp
)
target_link_libraries(image-prompt-tests PRIVATE GTest::gtest_main qinf-image)
target_compile_features(image-prompt-tests PRIVATE cxx_std_17)
gtest_discover_tests(image-prompt-tests)

# Vision profile dispatch (P0 of docs/plan-qwen35-vision-impl.md). Covers only
# the branches that precede encoder construction, so it needs no mmproj and no
# model file — but it does link qinf-vision for VisionModel's ctor/dtor.
add_executable(vision-profile-tests
    unit/test_vision_profile.cpp
)
target_link_libraries(vision-profile-tests PRIVATE
    GTest::gtest_main
    qinf-vision
    ggml
)
target_compile_features(vision-profile-tests PRIVATE cxx_std_17)
if(GGML_USE_METAL)
    target_link_libraries(vision-profile-tests PRIVATE ggml-metal)
endif()
gtest_discover_tests(vision-profile-tests)

# Qwen 3.5-family ViT encoder (P3). Structural/behavioural invariants only —
# the numerical reference gate is docs/plan-qwen35-vision-impl.md §8.6 and is
# NOT covered here. Needs the Qwen mmproj; skips without it.
add_executable(qwen3vl-encoder-tests
    unit/test_qwen3vl_encoder.cpp
)
target_link_libraries(qwen3vl-encoder-tests PRIVATE
    GTest::gtest_main
    qinf-vision
    qinf-loader
    qinf-models
    qinf-engine
    ggml
)
target_compile_features(qwen3vl-encoder-tests PRIVATE cxx_std_17)
if(GGML_USE_METAL)
    target_link_libraries(qwen3vl-encoder-tests PRIVATE ggml-metal)
    target_compile_definitions(qwen3vl-encoder-tests PRIVATE QINF_TEST_HAS_METAL)
endif()
gtest_discover_tests(qwen3vl-encoder-tests)

# gemma4v (EmbeddingGemma-2 vision) encoder vs llama.cpp soft tokens
# (docs/plan-embed-image.md phase 3). Skips without the mmproj.
add_executable(gemma4v-encoder-tests
    unit/test_gemma4v_encoder.cpp
)
target_link_libraries(gemma4v-encoder-tests PRIVATE
    GTest::gtest_main
    qinf-vision
    qinf-image
    qinf-loader
    qinf-models
    qinf-engine
    ggml
)
target_compile_features(gemma4v-encoder-tests PRIVATE cxx_std_17)
if(GGML_USE_METAL)
    target_link_libraries(gemma4v-encoder-tests PRIVATE ggml-metal)
    target_compile_definitions(gemma4v-encoder-tests PRIVATE QINF_TEST_HAS_METAL)
endif()
gtest_discover_tests(gemma4v-encoder-tests)

# Phase 7 image-embedding reuse cache — no model file needed (counting lambda).
add_executable(image-embedding-cache-tests
    unit/test_image_embedding_cache.cpp
)
target_link_libraries(image-embedding-cache-tests PRIVATE GTest::gtest_main qinf-session)
target_compile_features(image-embedding-cache-tests PRIVATE cxx_std_17)
gtest_discover_tests(image-embedding-cache-tests)

# TransformerBlock unit tests — no model file needed.
# Covers: build succeeds, output finite/shape, scratch budget, Qwen2 bias path.
add_executable(transformer-block-tests
    unit/test_transformer_block.cpp
)

target_link_libraries(transformer-block-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    qinf-state
    ggml
)

target_compile_features(transformer-block-tests PRIVATE cxx_std_17)
gtest_discover_tests(transformer-block-tests)

# LayerSpec and per-layer attention shape tests ──────────────────────
# Covers: LayerSpec vector construction from synthetic per-layer arrays;
#   degenerate case bit-identical to zero-default path; asymmetric head_dim
#   build-and-compute succeeds (finite output).  No model file required.
add_executable(layer-spec-tests
    unit/test_layer_spec.cpp
    unit/test_transformer_block_ple.cpp   # G4.2 second-residual slot
)

target_link_libraries(layer-spec-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    qinf-state
    ggml
)

target_compile_features(layer-spec-tests PRIVATE cxx_std_17)
gtest_discover_tests(layer-spec-tests)

# Pruned RoPE op tests ───────────────────────────────────────────────
# Covers: zero-position identity; tail dims pass through; full rotation matches
# direct ggml_rope_ext; non-trivial rotation under pos>0; NEOX-pair oracle.
# No model file required.
add_executable(rope-pruned-tests
    unit/test_rope_pruned.cpp
)
target_link_libraries(rope-pruned-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    ggml
)
target_compile_features(rope-pruned-tests PRIVATE cxx_std_17)
gtest_discover_tests(rope-pruned-tests)

# Final logit soft-cap tests ─────────────────────────────────────────
# Covers: build_softcap on an LM-head-shaped tensor with
# cap=30.  Hand-rolled oracle: 30 * tanh(x/30) over a curated value range.
# No model file required.
add_executable(gemma4-final-softcap-tests
    unit/test_gemma4_final_softcap.cpp
)
target_link_libraries(gemma4-final-softcap-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    ggml
)
target_compile_features(gemma4-final-softcap-tests PRIVATE cxx_std_17)
gtest_discover_tests(gemma4-final-softcap-tests)

# PLE (per-layer embedding) op tests ─────────────────────────────────
# Covers: build_ple_inputs + build_ple_inject against the formula in doubles.
# The real-model gate is EmbeddingGemma-2 vs llama.cpp (embed-tests).
# No model file required.
add_executable(ple-tests
    unit/test_ple.cpp
)
target_link_libraries(ple-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    ggml
)
target_compile_features(ple-tests PRIVATE cxx_std_17)
gtest_discover_tests(ple-tests)

# Qwen4 modules: hyper-connections, the n-gram embedding graph, and the n-gram
# hash + per-slot history (graph_inputs). Scalar references; no model file.
add_executable(qwen4-module-tests
    unit/test_hyper_connection.cpp
    unit/test_hc_mix.cpp
    unit/test_rotated_matrix.cpp
    unit/test_short_list_head.cpp
    unit/test_ngram_embedding.cpp
    unit/test_ngram_rows_input.cpp
    unit/test_ngram_row_prefetch.cpp
    unit/test_slot_rows.cpp
    unit/test_qsa_plan_input.cpp
    unit/test_qsa.cpp
    unit/test_qsa_attn.cpp
    unit/test_causal_attn.cpp
)
target_link_libraries(qwen4-module-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    qinf-graph-inputs
    qinf-state
    ggml
)
if(GGML_USE_METAL)
    target_link_libraries(qwen4-module-tests PRIVATE ggml-metal)
endif()
target_compile_features(qwen4-module-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen4-module-tests)

# KV cache reference-mode tests ──────────────────────────────────────
# Covers: synthetic state-isolation — the last N layers are configured as
# references to a producing layer; verifies (a) reference layers' K/V tensors
# alias the source layer, (b) writes to the source are visible at the reference
# without an explicit copy.  Inactive in 26B-A4B (shared_kv_layers=0).  No
# model file required.
add_executable(kv-reference-mode-tests
    unit/test_kv_reference_mode.cpp
)
target_link_libraries(kv-reference-mode-tests PRIVATE
    GTest::gtest_main
    qinf-state
    ggml
)
target_compile_features(kv-reference-mode-tests PRIVATE cxx_std_17)
gtest_discover_tests(kv-reference-mode-tests)

# Softcap op: build_softcap(x, cap) = cap * tanh(x/cap) — no model file needed.
add_executable(attention-softcap-tests
    unit/test_attention_softcap.cpp
)
target_link_libraries(attention-softcap-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    ggml
)
target_compile_features(attention-softcap-tests PRIVATE cxx_std_17)
gtest_discover_tests(attention-softcap-tests)

# Sandwich norm: post_attn_norm / post_ffn_norm hooks in build_transformer_layer.
# No model file needed.
add_executable(sandwich-norm-tests
    unit/test_transformer_block_sandwich_norm.cpp
)
target_link_libraries(sandwich-norm-tests PRIVATE
    GTest::gtest_main
    qinf-layers
    qinf-state
    ggml
)
target_compile_features(sandwich-norm-tests PRIVATE cxx_std_17)
gtest_discover_tests(sandwich-norm-tests)

# ── Gemma 3 unit tests ────────────────────────────────────────────

# Gemma3Config: 5:1 window pattern, per-layer RoPE base, QK-norm semantics.
# No model file required.
add_executable(gemma3-config-tests
    unit/test_gemma3_config.cpp
)
target_link_libraries(gemma3-config-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-layers
    qinf-engine
    ggml
)
target_compile_features(gemma3-config-tests PRIVATE cxx_std_17)
gtest_discover_tests(gemma3-config-tests)

# Gemma 3 forward pass integration test.
# Self-skips when GEMMA3_MODEL_PATH is unset and default file is absent.
add_executable(forward-tests-gemma3
    unit/test_gemma3_forward.cpp
)
target_link_libraries(forward-tests-gemma3 PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-loader
    qinf-engine
    ggml
)
target_compile_features(forward-tests-gemma3 PRIVATE cxx_std_17)
gtest_discover_tests(forward-tests-gemma3)

# Gemma 3 image-embedding substitution (Phase 3 vision). Self-consistency gate;
# self-skips without a Gemma 3 text model. See docs/plan-gemma-vision-impl.md.
add_executable(gemma3-image-substitution-tests
    unit/test_gemma3_image_substitution.cpp
)
target_link_libraries(gemma3-image-substitution-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-loader
    qinf-engine
    ggml
)
target_compile_features(gemma3-image-substitution-tests PRIVATE cxx_std_17)
gtest_discover_tests(gemma3-image-substitution-tests)

# Gemma 4 recipe image-substitution hook (plan-gemma4-vision-impl §6/§8). Same
# self-consistency gate as Gemma 3, minus the bidi-mask wiring (Gemma 4 image
# attention is causal). Needs the dense gemma-4-12B-it text export; self-skips.
add_executable(gemma4-image-substitution-tests
    unit/test_gemma4_image_substitution.cpp
)
target_link_libraries(gemma4-image-substitution-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-loader
    qinf-engine
    ggml
)
target_compile_features(gemma4-image-substitution-tests PRIVATE cxx_std_17)
gtest_discover_tests(gemma4-image-substitution-tests)

# ── Phase 4 tools ─────────────────────────────────────────────────────────────

# PR 4.0 — Performance baseline.
# Not a GTest binary — run manually, pipe output to the fixture file.
# Requires QWEN36_MODEL_PATH and/or GEMMA4_MODEL_PATH env vars.
add_executable(perf-baseline
    perf/perf_baseline.cpp
)

target_compile_definitions(perf-baseline PRIVATE
    CANARY_PROMPTS_DEFAULT="${PROJECT_SOURCE_DIR}/tests/fixtures/canary_prompts_gemma.txt"
)

target_link_libraries(perf-baseline PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    sampling
    nlohmann_json::nlohmann_json
    ggml
)

target_compile_features(perf-baseline PRIVATE cxx_std_17)

# Batch-scaling probe — decode wall-clock at B = 1..10 (the "empty seats" test).
add_executable(batch-scaling
    perf/batch_scaling.cpp
)
target_link_libraries(batch-scaling PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    sampling
    ggml
)
target_compile_features(batch-scaling PRIVATE cxx_std_17)

# Decode-step phase decomposition — locate the ~20ms fixed intercept.
add_executable(decode-breakdown
    perf/decode_breakdown.cpp
)
target_link_libraries(decode-breakdown PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    sampling
    ggml
)
target_compile_features(decode-breakdown PRIVATE cxx_std_17)

# Verify-pass cost curve — flat-vs-rising K-token prefill timing (speculative
# decoding verify cost check).
add_executable(verify-cost-curve
    perf/verify_cost_curve.cpp
)
target_link_libraries(verify-cost-curve PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    sampling
    ggml
)
target_compile_features(verify-cost-curve PRIVATE cxx_std_17)

# Verify-pass phase breakdown — which stage of a K-token verify rises with K,
# and how much the K tokens' expert routes overlap.
add_executable(verify-phase-breakdown
    perf/verify_phase_breakdown.cpp
)
target_link_libraries(verify-phase-breakdown PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    sampling
    ggml
)
target_compile_features(verify-phase-breakdown PRIVATE cxx_std_17)

# Alloc-reuse confirmation — is the galloc replan defeated by KV shape growth?
add_executable(alloc-reuse
    perf/alloc_reuse.cpp
)
target_link_libraries(alloc-reuse PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    sampling
    ggml
)
target_compile_features(alloc-reuse PRIVATE cxx_std_17)

# ENCODER cost: one Qwen3-VL vision layer at a page's shape, dense vs
# materialized attention vs flash attention (F32 / F16 K/V), on Metal.
add_executable(bench-vit-layer
    perf/bench_vit_layer.cpp
)
target_link_libraries(bench-vit-layer PRIVATE ggml)
target_compile_features(bench-vit-layer PRIVATE cxx_std_17)

# PR 4.1 investigation — per-stage MoE timing.
# Disposable: once the breakdown identifies the right fusion shape, this binary
# can be deleted (or kept as a regression check).
add_executable(moe-breakdown
    perf/moe_breakdown.cpp
)

target_link_libraries(moe-breakdown PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    sampling
    nlohmann_json::nlohmann_json
    ggml
)

target_compile_features(moe-breakdown PRIVATE cxx_std_17)

# Phase 4 investigation — per-stage gated-attention timing.
# Disposable: shares the breakdown_harness.h pattern with moe-breakdown.
add_executable(attention-breakdown
    perf/attention_breakdown.cpp
)

target_link_libraries(attention-breakdown PRIVATE
    qinf-models
    qinf-loader
    qinf-state
    qinf-engine
    sampling
    nlohmann_json::nlohmann_json
    ggml
)

target_compile_features(attention-breakdown PRIVATE cxx_std_17)

# Phase 4 investigation — per-layer DeltaNet decode cost (coarse).
add_executable(deltanet-breakdown
    perf/deltanet_breakdown.cpp
)

target_link_libraries(deltanet-breakdown PRIVATE
    qinf-models
    qinf-loader
    qinf-layers
    qinf-state
    qinf-engine
    sampling
    nlohmann_json::nlohmann_json
    ggml
)

target_compile_features(deltanet-breakdown PRIVATE cxx_std_17)

# Phase 4 PR-1 — DeltaNet sub-stage decode breakdown (resolves Q1 in
# docs/phase4-investigation.md: launch-bound vs. matmul-bound).
add_executable(deltanet-substage-breakdown
    perf/deltanet_substage_breakdown.cpp
)

target_link_libraries(deltanet-substage-breakdown PRIVATE
    qinf-models
    qinf-loader
    qinf-layers
    qinf-state
    qinf-engine
    sampling
    nlohmann_json::nlohmann_json
    ggml
)

target_compile_features(deltanet-substage-breakdown PRIVATE cxx_std_17)

# Phase 4 investigation — RMSNorm marginal cost at decode shape.
add_executable(norms-breakdown
    perf/norms_breakdown.cpp
)

target_link_libraries(norms-breakdown PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    sampling
    nlohmann_json::nlohmann_json
    ggml
)

target_compile_features(norms-breakdown PRIVATE cxx_std_17)

# mmap-backed weights probe — copy-vs-mmap load path: peak/steady RSS plus a
# logits checksum proving byte-identity. Uncommitted probe artifact.
add_executable(mmap-weights-probe
    perf/mmap_weights_probe.cpp
)
target_link_libraries(mmap-weights-probe PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    sampling
    ggml
)
target_compile_features(mmap-weights-probe PRIVATE cxx_std_17)

# ---------------------------------------------------------------------------
# Argument-parser fail-loud contract (both front ends).
#
# Regression guard for 2026-09-10: a verification run passed `--temp 0` meaning
# greedy decoding.  The real flag is `-t` / `--temperature`; neither front end
# had a final `else`, so `--temp` and its `0` were silently dropped and the run
# sampled at the default 0.7 with a random seed.  The text difference that
# produced was nearly attributed to the change under test, and was caught only
# by a baseline-vs-baseline control.
#
# These run in milliseconds and need no GGUF: argument parsing happens before
# any model load, which is the property being asserted.  Each rejection is
# tested twice on purpose -- WILL_FAIL proves the EXIT CODE is non-zero, and
# the paired PASS_REGULAR_EXPRESSION proves it failed for the RIGHT REASON
# (ctest ignores the exit code when a pass-regex is set, so neither property
# is sufficient alone).  The `--help` tests are the positive control: without
# them a binary that crashed on startup for any reason would satisfy WILL_FAIL.
add_test(NAME cli-help-exits-zero COMMAND qwenium-cli --help)
add_test(NAME server-help-exits-zero COMMAND qwenium-server --help)

add_test(NAME cli-rejects-unknown-flag COMMAND qwenium-cli --no-such-flag)
set_tests_properties(cli-rejects-unknown-flag PROPERTIES WILL_FAIL TRUE)
add_test(NAME cli-rejects-unknown-flag-reason COMMAND qwenium-cli --no-such-flag)
set_tests_properties(cli-rejects-unknown-flag-reason PROPERTIES
    PASS_REGULAR_EXPRESSION "expected a known flag.*actual '--no-such-flag'")

# The exact incident: a flag-shaped typo AFTER the positional model path, where
# the old parser dropped it instead of taking it for MODEL_PATH.  The pass-regex
# is load-bearing here -- a bare exit-code check would also pass if the parser
# accepted the typo and then failed to open the (nonexistent) model.
add_test(NAME cli-rejects-temp-typo
         COMMAND qwenium-cli /nonexistent-model.gguf -p hi --temp 0)
set_tests_properties(cli-rejects-temp-typo PROPERTIES
    PASS_REGULAR_EXPRESSION "expected a known flag.*actual '--temp'")

# A known flag given last must say which flag is missing its value, not be
# mistaken for an unknown one -- that is why the arity checks moved out of the
# `arg == "--x" && i + 1 < argc` conditions and into the branch bodies.
add_test(NAME cli-rejects-flag-without-value COMMAND qwenium-cli --kv-type)
set_tests_properties(cli-rejects-flag-without-value PROPERTIES
    PASS_REGULAR_EXPRESSION "--kv-type: expected a value")

# --embed refuses before load: a flag the embedding would ignore, a missing
# input, and the file flags without --embed.
add_test(NAME cli-embed-rejects-chat
         COMMAND qwenium-cli /nonexistent-model.gguf --embed -p hi --chat)
set_tests_properties(cli-embed-rejects-chat PROPERTIES
    PASS_REGULAR_EXPRESSION "--embed: expected no --chat")
add_test(NAME cli-embed-rejects-no-input COMMAND qwenium-cli /nonexistent-model.gguf --embed)
set_tests_properties(cli-embed-rejects-no-input PROPERTIES
    PASS_REGULAR_EXPRESSION "--embed: expected exactly one input.*actual: none")
add_test(NAME cli-embed-in-needs-embed
         COMMAND qwenium-cli /nonexistent-model.gguf --embed-in texts.txt)
set_tests_properties(cli-embed-in-needs-embed PROPERTIES
    PASS_REGULAR_EXPRESSION "--embed-in: expected together with --embed")

add_test(NAME server-embed-rejects-generation-flag
         COMMAND qwenium-server --embed -m /nonexistent-model.gguf --tune pld-ngram=3)
set_tests_properties(server-embed-rejects-generation-flag PROPERTIES
    PASS_REGULAR_EXPRESSION "--embed: expected no --tune")

add_test(NAME server-rejects-unknown-flag COMMAND qwenium-server --no-such-flag)
set_tests_properties(server-rejects-unknown-flag PROPERTIES WILL_FAIL TRUE)
add_test(NAME server-rejects-unknown-flag-reason COMMAND qwenium-server --no-such-flag)
set_tests_properties(server-rejects-unknown-flag-reason PROPERTIES
    PASS_REGULAR_EXPRESSION "expected a known flag.*actual '--no-such-flag'")
add_test(NAME server-refuses-moved-flag COMMAND qwenium-server --slot-checkpoints 4)
set_tests_properties(server-refuses-moved-flag PROPERTIES
    PASS_REGULAR_EXPRESSION "--slot-checkpoints: moved, use --tune slot-checkpoints=N")
add_test(NAME server-refuses-removed-conversational COMMAND qwenium-server --conversational)
set_tests_properties(server-refuses-removed-conversational PROPERTIES
    PASS_REGULAR_EXPRESSION "--conversational: removed")
add_test(NAME server-tune-lists-names COMMAND qwenium-server --tune bogus=1)
set_tests_properties(server-tune-lists-names PROPERTIES
    PASS_REGULAR_EXPRESSION "--tune: expected one of pld-ngram, .*slot-checkpoints, slot-room, actual 'bogus'")
add_test(NAME server-rejects-flag-without-value COMMAND qwenium-server --ctx)
set_tests_properties(server-rejects-flag-without-value PROPERTIES
    PASS_REGULAR_EXPRESSION "--ctx: expected a value")

# --speculative dflash and --draft-model come together, on the server only.
add_test(NAME cli-rejects-dflash COMMAND qwenium-cli /nonexistent-model.gguf -p hi --speculative dflash)
set_tests_properties(cli-rejects-dflash PROPERTIES
    PASS_REGULAR_EXPRESSION "--speculative dflash: expected the server \\(qwenium-server\\), actual the CLI")
add_test(NAME server-rejects-dflash-without-draft-model
         COMMAND qwenium-server --model /nonexistent-model.gguf --speculative dflash)
set_tests_properties(server-rejects-dflash-without-draft-model PROPERTIES
    PASS_REGULAR_EXPRESSION "--speculative dflash: expected --draft-model, actual: not given")
add_test(NAME server-rejects-draft-model-without-dflash
         COMMAND qwenium-server --model /nonexistent-model.gguf --speculative suffix --draft-model /x.gguf)
set_tests_properties(server-rejects-draft-model-without-dflash PROPERTIES
    PASS_REGULAR_EXPRESSION "--draft-model: expected no --speculative or --speculative dflash, actual: --speculative suffix")
add_test(NAME server-rejects-dflash-with-tau
         COMMAND qwenium-server --model /nonexistent-model.gguf --speculative dflash
                 --draft-model /x.gguf --tune suffix-length=tau)
set_tests_properties(server-rejects-dflash-with-tau PROPERTIES
    PASS_REGULAR_EXPRESSION "--tune suffix-length: expected 'value' with --speculative dflash.*actual 'tau'")

# --expert-cache-gb on the server (docs/plan-expert-streaming.md stage 3): the refusals that need no model.
# The ones that read the model's metadata (a dense model, --speculative mtp/dflash, --draft-model, --mmproj) are
# decided between its metadata and its weights and are checked live (docs/plan-expert-streaming.md, stage 3 report).
add_test(NAME server-rejects-expert-cache-with-embed
         COMMAND qwenium-server --model /nonexistent-model.gguf --embed --expert-cache-gb 8)
set_tests_properties(server-rejects-expert-cache-with-embed PROPERTIES
    PASS_REGULAR_EXPRESSION "--embed: expected no --expert-cache-gb.*actual: --expert-cache-gb given")
add_test(NAME server-rejects-a-bad-expert-cache-value
         COMMAND qwenium-server --model /nonexistent-model.gguf --expert-cache-gb abc)
set_tests_properties(server-rejects-a-bad-expert-cache-value PROPERTIES
    PASS_REGULAR_EXPRESSION "--expert-cache-gb: expected a number of GB > 0, actual 'abc'")
add_test(NAME server-rejects-a-zero-expert-cache
         COMMAND qwenium-server --model /nonexistent-model.gguf --expert-cache-gb 0)
set_tests_properties(server-rejects-a-zero-expert-cache PROPERTIES
    PASS_REGULAR_EXPRESSION "--expert-cache-gb: expected a number of GB > 0, actual '0'")

# --embed --image needs the embedding model's image tower (docs/plan-embed-image.md G6).
add_test(NAME cli-embed-image-needs-mmproj
         COMMAND qwenium-cli /nonexistent-model.gguf --embed --image x.png)
set_tests_properties(cli-embed-image-needs-mmproj PROPERTIES
    PASS_REGULAR_EXPRESSION "--embed --image: expected --mmproj")

# Image-embedding cost (docs/plan-embed-image.md phase 6): footprint with both
# GGUFs, and preprocess / encode / text-pass time per image, each on its own.
add_executable(embed-image-cost
    perf/embed_image_cost.cpp
)
target_link_libraries(embed-image-cost PRIVATE
    qinf-orchestration qinf-models qinf-engine qinf-vision qinf-image ggml)
target_compile_features(embed-image-cost PRIVATE cxx_std_17)

# The conversation store's restore gate (--conv-store, Qwen4): a slot restored
# from disk is bitwise the slot that wrote it. Self-skips without the GGUF.
add_executable(conv-store-restore-tests
    integration/test_conv_store_restore.cpp
)

target_link_libraries(conv-store-restore-tests PRIVATE
    GTest::gtest_main
    qinf-models
    qinf-engine
    qinf-snapshot
    ggml
)

target_include_directories(conv-store-restore-tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(conv-store-restore-tests PRIVATE
    QINF_MODELS_DIR="${PROJECT_SOURCE_DIR}/models")
target_compile_features(conv-store-restore-tests PRIVATE cxx_std_17)

# DFlash2 drafter gates: drafter alone, prefill cost and memory. Needs the GGUFs.
add_executable(drafter-gate
    perf/drafter_gate.cpp
)
target_link_libraries(drafter-gate PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    sampling
    ggml
)
target_compile_features(drafter-gate PRIVATE cxx_std_17)

# DFlash2 drafter mode, model-free: the feature ring's ranges, the ring-column
# input, the selector walk and the drafter file refusals.
add_executable(feature-ring-tests unit/test_feature_ring.cpp)
target_link_libraries(feature-ring-tests PRIVATE GTest::gtest_main qinf-state ggml)
target_compile_features(feature-ring-tests PRIVATE cxx_std_17)
gtest_discover_tests(feature-ring-tests)

add_executable(feature-tap-rows-input-tests unit/test_feature_tap_rows_input.cpp)
target_link_libraries(feature-tap-rows-input-tests PRIVATE GTest::gtest_main qinf-graph-inputs ggml)
target_compile_features(feature-tap-rows-input-tests PRIVATE cxx_std_17)
gtest_discover_tests(feature-tap-rows-input-tests)

add_executable(replay-rows-input-tests unit/test_replay_rows_input.cpp)
target_link_libraries(replay-rows-input-tests PRIVATE GTest::gtest_main qinf-graph-inputs ggml)
target_compile_features(replay-rows-input-tests PRIVATE cxx_std_17)
gtest_discover_tests(replay-rows-input-tests)

add_executable(qwen4-mtp-head-tests unit/test_qwen4_mtp_head.cpp)
target_link_libraries(qwen4-mtp-head-tests PRIVATE
    GTest::gtest_main qinf-models qinf-engine qinf-loader qinf-snapshot ggml)
target_compile_definitions(qwen4-mtp-head-tests PRIVATE
    QINF_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
    QINF_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_compile_features(qwen4-mtp-head-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen4-mtp-head-tests)

add_executable(mtp-head-drafter-tests unit/test_mtp_head_drafter.cpp)
target_link_libraries(mtp-head-drafter-tests PRIVATE
    GTest::gtest_main qinf-models qinf-engine qinf-loader ggml)
target_compile_features(mtp-head-drafter-tests PRIVATE cxx_std_17)
gtest_discover_tests(mtp-head-drafter-tests)

add_executable(dflash2-drafter-tests unit/test_dflash2_drafter.cpp)
target_link_libraries(dflash2-drafter-tests PRIVATE
    GTest::gtest_main qinf-models qinf-engine qinf-loader ggml)
target_compile_features(dflash2-drafter-tests PRIVATE cxx_std_17)
gtest_discover_tests(dflash2-drafter-tests)

# Qwen4 with the feature taps on: output unchanged (persistent decode, two
# slots, verify_batch) and the ring rows. Self-skips without the GGUF.
add_executable(qwen4-feature-taps-tests unit/test_qwen4_feature_taps.cpp)
target_link_libraries(qwen4-feature-taps-tests PRIVATE
    GTest::gtest_main qinf-models qinf-engine qinf-loader ggml)
target_compile_definitions(qwen4-feature-taps-tests PRIVATE
    QINF_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
    QINF_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_compile_features(qwen4-feature-taps-tests PRIVATE cxx_std_17)
gtest_discover_tests(qwen4-feature-taps-tests)

# token_dist.h: keep-or-replace for sampled guesses (header-only, no model).
add_executable(token-dist-tests unit/test_token_dist.cpp)
target_link_libraries(token-dist-tests PRIVATE GTest::gtest_main sampling)
target_compile_features(token-dist-tests PRIVATE cxx_std_17)
gtest_discover_tests(token-dist-tests)

# score_rows.h (--short-list): a list of scored words gives the draws of the whole row, or says it may not.
add_executable(score-rows-tests unit/test_score_rows.cpp)
target_link_libraries(score-rows-tests PRIVATE GTest::gtest_main sampling)
target_include_directories(score-rows-tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(score-rows-tests PRIVATE cxx_std_17)
gtest_discover_tests(score-rows-tests)

# short_list_file (--short-list): the file fits the output matrix it was made for, and no other. No model.
add_executable(short-list-file-tests unit/test_short_list_file.cpp)
target_link_libraries(short-list-file-tests PRIVATE GTest::gtest_main qinf-models ggml)
target_compile_features(short-list-file-tests PRIVATE cxx_std_17)
gtest_discover_tests(short-list-file-tests)

# HybridDraft (--speculative dflash): copy first, drafter when copy is poor.
add_executable(guess-tree-tests unit/test_guess_tree.cpp)
target_link_libraries(guess-tree-tests PRIVATE GTest::gtest_main sampling)
target_compile_features(guess-tree-tests PRIVATE cxx_std_17)
gtest_discover_tests(guess-tree-tests)

add_executable(hybrid-draft-tests unit/test_hybrid_draft.cpp)
target_link_libraries(hybrid-draft-tests PRIVATE GTest::gtest_main sampling)
target_compile_features(hybrid-draft-tests PRIVATE cxx_std_17)
gtest_discover_tests(hybrid-draft-tests)

# Expert streaming (--expert-cache-gb, docs/plan-expert-streaming.md, stages 1-2):
# the per-layer LRU, the uncached read pool and the store with a real MoELayer on
# the CPU backend (bit-identical to resident weights; cache and whole-layer paths;
# truncated file, forced read error, wrong place). No GPU, no model file.
add_executable(expert-lru-tests unit/test_expert_lru.cpp)
target_link_libraries(expert-lru-tests PRIVATE GTest::gtest_main)
target_compile_features(expert-lru-tests PRIVATE cxx_std_17)
target_include_directories(expert-lru-tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
gtest_discover_tests(expert-lru-tests)

add_executable(read-pool-tests unit/test_read_pool.cpp ${PROJECT_SOURCE_DIR}/src/engine/read_pool.cpp)
target_link_libraries(read-pool-tests PRIVATE GTest::gtest_main Threads::Threads)
target_compile_features(read-pool-tests PRIVATE cxx_std_17)
gtest_discover_tests(read-pool-tests)

add_executable(expert-store-tests unit/test_expert_store.cpp)
target_link_libraries(expert-store-tests PRIVATE GTest::gtest_main qinf-engine qinf-layers ggml)
target_compile_features(expert-store-tests PRIVATE cxx_std_17)
gtest_discover_tests(expert-store-tests)

# The spin or sleep rule of the signal stop (pure).
add_executable(expert-stop-rule-tests unit/test_expert_stop_rule.cpp)
target_link_libraries(expert-stop-rule-tests PRIVATE GTest::gtest_main)
target_compile_features(expert-stop-rule-tests PRIVATE cxx_std_17)
target_include_directories(expert-stop-rule-tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
gtest_discover_tests(expert-stop-rule-tests)

# ggml patch 0009 (the Metal node hook) on small synthetic graphs. No model file; skips without Metal.
add_executable(metal-node-hook-tests unit/test_metal_node_hook.cpp)
target_link_libraries(metal-node-hook-tests PRIVATE GTest::gtest_main ggml Threads::Threads)
if(GGML_USE_METAL)
    target_link_libraries(metal-node-hook-tests PRIVATE ggml-metal)
endif()
target_compile_features(metal-node-hook-tests PRIVATE cxx_std_17)
gtest_discover_tests(metal-node-hook-tests)

# Expert streaming, step 1: expert use per token and the cost of a GPU stop per layer.
add_executable(expert-probe
    perf/expert_probe.cpp
)
target_link_libraries(expert-probe PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    qinf-orchestration
    sampling
    ggml
)
target_compile_features(expert-probe PRIVATE cxx_std_17)

# Expert streaming gate (stages 1-2): graph dump, logits to/from a file, bit-for-bit compare.
# Builds against the baseline engine too (without EXPERT_GATE_HAS_STORE).
add_executable(expert-gate
    perf/expert_gate.cpp
)
target_link_libraries(expert-gate PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    qinf-orchestration
    sampling
    ggml
)
target_compile_definitions(expert-gate PRIVATE EXPERT_GATE_HAS_STORE EXPERT_GATE_STAGE2)
target_compile_features(expert-gate PRIVATE cxx_std_17)

# --speculative dflash against copy alone, as the server runs them. Needs the GGUFs.
add_executable(hybrid-gate
    perf/hybrid_gate.cpp
)
target_link_libraries(hybrid-gate PRIVATE
    qinf-models
    qinf-loader
    qinf-engine
    qinf-orchestration
    sampling
    ggml
)
target_compile_features(hybrid-gate PRIVATE cxx_std_17)
