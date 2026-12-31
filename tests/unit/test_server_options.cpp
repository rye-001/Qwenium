// qwenium-server's flag table (server/server_options.h). No model.

#include "server_options.h"

#include <algorithm>
#include <set>

#include "gtest/gtest.h"

using qinf::server::OptionsResult;
using qinf::server::ServerOptions;
using qinf::server::parse_server_options;

namespace {

OptionsResult parse(std::vector<const char*> args) {
    args.insert(args.begin(), "qwenium-server");
    return parse_server_options(static_cast<int>(args.size()), args.data());
}

void expect_error(const std::vector<const char*>& args, const std::string& message) {
    const OptionsResult r = parse(args);
    EXPECT_EQ(r.error.substr(0, message.size()), message) << r.error;
}

}  // namespace

TEST(ServerOptions, DefaultsWithNoFlags) {
    const OptionsResult r = parse({});
    ASSERT_TRUE(r.error.empty()) << r.error;
    EXPECT_EQ(r.options.port, 8080);
    EXPECT_EQ(r.options.listen_on, "0.0.0.0");
    EXPECT_EQ(r.options.max_ctx, 2048);
    EXPECT_EQ(r.options.max_slots, qinf::server::kMaxServerSlots);
    EXPECT_EQ(r.options.kv_type, GGML_TYPE_F32);
    EXPECT_TRUE(r.options.slot_fork);
    EXPECT_FALSE(r.options.speculative);
}

// 2026-12-22: the chat prefix cache is on for every model; the persistent graph for qwen4exp only.
TEST(ServerOptions, ChatPrefixCacheAndPersistentGraphDefaults) {
    ServerOptions o = parse({}).options;
    EXPECT_TRUE(o.chat_prefix_cache);
    EXPECT_TRUE(o.use_persistent_graph("qwen4exp"));
    for (const char* arch : {"qwen3", "qwen35", "qwen35moe", "gemma3", "gemma4"})
        EXPECT_FALSE(o.use_persistent_graph(arch)) << arch;

    o = parse({"--chat-prefix-cache"}).options;           // accepted, changes nothing
    EXPECT_TRUE(o.chat_prefix_cache);
    o = parse({"--no-chat-prefix-cache"}).options;
    EXPECT_FALSE(o.chat_prefix_cache);

    o = parse({"--persistent-graph"}).options;             // opt-in elsewhere
    EXPECT_TRUE(o.use_persistent_graph("qwen35"));
    EXPECT_TRUE(o.use_persistent_graph("qwen4exp"));
    o = parse({"--no-persistent-graph"}).options;
    EXPECT_FALSE(o.use_persistent_graph("qwen4exp"));
    EXPECT_FALSE(o.use_persistent_graph("qwen35"));

    expect_error({"--chat-prefix-cache", "--no-chat-prefix-cache"},
                 "--no-chat-prefix-cache: expected no --chat-prefix-cache");
    expect_error({"--persistent-graph", "--no-persistent-graph"},
                 "--no-persistent-graph: expected no --persistent-graph");
    expect_error({"--no-chat-prefix-cache", "--fast-compaction"},
                 "--fast-compaction: expected the chat prefix cache on");
    expect_error({"--no-chat-prefix-cache", "--conv-store", "d"},
                 "--conv-store: expected the chat prefix cache on");
    EXPECT_TRUE(parse({"--fast-compaction", "--conv-store", "d"}).error.empty());   // no flag needed any more
}

// D3: each knob is `--tune`, with the range and meaning it had as a flag (slot-room never was one).
TEST(ServerOptions, TuneKnobsSetTheirFields) {
    ServerOptions o = parse({"--tune", "pld-ngram=4", "--tune", "pld-max-draft=7", "--tune", "suffix-max-match=20",
                             "--tune", "suffix-min-match=3", "--tune", "suffix-max-draft=9",
                             "--tune", "suffix-max-indexed=1000", "--tune", "mtp-max-draft=3",
                             "--tune", "prefill-decode-steps=6", "--tune", "slot-checkpoints=16", "--tune", "slot-room=8192"}).options;
    EXPECT_EQ(o.pld_ngram_size, 4);
    EXPECT_EQ(o.pld_max_draft, 7);
    EXPECT_EQ(o.suffix_max_match_len, 20);
    EXPECT_EQ(o.suffix_min_match_len, 3);
    EXPECT_EQ(o.suffix_max_draft, 9);
    EXPECT_EQ(o.suffix_max_indexed_tokens, 1000u);
    EXPECT_EQ(o.mtp_max_draft, 3);
    EXPECT_EQ(o.prefill_decode_steps, 6u);
    EXPECT_EQ(o.slot_checkpoints, 16u);
    EXPECT_EQ(o.slot_room, 8192);
    EXPECT_TRUE(o.slot_checkpoints_set);

    o = parse({"--tune", "no-slot-fork", "--tune", "no-prefill-interleave"}).options;
    EXPECT_FALSE(o.slot_fork);
    EXPECT_FALSE(o.prefill_interleave);
    o = parse({"--speculative", "suffix", "--tune", "no-multi-speculation", "--tune", "suffix-length=tau"}).options;
    EXPECT_FALSE(o.multi_speculation);
    EXPECT_EQ(o.suffix_length, "tau");

    o = parse({"--tune", "pld-ngram=4", "--tune", "pld-ngram=5"}).options;   // repeatable; the last one stands
    EXPECT_EQ(o.pld_ngram_size, 5);
    // Defaults when not tuned.
    o = parse({}).options;
    EXPECT_EQ(o.pld_ngram_size, 3);
    EXPECT_EQ(o.slot_checkpoints, 8u);
    EXPECT_EQ(o.slot_room, 16384);
    EXPECT_EQ(parse({"--tune", "slot-room=0"}).options.slot_room, 0);
    EXPECT_TRUE(o.multi_speculation);
    EXPECT_TRUE(o.prefill_interleave);
}

TEST(ServerOptions, TuneChecksNamesRangesAndValues) {
    expect_error({"--tune", "pld-ngrams=3"}, "--tune: expected one of pld-ngram, pld-max-draft, ");
    expect_error({"--tune", "bogus"}, "--tune: expected one of");
    expect_error({"--tune", "pld-ngram=0"}, "--tune pld-ngram: expected an integer in [1, 2147483647], actual '0'");
    expect_error({"--tune", "pld-ngram=x"}, "--tune pld-ngram: expected an integer in [1, 2147483647], actual 'x'");
    expect_error({"--tune", "pld-ngram"}, "--tune pld-ngram: expected a value (--tune pld-ngram=N), actual: none");
    expect_error({"--tune", "prefill-decode-steps=65"}, "--tune prefill-decode-steps: expected an integer in [1, 64]");
    expect_error({"--tune", "slot-checkpoints=0"}, "--tune slot-checkpoints: expected an integer in [1, 64]");
    expect_error({"--tune", "slot-room=-1"}, "--tune slot-room: expected an integer in [0, 1048576]");
    expect_error({"--tune", "suffix-length=x"}, "--tune suffix-length: expected value or tau, actual 'x'");
    expect_error({"--tune", "no-slot-fork=1"}, "--tune no-slot-fork: expected no value (a switch), actual '1'");
    expect_error({"--tune"}, "--tune: expected a value, actual: end of arguments");
    // The list of valid names is complete.
    const std::string listed = parse({"--tune", "x"}).error;
    for (const std::string& name : qinf::server::server_tune_names())
        EXPECT_NE(listed.find(name), std::string::npos) << name;
    EXPECT_EQ(qinf::server::server_tune_names().size(), 15u);
}

// Every flag that was removed or moved is refused with its replacement, never ignored.
TEST(ServerOptions, MovedFlagsAreRefusedWithTheirReplacement) {
    const std::vector<std::pair<std::string, std::string>> moved = {
        {"--pld-ngram", "use --tune pld-ngram=N"}, {"--pld-max-draft", "use --tune pld-max-draft=K"},
        {"--suffix-max-match", "use --tune suffix-max-match=N"}, {"--suffix-min-match", "use --tune suffix-min-match=N"},
        {"--suffix-max-draft", "use --tune suffix-max-draft=K"}, {"--suffix-max-indexed", "use --tune suffix-max-indexed=N"},
        {"--suffix-length", "use --tune suffix-length=value|tau"}, {"--mtp-max-draft", "use --tune mtp-max-draft=K"},
        {"--no-multi-speculation", "use --tune no-multi-speculation"},
        {"--prefill-decode-steps", "use --tune prefill-decode-steps=K"},
        {"--no-prefill-interleave", "use --tune no-prefill-interleave"},
        {"--no-slot-fork", "use --tune no-slot-fork"}, {"--slot-checkpoints", "use --tune slot-checkpoints=N"},
    };
    EXPECT_EQ(moved.size(), 13u);
    for (const auto& [flag, use] : moved) {
        expect_error({flag.c_str()}, flag + ": moved, " + use);
        expect_error({flag.c_str(), "3"}, flag + ": moved, " + use);
        expect_error({"--embed", flag.c_str()}, flag + ": moved, " + use);
        // Each replacement is a name --tune takes.
        const std::string name = flag.substr(2);
        const auto names = qinf::server::server_tune_names();
        EXPECT_NE(std::find(names.begin(), names.end(), name), names.end()) << name;
    }
    expect_error({"--conversational"}, "--conversational: removed");
    expect_error({"--chat-prefix-cache", "--conversational"}, "--conversational: removed");
}

// D4
TEST(ServerOptions, DraftModelAloneMeansDflash) {
    ServerOptions o = parse({"--draft-model", "D.gguf"}).options;
    EXPECT_TRUE(o.speculative);
    EXPECT_EQ(o.speculative_mode, "dflash");
    o = parse({"--speculative", "dflash", "--draft-model", "D.gguf"}).options;   // still accepted
    EXPECT_EQ(o.speculative_mode, "dflash");
    EXPECT_TRUE(parse({"--draft-model", "D.gguf", "--draft-sampling", "sampled"}).error.empty());
    expect_error({"--speculative", "mtp", "--draft-model", "D.gguf"},
                 "--draft-model: expected no --speculative or --speculative dflash, actual: --speculative mtp");
    expect_error({"--speculative", "suffix", "--draft-model", "D.gguf"}, "--draft-model: expected no --speculative or");
    expect_error({"--speculative", "--draft-model", "D.gguf"}, "--draft-model: expected no --speculative or");   // bare = pld
    expect_error({"--speculative", "dflash"}, "--speculative dflash: expected --draft-model");
}

TEST(ServerOptions, ShortListNeedsAKeptCheckOfGuesses) {
    const ServerOptions o = parse({"--draft-model", "D.gguf", "--short-list", "S.gguf"}).options;
    EXPECT_EQ(o.short_list_path, "S.gguf");
    EXPECT_TRUE(parse({}).options.short_list_path.empty());
    EXPECT_TRUE(parse({"--speculative", "suffix", "--short-list", "S.gguf"}).error.empty());
    EXPECT_NE(parse({"--short-list", "S.gguf"}).error.find("--short-list: expected --speculative"), std::string::npos);
    EXPECT_NE(parse({"--speculative", "pld", "--short-list", "S.gguf"}).error.find("--short-list: expected --speculative"), std::string::npos);
    EXPECT_NE(parse({"--speculative", "suffix", "--short-list", "S.gguf", "--expert-cache-gb", "8"}).error.find("--short-list: expected no --expert-cache-gb"),
              std::string::npos);
}

TEST(ServerOptions, TheDailyCommandParses) {
    const OptionsResult r = parse({"-m", "M.gguf", "-c", "131072", "-s", "2", "--host", "localhost", "-p", "18096",
                                   "--draft-model", "D.gguf",
                                   "--fast-compaction", "--conv-store", "dir", "--conv-store-max-gb", "50",
                                   "--request-trace", "t.jsonl"});
    ASSERT_TRUE(r.error.empty()) << r.error;
    EXPECT_EQ(r.options.model_path, "M.gguf");
    EXPECT_EQ(r.options.max_ctx, 131072);
    EXPECT_EQ(r.options.max_slots, 2);
    EXPECT_EQ(r.options.listen_on, "127.0.0.1");
    EXPECT_EQ(r.options.port, 18096);
    EXPECT_EQ(r.options.speculative_mode, "dflash");
    EXPECT_EQ(r.options.conv_store_max_gb, 50);
    EXPECT_TRUE(r.options.chat_prefix_cache);
}

// The command of before 2026-12-22 still parses: the positive flags are no-ops now.
TEST(ServerOptions, TheOldDailyCommandStillParses) {
    const OptionsResult r = parse({"-m", "M.gguf", "-c", "131072", "-s", "2", "--host", "localhost", "-p", "18096",
                                   "--chat-prefix-cache", "--persistent-graph", "--speculative", "dflash",
                                   "--draft-model", "D.gguf", "--fast-compaction", "--conv-store", "dir",
                                   "--conv-store-max-gb", "50", "--request-trace", "t.jsonl"});
    ASSERT_TRUE(r.error.empty()) << r.error;
    EXPECT_EQ(r.options.speculative_mode, "dflash");
    EXPECT_TRUE(r.options.chat_prefix_cache);
    EXPECT_TRUE(r.options.use_persistent_graph("qwen4exp"));
}

TEST(ServerOptions, IntegersAreWholeAndInRange) {
    expect_error({"--port", "abc"}, "--port: expected an integer in [1, 65535], actual 'abc'");
    expect_error({"-p", "12x"}, "--port: expected an integer in [1, 65535], actual '12x'");
    expect_error({"--ctx", ""}, "--ctx: expected an integer in [1, 2147483647], actual ''");
    expect_error({"--slots", "99"}, "--slots: expected an integer in [1, 10], actual '99'");
    expect_error({"--slots", "0"}, "--slots: expected an integer in [1, 10], actual '0'");
    expect_error({"--conv-store-max-gb", "5000"}, "--conv-store-max-gb: expected an integer in [1, 4096]");
    expect_error({"--tune", "pld-ngram=99999999999999999999"}, "--tune pld-ngram: expected an integer in");
}

TEST(ServerOptions, ValuesAreChecked) {
    expect_error({"--host", "example.com"}, "--host: expected an IPv4 address or localhost, actual: 'example.com'");
    expect_error({"--kv-type", "f8"}, "--kv-type: expected one of f32|f16|q8_0|q4_0, actual 'f8'");
    expect_error({"--expert-cache-gb", "-1"}, "--expert-cache-gb: expected a number of GB > 0, actual '-1'");
    expect_error({"--draft-sampling", "x"}, "--draft-sampling: expected match or sampled, actual 'x'");
    expect_error({"--reasoning-effort", "most"}, "--reasoning-effort: expected low or medium or high or xhigh, actual 'most'");
    EXPECT_EQ(parse({"--reasoning-effort", "high"}).options.reasoning_effort, "high");
    EXPECT_EQ(parse({}).options.reasoning_effort, "");
    expect_error({"--ctx"}, "--ctx: expected a value, actual: end of arguments");
    expect_error({"--context", "5"}, "argument: expected a known flag, actual '--context'");
    expect_error({"--speculative", "other"}, "argument: expected a known flag, actual 'other'");
}

TEST(ServerOptions, MmapWeightsIsOffByDefaultAndNotWithAnExpertCache) {
    EXPECT_FALSE(parse({}).options.mmap_weights);
    EXPECT_TRUE(parse({"--mmap-weights"}).options.mmap_weights);
    expect_error({"--mmap-weights", "--expert-cache-gb", "8"}, "--mmap-weights: expected no --expert-cache-gb");
    expect_error({"--mmap-weights", "--embed"}, "--embed: expected no --mmap-weights");
}

TEST(ServerOptions, NeedsAndExcludes) {
    expect_error({"--conv-store-max-gb", "5"}, "--conv-store-max-gb: expected --conv-store, actual: not given");
    expect_error({"--conv-store-max-age-days", "5"}, "--conv-store-max-age-days: expected --conv-store");
    expect_error({"--kv-type", "q8_0"}, "--kv-type q8_0: expected --flash-attn");
    EXPECT_TRUE(parse({"--kv-type", "q8_0", "--flash-attn"}).error.empty());
    expect_error({"--speculative", "dflash"}, "--speculative dflash: expected --draft-model");
    expect_error({"--speculative", "pld", "--draft-sampling", "match"},
                 "--draft-sampling: expected --speculative dflash or mtp, actual --speculative pld");
    expect_error({"--draft-model", "d", "--tune", "suffix-length=tau"},
                 "--tune suffix-length: expected 'value' with --speculative dflash");
    expect_error({"--tune", "no-multi-speculation"}, "--tune no-multi-speculation: expected --speculative suffix");
    expect_error({"--tune", "guess-profile=p"}, "--tune guess-profile: expected --speculative suffix");
    expect_error({"--speculative", "pld", "--tune", "guess-profile=p"}, "--tune guess-profile: expected --speculative suffix");
    expect_error({"--speculative", "suffix", "--tune", "guess-profile=p", "--tune", "suffix-length=tau"},
                 "--tune guess-profile: expected --tune suffix-length 'value'");
    EXPECT_EQ(parse({"--speculative", "suffix", "--tune", "guess-profile=p.json"}).options.guess_profile_path, "p.json");
    EXPECT_TRUE(parse({"--speculative", "suffix", "--tune", "no-multi-speculation"}).error.empty());
}

TEST(ServerOptions, EmbedRefusesGenerationFlags) {
    EXPECT_TRUE(parse({"--embed", "-m", "M", "-j", "P", "-c", "512", "--flash-attn", "-p", "1"}).error.empty());
    EXPECT_TRUE(parse({"--embed", "--kv-type", "f32"}).error.empty());
    expect_error({"--embed", "--slots", "2"}, "--embed: expected no --slots");
    expect_error({"--embed", "--kv-f16"}, "--embed: expected no --kv-f16");
    expect_error({"--embed", "--reasoning-effort", "high"}, "--embed: expected no --reasoning-effort");
    expect_error({"--embed", "--speculative"}, "--embed: expected no --speculative");
    expect_error({"--embed", "--tune", "pld-ngram=3"}, "--embed: expected no --tune");
    expect_error({"--embed", "--no-chat-prefix-cache"}, "--embed: expected no --no-chat-prefix-cache");
    expect_error({"--embed", "--no-persistent-graph"}, "--embed: expected no --no-persistent-graph");
}

TEST(ServerOptions, HelpListsEveryFlag) {
    EXPECT_TRUE(parse({"--help"}).help);
    EXPECT_TRUE(parse({"-h", "--bogus"}).help);
    const std::string usage = qinf::server::server_usage("p");
    std::set<std::string> seen;
    for (const std::string& name : qinf::server::server_flag_names()) {
        EXPECT_TRUE(seen.insert(name).second) << "duplicate row " << name;
        EXPECT_NE(usage.find("\n  " + name), std::string::npos) << name;
    }
    for (const std::string& name : qinf::server::server_tune_names())
        EXPECT_NE(usage.find("\n    " + name), std::string::npos) << name;
    // The moved flags are not in the help any more.
    for (const char* gone : {"--pld-ngram", "--slot-checkpoints", "--conversational", "--no-slot-fork"})
        EXPECT_EQ(usage.find(gone), std::string::npos) << gone;
}
