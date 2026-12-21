// qwenium-server's flag table (server/server_options.h). No model.

#include "server_options.h"

#include <set>

#include "gtest/gtest.h"

using qinf::server::OptionsResult;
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

TEST(ServerOptions, TheDailyCommandParses) {
    const OptionsResult r = parse({"-m", "M.gguf", "-c", "131072", "-s", "2", "--host", "localhost", "-p", "18096",
                                   "--chat-prefix-cache", "--speculative", "dflash", "--draft-model", "D.gguf",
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
}

TEST(ServerOptions, IntegersAreWholeAndInRange) {
    expect_error({"--port", "abc"}, "--port: expected an integer in [1, 65535], actual 'abc'");
    expect_error({"-p", "12x"}, "--port: expected an integer in [1, 65535], actual '12x'");
    expect_error({"--ctx", ""}, "--ctx: expected an integer in [1, 2147483647], actual ''");
    expect_error({"--slots", "99"}, "--slots: expected an integer in [1, 10], actual '99'");
    expect_error({"--slots", "0"}, "--slots: expected an integer in [1, 10], actual '0'");
    expect_error({"--conv-store-max-gb", "5000"}, "--conv-store-max-gb: expected an integer in [1, 4096]");
    expect_error({"--prefill-decode-steps", "65"}, "--prefill-decode-steps: expected an integer in [1, 64]");
    expect_error({"--slot-checkpoints", "0"}, "--slot-checkpoints: expected an integer in [1, 64]");
    expect_error({"--pld-ngram", "99999999999999999999"}, "--pld-ngram: expected an integer in");
}

TEST(ServerOptions, ValuesAreChecked) {
    expect_error({"--host", "example.com"}, "--host: expected an IPv4 address or localhost, actual: 'example.com'");
    expect_error({"--kv-type", "f8"}, "--kv-type: expected one of f32|f16|q8_0|q4_0, actual 'f8'");
    expect_error({"--expert-cache-gb", "-1"}, "--expert-cache-gb: expected a number of GB > 0, actual '-1'");
    expect_error({"--draft-sampling", "x"}, "--draft-sampling: expected match or sampled, actual 'x'");
    expect_error({"--suffix-length", "x"}, "--suffix-length: expected value or tau, actual 'x'");
    expect_error({"--ctx"}, "--ctx: expected a value, actual: end of arguments");
    expect_error({"--context", "5"}, "argument: expected a known flag, actual '--context'");
    expect_error({"--speculative", "other"}, "argument: expected a known flag, actual 'other'");
}

TEST(ServerOptions, NeedsAndExcludes) {
    expect_error({"--conv-store", "d"}, "--conv-store: expected --chat-prefix-cache");
    expect_error({"--fast-compaction"}, "--fast-compaction: expected --chat-prefix-cache");
    expect_error({"--conv-store-max-gb", "5"}, "--conv-store-max-gb: expected --conv-store, actual: not given");
    expect_error({"--conv-store-max-age-days", "5"}, "--conv-store-max-age-days: expected --conv-store");
    expect_error({"--conversational", "--chat-prefix-cache"}, "--conversational: expected no --chat-prefix-cache");
    expect_error({"--kv-type", "q8_0"}, "--kv-type q8_0: expected --flash-attn");
    EXPECT_TRUE(parse({"--kv-type", "q8_0", "--flash-attn"}).error.empty());
    expect_error({"--speculative", "dflash"}, "--speculative dflash: expected --draft-model");
    expect_error({"--draft-model", "d"}, "--draft-model: expected --speculative dflash, actual: no --speculative");
    expect_error({"--speculative", "pld", "--draft-sampling", "match"},
                 "--draft-sampling: expected --speculative dflash or mtp, actual --speculative pld");
    expect_error({"--speculative", "dflash", "--draft-model", "d", "--suffix-length", "tau"},
                 "--suffix-length: expected 'value' with --speculative dflash");
    expect_error({"--no-multi-speculation"}, "--no-multi-speculation: expected --speculative suffix");
    EXPECT_TRUE(parse({"--speculative", "suffix", "--no-multi-speculation"}).error.empty());
}

TEST(ServerOptions, EmbedRefusesGenerationFlags) {
    EXPECT_TRUE(parse({"--embed", "-m", "M", "-j", "P", "-c", "512", "--flash-attn", "-p", "1"}).error.empty());
    EXPECT_TRUE(parse({"--embed", "--kv-type", "f32"}).error.empty());
    expect_error({"--embed", "--slots", "2"}, "--embed: expected no --slots");
    expect_error({"--embed", "--kv-f16"}, "--embed: expected no --kv-f16");
    expect_error({"--embed", "--speculative"}, "--embed: expected no --speculative");
    expect_error({"--embed", "--pld-ngram", "3"}, "--embed: expected no --pld-ngram");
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
}
