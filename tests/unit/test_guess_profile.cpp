// The profile file of --tune guess-profile: what is written is read back, a wrong file is refused by field,
// a profile fits only the setup it was made for, and the draft sources guess by its prices.
#include <gtest/gtest.h>

#include "server/guess_profile.h"
#include "sampling/suffix_path_draft.h"

#include <cstdio>
#include <fstream>
#include <functional>
#include <string>

using namespace qinf::server;

namespace {

std::string temp(const std::string& name) { return ::testing::TempDir() + "guess_profile_" + name; }

GuessProfile streamed() {
    GuessProfile p;
    p.made_for = {"m1", "d1", "Apple M5 Pro", 16.0, false};
    p.note = "a test";
    for (int k = 0; k < 16; ++k) p.check_ms[static_cast<size_t>(k)] = k < 8 ? 34.0 + 9.5 * k : 100.5 + 27.0 * (k - 7);
    p.drafter_ms = 4.0;
    return p;
}

// The file with one piece of its text replaced.
std::string refusal(const std::string& from, const std::string& to) {
    const std::string path = temp("bad.json");
    write_guess_profile(path, streamed());
    std::string text;
    { std::ifstream in(path); text.assign(std::istreambuf_iterator<char>(in), {}); }
    const size_t at = text.find(from);
    EXPECT_NE(at, std::string::npos) << from;
    if (at == std::string::npos) return "";
    text.replace(at, from.size(), to);
    { std::ofstream out(path); out << text; }
    try { read_guess_profile(path); } catch (const std::exception& e) { return e.what(); }
    return "";
}

}  // namespace

TEST(GuessProfile, ReadsBackWhatWasWritten) {
    GuessProfile p = streamed();
    const std::string path = temp("ok.json");
    write_guess_profile(path, p);
    GuessProfile r = read_guess_profile(path);
    EXPECT_EQ(guess_profile_misfit(p.made_for, r.made_for), "");
    EXPECT_EQ(r.note, "a test");
    EXPECT_EQ(r.check_ms, p.check_ms);
    EXPECT_FALSE(r.drafter_accept.has_value());
    EXPECT_DOUBLE_EQ(r.prices().check_cost(1), 1.0);
    EXPECT_DOUBLE_EQ(r.prices().check_cost(8), 100.5 / 34.0);
    EXPECT_DOUBLE_EQ(r.drafter_cost(), 4.0 / 34.0);

    p.drafter_accept = qinf::kQwen4Dflash2Accept;
    write_guess_profile(path, p);
    r = read_guess_profile(path);
    ASSERT_TRUE(r.drafter_accept.has_value());
    for (int d = 0; d < 3; ++d)
        for (int b = 0; b < 7; ++b) EXPECT_FLOAT_EQ(r.drafter_accept->p[d][b], qinf::kQwen4Dflash2Accept.p[d][b]);
    EXPECT_FALSE(r.option_odds.has_value()) << "without them the guesses are rows";
}

TEST(GuessProfile, HoldsTheOddsOfSecondOptions) {
    GuessProfile p = streamed();
    auto& odds = p.option_odds.emplace();
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 4; ++b)
            for (int c = 0; c < 11; ++c) odds.p[a][b][c] = 0.00312f + 0.01f * static_cast<float>(a * 44 + b * 11 + c) / 2.0f;
    const std::string path = temp("odds.json");
    write_guess_profile(path, p);
    const GuessProfile r = read_guess_profile(path);
    ASSERT_TRUE(r.option_odds.has_value());
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 4; ++b)
            for (int c = 0; c < 11; ++c) EXPECT_NEAR(r.option_odds->p[a][b][c], odds.p[a][b][c], 1e-5);
    const std::string why = refusal("\"drafter_ms\"", "\"option_odds\": [[0.5]], \"drafter_ms\"");
    EXPECT_NE(why.find("option_odds"), std::string::npos) << why;
    EXPECT_NE(why.find("3 tables"), std::string::npos) << why;
}

TEST(GuessProfile, HoldsThePricesOfAPassOverTwoSlots) {
    GuessProfile p = streamed();
    EXPECT_FALSE(p.prices().has_shared());
    auto& ms = p.shared_check_ms.emplace();
    for (size_t i = 0; i < ms.size(); ++i) ms[i] = 51.0 + static_cast<double>(i);
    const std::string path = temp("shared.json");
    write_guess_profile(path, p);
    const auto prices = read_guess_profile(path).prices();
    ASSERT_TRUE(prices.has_shared());
    EXPECT_DOUBLE_EQ(prices.shared[2], 51.0 / 34.0);
    EXPECT_DOUBLE_EQ(prices.shared[16], 65.0 / 34.0);
    ms[3] = 1.0;
    write_guess_profile(path, p);
    try { read_guess_profile(path); FAIL(); } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("field 'shared_check_ms' [3] expected more than the entry before it (53), actual 1"), std::string::npos) << e.what();
    }
}

TEST(GuessProfile, RefusesAWrongFileByItsField) {
    const auto has = [](const std::string& text, const std::string& part) { EXPECT_NE(text.find(part), std::string::npos) << "'" << text << "' lacks '" << part << "'"; };
    has(refusal("qwenium-guess-profile", "other"), "field 'format' expected 'qwenium-guess-profile', actual 'other'");
    has(refusal("\"version\": 1", "\"version\": 2"), "field 'version' expected 1, actual 2");
    has(refusal("\"chip\"", "\"chips\""), "field 'chip' expected a string, actual missing");
    has(refusal("43.5", "33.0"), "field 'check_ms' [1] expected more than the entry before it (34), actual 33");
    has(refusal("43.5,", ""), "field 'check_ms' expected 16 numbers, actual 15");
    has(refusal("\"drafter_ms\": 4.0", "\"drafter_ms\": -1.0"), "field 'drafter_ms' expected 0 or more, actual -1");
    has(refusal("\"drafter_ms\"", "\"drafter_accept\": [[1]], \"drafter_ms\""), "field 'drafter_accept' expected 3 rows of 7 numbers");
    has(refusal("{", "["), "file expected JSON");
    try { read_guess_profile(temp("absent.json")); FAIL(); } catch (const std::exception& e) { has(e.what(), "file expected readable"); }
}

TEST(GuessProfile, FitsOnlyTheSetupItWasMadeFor) {
    const GuessSetup made = streamed().made_for;
    const auto misfit = [&](const std::function<void(GuessSetup&)>& change) { GuessSetup here = made; change(here); return guess_profile_misfit(made, here); };
    EXPECT_EQ(misfit([](GuessSetup&) {}), "");
    EXPECT_EQ(misfit([](GuessSetup& s) { s.model = "m2"; }), "model file expected m1, actual m2");
    EXPECT_EQ(misfit([](GuessSetup& s) { s.drafter = "d2"; }), "drafter expected d1, actual d2");
    EXPECT_EQ(misfit([](GuessSetup& s) { s.chip = "Apple M5 Ultra"; }), "chip expected Apple M5 Pro, actual Apple M5 Ultra");
    EXPECT_EQ(misfit([](GuessSetup& s) { s.expert_cache_gb = 0; s.short_list = true; }),
              "experts expected streamed with 16 GB, actual in memory; --short-list expected not given, actual given");
}

TEST(GuessProfile, AFingerprintTellsFilesApart) {
    const auto write = [](const std::string& path, const std::string& text) { std::ofstream(path, std::ios::binary) << text; return path; };
    std::string big(3u << 20, 'a'), end = big, front = big;
    end.back() = 'b';
    front[10] = 'b';
    const std::string a = gguf_file_fingerprint(write(temp("a"), big));
    EXPECT_EQ(a.size(), 16u);
    EXPECT_EQ(a, gguf_file_fingerprint(write(temp("a2"), big)));
    EXPECT_NE(a, gguf_file_fingerprint(write(temp("b"), end)));
    EXPECT_NE(a, gguf_file_fingerprint(write(temp("c"), front)));
    EXPECT_NE(a, gguf_file_fingerprint(write(temp("d"), big + "a")));
    EXPECT_NO_THROW(gguf_file_fingerprint(write(temp("e"), "tiny")));
    EXPECT_THROW(gguf_file_fingerprint(temp("none")), std::runtime_error);
}

// The same guesses, once at the built-in prices and once at dearer ones: the dearer, the fewer.
TEST(GuessProfile, DearerChecksMakeShorterGuesses) {
    const auto guessed = [](const qinf::draft_value::PriceList& prices, double drafter_cost) {
        static qinf::draft_value::AcceptTable copy{};
        qinf::SuffixPathConfig sc;
        sc.by_value = true;
        sc.table = &copy;
        sc.prices = &prices;
        qinf::HybridDraftConfig hc = qinf::HybridDraftConfig::for_dflash(false);
        hc.prices = &prices;
        hc.drafter_cost = drafter_cost;
        qinf::HybridDraft h(std::make_unique<qinf::SuffixPathDraft>(sc), [](uint32_t, int32_t) {
            return qinf::DrafterGuess{{1, 2, 3, 4, 5, 6, 7}, {0.96f, 0.9f, 0.9f, 0.8f, 0.8f, 0.6f, 0.6f}, {}, {}}; }, hc);
        const std::vector<int32_t> prompt{5, 6, 7}, out{8};
        const std::vector<float> none;
        return h.propose({prompt, out, none, 0, 3, 8}).size();
    };
    const GuessProfile p = streamed();
    const auto dear = p.prices();
    const size_t cheap = guessed(qinf::draft_value::kQwen4Prices, 0.2), few = guessed(dear, p.drafter_cost());
    EXPECT_GT(few, 0u);
    EXPECT_LT(few, cheap);
}
