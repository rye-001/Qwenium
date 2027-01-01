#include "guess_profile.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace qinf::server {

namespace {

using json = nlohmann::json;

constexpr const char* kFormat = "qwenium-guess-profile";
constexpr int         kVersion = 1;

[[noreturn]] void refuse(const std::string& path, const std::string& field, const std::string& expected, const std::string& actual) {
    throw std::runtime_error("guess profile '" + path + "': " + field + " expected " + expected + ", actual " + actual);
}

const json& need(const std::string& path, const json& from, const char* name, bool (json::*is)() const noexcept, const char* expected) {
    const auto it = from.find(name);
    if (it == from.end()) refuse(path, std::string("field '") + name + "'", expected, "missing");
    if (!((*it).*is)()) refuse(path, std::string("field '") + name + "'", expected, it->dump().substr(0, 60));
    return *it;
}

std::string number(double v) {
    std::ostringstream o;
    o << v;
    return o.str();
}

// An array of rising numbers above 0, exactly as many as `out` holds.
void read_rising(const std::string& path, const json& from, const char* name, double* out, size_t count) {
    const json& ms = need(path, from, name, &json::is_array, (std::to_string(count) + " numbers").c_str());
    if (ms.size() != count) refuse(path, std::string("field '") + name + "'", std::to_string(count) + " numbers", std::to_string(ms.size()));
    double before = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const std::string field = std::string("field '") + name + "' [" + std::to_string(i) + "]";
        if (!ms[i].is_number()) refuse(path, field, "a number", ms[i].dump().substr(0, 60));
        const double v = ms[i].get<double>();
        if (!(v > before) || !std::isfinite(v)) refuse(path, field, "more than the entry before it (" + number(before) + ")", number(v));
        out[i] = before = v;
    }
}

}  // namespace

draft_value::PriceList GuessProfile::prices() const {
    draft_value::PriceList p{};
    p.check[0] = 1.0;
    for (int k = 1; k <= draft_value::kMaxVerifyTokens; ++k) p.check[k] = check_ms[static_cast<size_t>(k - 1)] / check_ms[0];
    if (shared_check_ms)
        for (int k = 2; k <= draft_value::kMaxVerifyTokens; ++k) p.shared[k] = (*shared_check_ms)[static_cast<size_t>(k - 2)] / check_ms[0];
    return p;
}

GuessProfile read_guess_profile(const std::string& path) {
    std::ifstream in(path);
    if (!in) refuse(path, "file", "readable", "not");
    json j;
    try {
        in >> j;
    } catch (const std::exception& e) {
        refuse(path, "file", "JSON", e.what());
    }
    if (!j.is_object()) refuse(path, "file", "one JSON object", j.type_name());
    const std::string format = need(path, j, "format", &json::is_string, "a string").get<std::string>();
    if (format != kFormat) refuse(path, "field 'format'", std::string("'") + kFormat + "'", "'" + format + "'");
    const int version = need(path, j, "version", &json::is_number_integer, "a whole number").get<int>();
    if (version != kVersion) refuse(path, "field 'version'", std::to_string(kVersion), std::to_string(version));

    GuessProfile p;
    if (const auto it = j.find("note"); it != j.end() && it->is_string()) p.note = it->get<std::string>();
    const json& m = need(path, j, "made_for", &json::is_object, "an object");
    p.made_for.model           = need(path, m, "model", &json::is_string, "a string").get<std::string>();
    p.made_for.drafter         = need(path, m, "drafter", &json::is_string, "a string").get<std::string>();
    p.made_for.chip            = need(path, m, "chip", &json::is_string, "a string").get<std::string>();
    p.made_for.expert_cache_gb = need(path, m, "expert_cache_gb", &json::is_number, "a number").get<double>();
    p.made_for.short_list      = need(path, m, "short_list", &json::is_boolean, "true or false").get<bool>();

    read_rising(path, j, "check_ms", p.check_ms.data(), p.check_ms.size());
    if (j.contains("shared_check_ms")) read_rising(path, j, "shared_check_ms", p.shared_check_ms.emplace().data(), p.check_ms.size() - 1);
    p.drafter_ms = need(path, j, "drafter_ms", &json::is_number, "a number").get<double>();
    if (!(p.drafter_ms >= 0.0)) refuse(path, "field 'drafter_ms'", "0 or more", number(p.drafter_ms));

    if (const auto it = j.find("drafter_accept"); it != j.end()) {
        constexpr int D = DrafterAcceptTable::kDepths, P = DrafterAcceptTable::kProbs;
        DrafterAcceptTable t{};
        bool ok = it->is_array() && it->size() == D;
        for (int d = 0; ok && d < D; ++d) {
            ok = (*it)[d].is_array() && (*it)[d].size() == P;
            for (int b = 0; ok && b < P; ++b) {
                ok = (*it)[d][b].is_number() && (*it)[d][b].get<double>() > 0.0 && (*it)[d][b].get<double>() <= 1.0;
                if (ok) t.p[d][b] = (*it)[d][b].get<float>();
            }
        }
        if (!ok) refuse(path, "field 'drafter_accept'", "3 rows of 7 numbers above 0 and up to 1", it->dump().substr(0, 60));
        p.drafter_accept = t;
    }
    if (const auto it = j.find("option_odds"); it != j.end()) {
        OptionOdds t{};
        bool ok = it->is_array() && it->size() == OptionOdds::kPlaces;
        for (int a = 0; ok && a < OptionOdds::kPlaces; ++a) {
            ok = (*it)[a].is_array() && (*it)[a].size() == OptionOdds::kRanks;
            for (int b = 0; ok && b < OptionOdds::kRanks; ++b) {
                const json& row = (*it)[a][b];
                ok = row.is_array() && row.size() == OptionOdds::kProbs;
                for (int c = 0; ok && c < OptionOdds::kProbs; ++c) {
                    ok = row[c].is_number() && row[c].get<double>() > 0.0 && row[c].get<double>() < 1.0;
                    if (ok) t.p[a][b][c] = row[c].get<float>();
                }
            }
        }
        if (!ok) refuse(path, "field 'option_odds'", "3 tables of 4 rows of 11 numbers between 0 and 1", it->dump().substr(0, 60));
        p.option_odds = t;
    }
    return p;
}

void write_guess_profile(const std::string& path, const GuessProfile& p) {
    nlohmann::ordered_json j;
    j["format"] = kFormat;
    j["version"] = kVersion;
    if (!p.note.empty()) j["note"] = p.note;
    j["made_for"] = {{"model", p.made_for.model}, {"drafter", p.made_for.drafter}, {"chip", p.made_for.chip},
                     {"expert_cache_gb", p.made_for.expert_cache_gb}, {"short_list", p.made_for.short_list}};
    const auto rounded = [](double v) { return std::round(v * 1000.0) / 1000.0; };
    for (double v : p.check_ms) j["check_ms"].push_back(rounded(v));
    if (p.shared_check_ms)
        for (double v : *p.shared_check_ms) j["shared_check_ms"].push_back(rounded(v));
    j["drafter_ms"] = rounded(p.drafter_ms);
    if (p.drafter_accept)
        for (const auto& row : p.drafter_accept->p) {
            nlohmann::ordered_json r = nlohmann::ordered_json::array();
            for (float v : row) r.push_back(rounded(v));
            j["drafter_accept"].push_back(r);
        }
    if (p.option_odds)
        for (const auto& place : p.option_odds->p) {
            nlohmann::ordered_json rows = nlohmann::ordered_json::array();
            for (const auto& rank : place) {
                nlohmann::ordered_json r = nlohmann::ordered_json::array();
                for (float v : rank) r.push_back(std::clamp(std::round(v * 1e5) / 1e5, 1e-5, 1.0 - 1e-5));
                rows.push_back(r);
            }
            j["option_odds"].push_back(rows);
        }
    std::ofstream out(path);
    out << j.dump(2) << "\n";
    if (!out.flush()) throw std::runtime_error("guess profile '" + path + "': file expected writable, actual not");
}

std::string guess_profile_misfit(const GuessSetup& a, const GuessSetup& b) {
    std::string out;
    const auto differ = [&out](const char* field, const std::string& expected, const std::string& actual) {
        if (expected != actual) out += (out.empty() ? "" : "; ") + std::string(field) + " expected " + expected + ", actual " + actual;
    };
    const auto experts = [](double gb) { return gb > 0.0 ? "streamed with " + number(gb) + " GB" : std::string("in memory"); };
    differ("model file", a.model, b.model);
    differ("drafter", a.drafter, b.drafter);
    differ("chip", a.chip, b.chip);
    differ("experts", experts(a.expert_cache_gb), experts(b.expert_cache_gb));
    differ("--short-list", a.short_list ? "given" : "not given", b.short_list ? "given" : "not given");
    return out;
}

std::string gguf_file_fingerprint(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("fingerprint: file '" + path + "' expected readable, actual not");
    const int64_t size = static_cast<int64_t>(in.tellg());
    uint64_t h = 1469598103934665603ull;   // FNV-1a
    const auto add = [&h](const char* p, size_t n) {
        for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<uint8_t>(p[i])) * 1099511628211ull;
    };
    add(reinterpret_cast<const char*>(&size), sizeof(size));
    std::vector<char> part;
    const auto read = [&](int64_t from, int64_t n) {
        part.resize(static_cast<size_t>(n));
        in.seekg(from);
        if (!in.read(part.data(), n)) throw std::runtime_error("fingerprint: file '" + path + "' expected " + std::to_string(size) + " readable bytes, actual fewer");
        add(part.data(), part.size());
    };
    read(0, std::min<int64_t>(size, 1 << 20));
    const int64_t tail = std::min<int64_t>(size, 64 << 10);
    read(size - tail, tail);
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(h));
    return text;
}

std::string chip_name() {
#ifdef __APPLE__
    char name[128] = {};
    size_t len = sizeof(name) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", name, &len, nullptr, 0) == 0 && name[0]) return name;
#endif
    return "unknown";
}

}  // namespace qinf::server
