// request_trace.cpp — see request_trace.h.

#include "request_trace.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace qinf::request_trace {

std::vector<uint64_t> prefix_block_hashes(const std::vector<int32_t>& tokens,
                                                 size_t n, size_t block) {
    std::vector<uint64_t> out;
    uint64_t h = 1469598103934665603ull;
    n = std::min(n, tokens.size());
    for (size_t i = 0; i < n; ++i) {
        const uint32_t v = static_cast<uint32_t>(tokens[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= (v >> (8 * b)) & 0xffu;
            h *= 1099511628211ull;
        }
        if (block > 0 && (i + 1) % block == 0) out.push_back(h);
    }
    return out;
}

uint64_t prompt_hash(const std::vector<int32_t>& tokens, size_t n) {
    const auto all = prefix_block_hashes(tokens, std::min(n, tokens.size()),
                                         std::min(n, tokens.size()));
    return all.empty() ? 0 : all.back();
}

std::string trace_float(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", static_cast<double>(v));
    return buf;
}

std::string format_trace_line(const TraceLine& t) {
    auto hex = [](uint64_t v) {
        static const char* d = "0123456789abcdef";
        std::string s(16, '0');
        for (int i = 15; i >= 0; --i) { s[static_cast<size_t>(i)] = d[v & 0xf]; v >>= 4; }
        return s;
    };
    std::string o = "{\"t_ms\":" + std::to_string(t.t_ms) +
        ",\"slot\":" + std::to_string(t.slot) +
        ",\"route\":\"" + t.route + "\"" +
        ",\"finish\":\"" + t.finish + "\"" +
        ",\"where\":\"" + t.where + "\"" +
        ",\"prompt\":" + std::to_string(t.prompt) +
        ",\"reused\":" + std::to_string(t.reused) +
        ",\"closest_slot\":" + std::to_string(t.closest_slot) +
        ",\"closest_matched\":" + std::to_string(t.closest_matched) +
        ",\"closest_checkpoint\":" + std::to_string(t.closest_checkpoint) +
        ",\"max_tokens\":" + std::to_string(t.max_tokens) +
        ",\"generated\":" + std::to_string(t.generated) +
        ",\"queue_ms\":" + std::to_string(t.queue_ms) +
        ",\"prefill_ms\":" + std::to_string(t.prefill_ms) +
        ",\"decode_ms\":" + std::to_string(t.decode_ms) +
        ",\"total_ms\":" + std::to_string(t.total_ms) +
        ",\"drafted_steps\":" + std::to_string(t.drafted_steps) +
        ",\"undrafted_steps\":" + std::to_string(t.undrafted_steps) +
        ",\"tokens_drafted\":" + std::to_string(t.tokens_drafted) +
        ",\"tokens_accepted\":" + std::to_string(t.tokens_accepted) +
        ",\"multi_slot_passes\":" + std::to_string(t.multi_slot_passes) +
        (t.drafter ? ",\"drafter_steps\":" + std::to_string(t.drafter_steps) +
                     ",\"drafter_drafted\":" + std::to_string(t.drafter_drafted) +
                     ",\"drafter_accepted\":" + std::to_string(t.drafter_accepted)
                   : std::string()) +
        ",\"grammar\":" + (t.grammar ? "true" : "false") +
        ",\"temperature\":" + trace_float(t.temperature) +
        ",\"top_k\":" + std::to_string(t.top_k) +
        ",\"top_p\":" + trace_float(t.top_p) +
        ",\"min_p\":" + trace_float(t.min_p) +
        ",\"block\":" + std::to_string(kTraceBlock) +
        ",\"prompt_hash\":\"" + hex(t.prompt_hash) + "\"" +
        ",\"prefix_hashes\":[";
    for (size_t i = 0; i < t.prefix_hashes.size(); ++i)
        o += (i ? ",\"" : "\"") + hex(t.prefix_hashes[i]) + "\"";
    o += "],\"stop_positions\":[";
    for (size_t i = 0; i < t.stop_positions.size(); ++i)
        o += (i ? "," : "") + std::to_string(t.stop_positions[i]);
    o += "]}";
    return o;
}

TraceLine make_trace_line(const InferenceRequest& req, int slot_id, size_t prompt_n,
                          const std::vector<int32_t>& context_tokens, int generated,
                          const char* where, bool drafter,
                          const std::function<bool(int)>& is_stop_token) {
    using namespace std::chrono;
    const auto now = steady_clock::now();
    const auto ms = [](steady_clock::duration d) {
        return static_cast<long long>(duration_cast<milliseconds>(d).count());
    };
    const size_t pn = std::min(prompt_n, context_tokens.size());
    const bool started = req.started_at.time_since_epoch().count() != 0;
    TraceLine t;
    t.total_ms = ms(now - (started ? req.started_at : req.submitted_at));
    t.t_ms = static_cast<long long>(duration_cast<milliseconds>(
                 system_clock::now().time_since_epoch()).count()) - t.total_ms;
    t.slot = slot_id;
    t.route = req.trace.route;
    t.finish = req.finish_reason;
    t.where = where;
    t.prompt = pn;
    t.reused = req.trace.reused;
    t.closest_slot = req.trace.closest_slot;
    t.closest_matched = req.trace.closest_matched;
    t.closest_checkpoint = req.trace.closest_checkpoint;
    t.max_tokens = req.max_tokens;
    t.generated = generated;
    t.queue_ms = started ? ms(req.started_at - req.submitted_at) : 0;
    // A request refused after it started (e.g. prompt too large) never
    // prefilled: prefilled_at is unset, and the difference would be a
    // large negative number.
    const bool prefilled = req.trace.prefilled_at.time_since_epoch().count() != 0;
    t.prefill_ms = (started && prefilled) ? ms(req.trace.prefilled_at - req.started_at) : 0;
    t.decode_ms = prefilled ? ms(now - req.trace.prefilled_at) : 0;
    t.drafted_steps = req.trace.drafted_steps;
    t.undrafted_steps = req.trace.undrafted_steps;
    t.tokens_drafted = req.trace.tokens_drafted;
    t.tokens_accepted = req.trace.tokens_accepted;
    t.multi_slot_passes = req.trace.multi_slot_passes;
    t.drafter = drafter;
    t.drafter_steps = req.trace.drafter_steps;
    t.drafter_drafted = req.trace.drafter_drafted;
    t.drafter_accepted = req.trace.drafter_accepted;
    t.grammar = !req.grammar.empty();
    t.temperature = req.temperature;
    t.top_k = req.top_k;
    t.top_p = req.top_p;
    t.min_p = req.min_p;
    t.prefix_hashes = prefix_block_hashes(context_tokens, pn, kTraceBlock);
    t.prompt_hash = prompt_hash(context_tokens, pn);
    if (is_stop_token)
        for (size_t i = 0; i < pn; ++i)
            if (is_stop_token(context_tokens[i])) t.stop_positions.push_back(i);
    return t;
}

void append_trace_line(const std::string& path, const TraceLine& line) {
    std::ofstream out(path, std::ios::app);
    if (out) out << format_trace_line(line) << "\n";
    if (!out)
        std::cerr << "[request-trace] error: slot " << line.slot
                  << ": expected an appendable file, actual '"
                  << path << "' failed; request not traced"
                  << std::endl;
}

void write_token_log(const std::string& path, const Slot& slot) {
    std::ofstream out(path, std::ios::app);
    if (!out) {
        throw std::runtime_error(
            "write_token_log: token_log_path expected an appendable file, actual '"
            + path + "' (slot " + std::to_string(slot.slot_id) + ")");
    }
    const auto& req = *slot.request;
    const size_t pn = std::min(slot.prompt_n, slot.context_tokens.size());
    out << "{\"slot\":" << slot.slot_id
        << ",\"finish_reason\":\"" << req.finish_reason << "\""
        << ",\"n_prompt\":" << pn
        << ",\"n_generated\":" << slot.generated_ids.size()
        << ",\"max_tokens\":" << req.max_tokens
        << ",\"grammar\":" << (req.grammar.empty() ? "false" : "true")
        << ",\"prompt\":[";
    for (size_t i = 0; i < pn; ++i) out << (i ? "," : "") << slot.context_tokens[i];
    out << "],\"generated\":[";
    for (size_t i = 0; i < slot.generated_ids.size(); ++i)
        out << (i ? "," : "") << slot.generated_ids[i];
    out << "]}\n";
}

}  // namespace qinf::request_trace
