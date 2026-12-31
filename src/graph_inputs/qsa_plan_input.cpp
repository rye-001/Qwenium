#include "qsa_plan_input.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

namespace {

// The sizes a step with room to grow is built for (make_qsa_plan, spare_step).
// span: each slot's first and last row of the step.
struct RoomySizes { uint32_t n_new, n_pool; };
RoomySizes roomy_sizes(uint32_t n_new, uint32_t n_pool, uint32_t kpool, uint32_t top_blocks, uint32_t spare_step,
                       const std::map<uint32_t, std::pair<uint32_t, uint32_t>>& span)
{
    if (spare_step == 0 || n_pool < top_blocks) return {n_new, n_pool};
    uint32_t most_new = 0;
    for (const auto& [slot, rows] : span) most_new += (rows.second - rows.first + kpool) / kpool;   // ceil(rows / kpool)
    return {most_new, (n_pool + spare_step - 1) / spare_step * spare_step};
}

}  // namespace

QsaPlanShape make_qsa_plan_shape(const std::vector<uint32_t>& slot_of,
                                 const std::vector<uint32_t>& row_of,
                                 uint32_t n_ctx_max, uint32_t kpool,
                                 uint32_t top_blocks, uint32_t n_pos,
                                 uint32_t spare_step)
{
    if (slot_of.size() != row_of.size() || slot_of.empty())
        throw std::runtime_error("make_qsa_plan_shape: slot_of/row_of expected equal, non-zero sizes, actual " +
                                 std::to_string(slot_of.size()) + "/" + std::to_string(row_of.size()));
    if (kpool < 2) throw std::runtime_error("make_qsa_plan_shape: kpool expected >= 2, actual " + std::to_string(kpool));

    QsaPlanShape p;
    p.kpool    = kpool;
    p.n_tokens = static_cast<uint32_t>(slot_of.size());
    p.n_pos    = n_pos;

    // Per slot (first-seen order): this step's first and last row. The same
    // validation as make_qsa_plan, so a bad step fails the same way here.
    std::vector<uint32_t> slots;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> span;
    for (uint32_t t = 0; t < p.n_tokens; ++t) {
        const uint32_t s = slot_of[t], r = row_of[t];
        if (r >= n_ctx_max)
            throw std::runtime_error("make_qsa_plan_shape: row expected < n_ctx_max (" + std::to_string(n_ctx_max) +
                                     "), actual " + std::to_string(r) + " (slot " + std::to_string(s) + ")");
        auto it = span.find(s);
        if (it == span.end()) { span[s] = {r, r}; slots.push_back(s); continue; }
        if (r != it->second.second + 1)
            throw std::runtime_error("make_qsa_plan_shape: rows of slot " + std::to_string(s) +
                                     " expected consecutive, actual " + std::to_string(it->second.second) +
                                     " then " + std::to_string(r));
        it->second.second = r;
    }
    for (uint32_t s : slots) {
        const auto [first, last] = span[s];
        const uint32_t n_blocks = (last + 1) / kpool;
        for (uint32_t b = first / kpool; b < n_blocks; ++b)
            if ((b + 1) * kpool - 1 >= first) ++p.n_new;
        p.n_pool += n_blocks;
    }
    const RoomySizes roomy = roomy_sizes(p.n_new, p.n_pool, kpool, top_blocks, spare_step, span);
    p.n_new  = roomy.n_new;
    p.n_pool = roomy.n_pool;
    p.n_top = std::min(p.n_pool, top_blocks);
    const uint32_t base = p.n_top * kpool + (kpool - 1);
    p.tail_len = (kpool - 1) + (QsaStepPlan::kRowPad - base % QsaStepPlan::kRowPad) % QsaStepPlan::kRowPad;
    return p;
}

QsaStepPlan make_qsa_plan(const std::vector<uint32_t>& slot_of,
                          const std::vector<uint32_t>& row_of,
                          uint32_t n_ctx_max, uint32_t kpool,
                          uint32_t top_blocks, uint32_t n_pos,
                          uint32_t spare_step)
{
    const uint32_t n_slots = slot_of.empty() ? 1 : *std::max_element(slot_of.begin(), slot_of.end()) + 1;
    return make_qsa_plan(slot_of, row_of, SlotRows::equal(n_slots, n_ctx_max, n_ctx_max), kpool, top_blocks, n_pos, spare_step);
}

QsaStepPlan make_qsa_plan(const std::vector<uint32_t>& slot_of,
                          const std::vector<uint32_t>& row_of,
                          const SlotRows& rows, uint32_t kpool,
                          uint32_t top_blocks, uint32_t n_pos,
                          uint32_t spare_step)
{
    const uint32_t n_ctx_max = rows.n_ctx_max;
    if (slot_of.size() != row_of.size() || slot_of.empty())
        throw std::runtime_error("make_qsa_plan: slot_of/row_of expected equal, non-zero sizes, actual " +
                                 std::to_string(slot_of.size()) + "/" + std::to_string(row_of.size()));
    if (kpool < 2) throw std::runtime_error("make_qsa_plan: kpool expected >= 2, actual " + std::to_string(kpool));

    QsaStepPlan p;
    p.kpool    = kpool;
    p.n_tokens = static_cast<uint32_t>(slot_of.size());
    p.n_pos    = n_pos;
    const uint32_t T = p.n_tokens;
    p.rows_version = rows.version;
    for (uint32_t s : slot_of)
        if (s >= rows.n_slots())
            throw std::runtime_error("make_qsa_plan: slot expected < " + std::to_string(rows.n_slots()) + ", actual " + std::to_string(s));
    auto abs_row = [&](uint32_t s, uint32_t r) { return rows.first[s] + r; };

    // Per slot: this step's first and last row (slots in first-seen order).
    std::vector<uint32_t> slots;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> span;   // slot → [first, last]
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t s = slot_of[t], r = row_of[t];
        if (r >= n_ctx_max)
            throw std::runtime_error("make_qsa_plan: row expected < n_ctx_max (" + std::to_string(n_ctx_max) +
                                     "), actual " + std::to_string(r) + " (slot " + std::to_string(s) + ")");
        auto it = span.find(s);
        if (it == span.end()) { span[s] = {r, r}; slots.push_back(s); continue; }
        if (r != it->second.second + 1)
            throw std::runtime_error("make_qsa_plan: rows of slot " + std::to_string(s) +
                                     " expected consecutive, actual " + std::to_string(it->second.second) +
                                     " then " + std::to_string(r));
        it->second.second = r;
    }

    for (uint32_t s : slots)
        if (p.misfit < 0 && span[s].second >= rows.room[s]) p.misfit = static_cast<int32_t>(s);

    p.step_rows.resize(T);
    for (uint32_t t = 0; t < T; ++t) p.step_rows[t] = abs_row(slot_of[t], row_of[t]);

    std::vector<int32_t> new_first;   // each new block's first row inside its slot
    // New blocks (completed by a row of this step) and the scored blocks
    // (every complete block of these slots once the step has run).
    std::map<uint32_t, uint32_t> pool_base;   // slot → index of its first scored block
    for (uint32_t s : slots) {
        const auto [first, last] = span[s];
        const uint32_t n_blocks = (last + 1) / kpool;
        for (uint32_t b = first / kpool; b < n_blocks; ++b) {
            if ((b + 1) * kpool - 1 < first) continue;   // completed before this step
            for (uint32_t k = 0; k < kpool; ++k) p.new_members.push_back(static_cast<int32_t>(abs_row(s, b * kpool + k)));
            p.new_rep.push_back(abs_row(s, b * kpool + kpool - 1));
            new_first.push_back(static_cast<int32_t>(b * kpool));
            ++p.n_new;
        }
        pool_base[s] = p.n_pool;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            p.pool_rep.push_back(static_cast<int32_t>(abs_row(s, b * kpool + kpool - 1)));
            for (uint32_t k = 0; k < kpool; ++k) p.pool_members.push_back(static_cast<int32_t>(abs_row(s, b * kpool + k)));
            ++p.n_pool;
        }
    }
    // Room to grow: surplus new blocks and masked spare blocks, all naming the first scored block.
    const RoomySizes roomy = roomy_sizes(p.n_new, p.n_pool, kpool, top_blocks, spare_step, span);
    if (p.n_new < roomy.n_new) {
        // A slot is one short of its most blocks exactly when the step ends inside a block. The surplus
        // key goes to that open block's last row. A context that ends inside the block cuts the row off;
        // the block then never completes, so its last existing row will do.
        for (uint32_t s : slots) {
            const auto [first, last] = span[s];
            const uint32_t most = (last - first + kpool) / kpool, done = (last + 1) / kpool - first / kpool;
            if (done >= most) continue;
            for (uint32_t k = 0; k < kpool; ++k) p.new_members.push_back(p.pool_members[k]);
            p.new_rep.push_back(abs_row(s, std::min((last + 1) / kpool * kpool + kpool - 1, n_ctx_max - 1)));
            new_first.push_back(0);
            ++p.n_new;
        }
        if (p.n_new != roomy.n_new)
            throw std::runtime_error("make_qsa_plan: new blocks with room expected " + std::to_string(roomy.n_new) +
                                     ", actual " + std::to_string(p.n_new));
    }
    for (; p.n_pool < roomy.n_pool; ++p.n_pool) {
        p.pool_rep.push_back(p.pool_rep[0]);
        for (uint32_t k = 0; k < kpool; ++k) p.pool_members.push_back(p.pool_members[k]);
    }
    if (slots.size() == 1 && p.n_pool > 0 && rows.first[slots[0]] + static_cast<int64_t>(p.n_pool) * kpool <= rows.total())
        p.pool_first = rows.first[slots[0]] + kpool - 1;
    // First-member positions, component-major (text: every component = row).
    p.new_pos.assign(static_cast<size_t>(n_pos) * p.n_new, 0);
    for (uint32_t i = 0; i < p.n_new; ++i) {
        for (uint32_t c = 0; c < n_pos; ++c) p.new_pos[static_cast<size_t>(c) * p.n_new + i] = new_first[i];
    }
    p.n_top = std::min(p.n_pool, top_blocks);
    {
        const uint32_t base = p.n_top * kpool + (kpool - 1);
        p.tail_len = (kpool - 1) + (QsaStepPlan::kRowPad - base % QsaStepPlan::kRowPad) % QsaStepPlan::kRowPad;
    }

    const uint16_t keep = ggml_fp32_to_fp16(0.0f);
    const uint16_t drop = ggml_fp32_to_fp16(-INFINITY);

    p.pool_mask.assign(static_cast<size_t>(p.n_pool) * T, drop);
    p.tail_rows.assign(static_cast<size_t>(p.tail_len) * T, 0);
    p.tail_mask.assign(static_cast<size_t>(p.tail_len) * T, -INFINITY);
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t s = slot_of[t], r = row_of[t];
        const uint32_t nv = (r + 1) / kpool;                 // visible complete blocks
        for (uint32_t b = 0; b < nv; ++b) p.pool_mask[static_cast<size_t>(t) * p.n_pool + pool_base[s] + b] = keep;
        const uint32_t n_tail = (r + 1) % kpool;             // own partial block, incl. the token
        for (uint32_t k = 0; k < p.tail_len; ++k) {
            const size_t i = static_cast<size_t>(t) * p.tail_len + k;
            if (k < n_tail) { p.tail_rows[i] = static_cast<int32_t>(abs_row(s, r - k)); p.tail_mask[i] = 0.0f; }
            else            { p.tail_rows[i] = static_cast<int32_t>(abs_row(s, r)); }   // a valid row, masked
        }
    }
    return p;
}

void name_open_rows(QsaStepPlan& p, uint32_t row0)
{
    const uint32_t T = p.n_tokens;
    bool one_run = T > 0 && p.step_rows.size() == T && p.step_rows.front() >= static_cast<int64_t>(row0);
    for (uint32_t t = 1; one_run && t < T; ++t) one_run = p.step_rows[t] == p.step_rows[0] + t;
    if (!one_run)
        throw std::runtime_error("name_open_rows: parameter 'plan' expected the consecutive rows of one slot from row " +
                                 std::to_string(row0) + " on, actual " + std::to_string(p.step_rows.size()) + " rows for " +
                                 std::to_string(T) + " tokens" +
                                 (p.step_rows.empty() ? "" : ", table rows " + std::to_string(p.step_rows.front()) + " to " +
                                                             std::to_string(p.step_rows.back())));
    p.slot_first = p.step_rows.front() - row0;
    p.n_kv       = row0 + T;
    p.open_rows.assign(static_cast<size_t>(p.n_kv) * T, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t r = row0 + t, n_open = (r + 1) % p.kpool;   // as the tail rows of make_qsa_plan
        for (uint32_t k = 0; k < n_open; ++k) p.open_rows[static_cast<size_t>(t) * p.n_kv + r - k] = 1.0f;
    }
}

void QsaPlanInput::set_input(const StepContext& step)
{
    if (recompute_) {
        if (!step.slots || !step.tokens)
            throw std::runtime_error("QsaPlanInput: slot 'qsa_step_rows' expected a decode StepContext with slots, "
                                     "actual " + std::string(step.slots ? "no tokens" : "no slots"));
        std::vector<uint32_t> row_of(step.slots->size());
        for (size_t r = 0; r < row_of.size(); ++r) row_of[r] = static_cast<uint32_t>(step.row_kv(r));
        plan_ = params_.rows
            ? make_qsa_plan(*step.slots, row_of, *params_.rows, params_.kpool, params_.top_blocks, params_.n_pos, params_.spare_step)
            : make_qsa_plan(*step.slots, row_of, params_.n_ctx_max, params_.kpool, params_.top_blocks, params_.n_pos, params_.spare_step);
    }
    if (params_.rows && params_.rows->version != built_version_)
        throw std::runtime_error("QsaPlanInput: slot 'qsa_step_rows' expected a graph built for layout " +
                                 std::to_string(params_.rows->version) + " of the slots' rows, actual " + std::to_string(built_version_));
    if (plan_.misfit >= 0)
        throw std::runtime_error("QsaPlanInput: slot 'qsa_step_rows' expected rows inside their slot's room, actual: slot " +
                                 std::to_string(plan_.misfit) + " writes past its end");
    if (recompute_ && plan_.pool_first != params_.pool_first)
        throw std::runtime_error("QsaPlanInput: slot 'qsa_pool_rep' expected pooled keys from table row " +
                                 std::to_string(params_.pool_first) + " on, as the graph reads them (-1 = by row list), actual " +
                                 std::to_string(plan_.pool_first));
    auto put = [&](const char* slot, int type, const void* data, size_t bytes) {
        if (bytes == 0) return;
        ggml_tensor* t = require_tensor(step, slot, type);
        if (ggml_nbytes(t) != bytes)
            throw std::runtime_error(std::string("QsaPlanInput: slot '") + slot + "' expected " +
                                     std::to_string(ggml_nbytes(t)) + " bytes, actual " + std::to_string(bytes));
        ggml_backend_tensor_set(t, data, 0, bytes);
    };
    const QsaStepPlan& p = plan_;
    put("qsa_step_rows",    GGML_TYPE_I64, p.step_rows.data(),    p.step_rows.size() * 8);
    put("qsa_tail_rows",    GGML_TYPE_I32, p.tail_rows.data(),    p.tail_rows.size() * 4);
    put("qsa_tail_mask",    GGML_TYPE_F32, p.tail_mask.data(),    p.tail_mask.size() * 4);
    put("qsa_open_rows",    GGML_TYPE_F32, p.open_rows.data(),    p.open_rows.size() * 4);
    if (p.n_new > 0) {
        put("qsa_new_members", GGML_TYPE_I32, p.new_members.data(), p.new_members.size() * 4);
        put("qsa_new_rep",     GGML_TYPE_I64, p.new_rep.data(),     p.new_rep.size() * 8);
        put("qsa_new_pos",     GGML_TYPE_I32, p.new_pos.data(),     p.new_pos.size() * 4);
    }
    if (p.n_pool > 0) {
        if (p.pool_first < 0) put("qsa_pool_rep", GGML_TYPE_I32, p.pool_rep.data(), p.pool_rep.size() * 4);
        put("qsa_pool_members", GGML_TYPE_I32, p.pool_members.data(), p.pool_members.size() * 4);
        put("qsa_pool_mask",    GGML_TYPE_F16, p.pool_mask.data(),    p.pool_mask.size() * 2);
    }
}
