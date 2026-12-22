// inference_server.cpp — see inference_server.h.

#include "inference_server.h"

#include <climits>

namespace qinf {

InferenceServer::InferenceServer(const Config& config)
: config_(config), slots_(config.max_slots),
      slot_resident_tokens_(config.max_slots),
      slot_keep_score_(config.max_slots, 0),
      slot_released_at_(config.max_slots, std::chrono::steady_clock::now()),
      slot_ckpts_(config.max_slots) {
    if (config.prefill_decode_steps > kMaxPrefillDecodeSteps)
        throw std::invalid_argument(
            "parameter 'prefill_decode_steps': expected 0 (by time share) or an integer in [1, " +
            std::to_string(kMaxPrefillDecodeSteps) + "], actual " +
            std::to_string(config.prefill_decode_steps));
    if (!(config.prefill_decode_share > 0.0 && config.prefill_decode_share < 1.0))
        throw std::invalid_argument(
            "parameter 'prefill_decode_share': expected a number in (0, 1), actual " +
            std::to_string(config.prefill_decode_share));
    if (config.slot_checkpoints < 1 ||
        config.slot_checkpoints > slot_ckpt::Policy::kMaxCap)
        throw std::invalid_argument(
            "parameter 'slot_checkpoints': expected an integer in [1, " +
            std::to_string(slot_ckpt::Policy::kMaxCap) + "], actual " +
            std::to_string(config.slot_checkpoints));
    slot_conversation_.resize(config.max_slots);
    for (int i = 0; i < config.max_slots; ++i) {
        slots_[i].slot_id = i;
    }
}

void InferenceServer::set_copy_speculate_batch(CopySpeculateBatchFunc fn, size_t max_slots) {
    copy_speculate_batch_ = std::move(fn);
    copy_batch_max_slots_ = max_slots;
}

void InferenceServer::set_conv_store(std::shared_ptr<session::ConvStore> store, ConvCaptureFunc capture,
                    ConvLoadFunc load) {
    if (!store) return;
    store_ = std::make_unique<SlotStore>(
        std::move(store), std::move(capture), std::move(load), slots_.size(),
        SlotStore::Options{config_.conv_store_min_gain, config_.conv_store_min_new,
                           config_.conv_store_hold_tokens, config_.conv_store_hold_idle,
                           config_.awake_clock},
        stats_, [this] { return failure().has_value(); });
}

void InferenceServer::set_prompt_checkpoint(CheckpointedPrefillFunc prefill, RewindSlotFunc rewind,
                           DropCheckpointFunc drop) {
    checkpointed_prefill_ = std::move(prefill);
    rewind_slot_ = std::move(rewind);
    drop_checkpoint_ = std::move(drop);
}

void InferenceServer::set_slot_fork(ForkSlotFunc fork, SaveBoundaryFunc save_boundary, bool kv_only) {
    fork_slot_ = std::move(fork);
    save_boundary_ = std::move(save_boundary);
    fork_kv_only_ = kv_only;
}

void InferenceServer::set_turn_text(TurnTextFunc text, int32_t turn_start) {
    turn_text_ = std::move(text);
    turn_start_ = turn_start;
}

bool InferenceServer::tail_is_verbatim_loop(const std::vector<int32_t>& v, size_t begin) {
    const size_t end = v.size();
    if (end < begin + kLoopMinSpan) return false;
    const size_t n = end - begin;
    for (size_t p = 1; p <= kLoopMaxPeriod; ++p) {
        const size_t span = std::max(kLoopMinSpan, kLoopMinRepeats * p);
        if (n < span) break;  // larger periods need even more tokens
        // v[i] == v[i - p] for the last span - p positions <=> the last
        // `span` tokens are one block of p repeated span / p times.
        size_t i = end;
        const size_t stop = end - (span - p);
        while (i > stop && v[i - 1] == v[i - 1 - p]) --i;
        if (i == stop) return true;
    }
    return false;
}

InferenceServer::ConvRoute InferenceServer::classify_conversation_request(
        bool mode_on, bool wants_create, bool has_continue_id,
        bool id_known, bool kv_resident, bool continuable) {
    const bool wants_conv = wants_create || has_continue_id;
    if (!mode_on) return wants_conv ? ConvRoute::FailModeOff : ConvRoute::Stateless;
    if (wants_create) return ConvRoute::Create;
    if (!has_continue_id) return ConvRoute::Stateless;
    if (!id_known) return ConvRoute::FailUnknown;
    if (!continuable) return ConvRoute::FailNotContinuable;
    return kv_resident ? ConvRoute::ContinueWarm : ConvRoute::ContinueRebuild;
}

bool InferenceServer::submit(std::shared_ptr<InferenceRequest> req) {
    if (const auto why = failure()) {
        req->error_status = 503;
        req->error_message = *why;
        return false;
    }
    if (config_.max_queue_depth > 0 && request_queue_.size() >= (size_t)config_.max_queue_depth) {
        return false;  // Queue full, reject
    }
    req->submitted_at = std::chrono::steady_clock::now();
    if (!request_queue_.push(req)) {
        // Closed: the loop has ended. failure() again, for a loop that died
        // since the check above.
        req->error_status = 503;
        req->error_message = failure().value_or("server is shutting down");
        return false;
    }
    stats_.requests_received++;
    return true;
}

std::future<int> InferenceServer::clear_conversation(const std::string& id) {
    return enqueue_control(
        ControlOp{ControlOp::Type::ClearConversation, id, std::promise<int>()});
}

std::future<int> InferenceServer::clear_all_conversations() {
    return enqueue_control(
        ControlOp{ControlOp::Type::ClearAll, std::string(), std::promise<int>()});
}

std::optional<std::string> InferenceServer::failure() const {
    {
        std::lock_guard<std::mutex> lock(failure_mutex_);
        if (!loop_error_.empty()) return loop_error_;
    }
    if (const auto cause = engine::backend_latched_cause())
        return "the GPU backend failed: " + *cause + "; restart the server";
    // --expert-cache-gb: a read of expert weights failed. The cache may hold a partial
    // expert, so like a dead backend this does not recover (engine/expert_read_latch.h).
    if (const auto cause = engine::expert_read_error())
        return "an expert read failed: " + *cause + "; restart the server";
    return std::nullopt;
}

void InferenceServer::run() {
    try {
        run_loop();
        running_ = false;
        if (store_) store_->flush_all();
        fail_unfinished("server is shutting down");
    } catch (const std::exception& e) {
        std::cerr << "[inference] fatal: " << e.what()
                  << "\n[inference] the inference loop has stopped; "
                     "restart the server" << std::endl;
        running_ = false;
        std::string why = std::string("the inference loop stopped: ") + e.what() +
                          "; restart the server";
        {
            // Before the queue closes, so a refused submit() can read it.
            std::lock_guard<std::mutex> lock(failure_mutex_);
            loop_error_ = why;
        }
        if (store_) store_->flush_all();   // held nodes are finished copies: still good
        fail_unfinished(why);
    }
}

void InferenceServer::fail_unfinished(const std::string& why) {
    auto fail = [&](const std::shared_ptr<InferenceRequest>& req, int slot_id) {
        if (!req || req->token_queue->finished()) return;
        req->error_status = 503;  // the request was fine; the server is going away
        fail_request(req, why, slot_id, "shutdown");
    };
    for (const auto& req : request_queue_.close()) fail(req, -1);
    for (int slot_id : active_slot_ids_)
        fail(slots_[slot_id].request, slot_id);
    for (int slot_id : prefilling_ids_)
        fail(slots_[slot_id].request, slot_id);
    fail(assigning_, -1);
}

void InferenceServer::run_loop() {
    running_ = true;
    while (!stop_requested_) {
        // 0. Apply any queued clear/flush control ops (from HTTP threads).
        process_control_ops();
        // Held store nodes of idle slots; the idle wait below returns every
        // 100 ms, so this runs on a quiet server too.
        if (store_) store_->flush_idle([this](int i) { return slots_[i].busy(); });

        // 1. Assign pending requests to free slots
        assign_requests_to_slots();

        // 2. If nothing active or prefilling, wait for requests
        if (active_slot_ids_.empty() && prefilling_ids_.empty()) {
            auto req = request_queue_.pop_or_wait(std::chrono::milliseconds(100));
            if (req) {
                if (req->cancelled) finish_cancelled_queued(req);
                else assign_counted(req);
            }
            continue;
        }

        // 3. One prefill chunk (shortest remaining first), then the decoding
        //    slots' turn: a long prefill no longer holds them for its whole
        //    length. With nothing prefilling, one batched decode step.
        if (!prefilling_ids_.empty()) {
            const auto chunk_start = config_.awake_clock();
            prefill_step();
            decode_between_chunks(config_.awake_clock() - chunk_start);
        } else if (!active_slot_ids_.empty()) {
            decode_step();
        }
    }
}

void InferenceServer::decode_between_chunks(std::chrono::nanoseconds chunk_time) {
    const size_t fixed = config_.prefill_decode_steps;
    const double share = config_.prefill_decode_share;
    const auto due = std::chrono::duration_cast<std::chrono::nanoseconds>(
        chunk_time * (share / (1.0 - share)));
    const auto start = config_.awake_clock();
    size_t steps = 0;
    while (!active_slot_ids_.empty() && !stop_requested_) {
        decode_step();
        ++steps;
        if (fixed ? steps >= fixed
                  : steps >= kMaxSharedDecodeSteps || config_.awake_clock() - start >= due)
            break;
    }
}

void InferenceServer::assign_requests_to_slots() {
    std::shared_ptr<InferenceRequest> req;
    while (busy_slot_count() < (size_t)config_.max_slots && request_queue_.try_pop(req)) {
        if (req->cancelled) {
            finish_cancelled_queued(req);
            continue;
        }
        assign_counted(req);
    }
}

void InferenceServer::assign_counted(std::shared_ptr<InferenceRequest> req) {
    stats_.active_slots = busy_slot_count() + 1;
    assign_to_slot(std::move(req));
    refresh_active_stat();
}

void InferenceServer::note_cold_eviction(int slot_id) {
    if (slot_resident_tokens_[static_cast<size_t>(slot_id)].empty()) return;
    eviction_clock_ = std::max(eviction_clock_,
                               slot_keep_score_[static_cast<size_t>(slot_id)]);
}

int InferenceServer::find_free_slot() {
    // With the chat cache on, idle slots hold warm prefixes: take the
    // cheapest one to lose (cold_slot_pick), not simply the first.
    if (config_.chat_prefix_cache)
        return slot_choice::cold_slot_pick(slot_resident_tokens_, slot_active_flags(), slot_keep_score_);
    for (int i = 0; i < config_.max_slots; ++i) {
        if (!slots_[i].busy()) return i;
    }
    return -1;
}

void InferenceServer::keep_prior_age(int slot_id) {
    const auto& age = slots_[slot_id].prior_age;
    if (!age) return;
    slot_keep_score_[slot_id] = age->first;
    slot_released_at_[slot_id] = age->second;
}

bool InferenceServer::use_conversation_slot(const InferenceRequest& req, std::vector<int32_t>& tokens,
                           int& slot_id, size_t& lcp, bool& rewind) {
    if (!turn_text_ || !raw_tokenize_ || !get_cache_pos_) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const auto ms = [&t0] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    compaction::Request ask;
    compaction::split_turns(tokens, turn_start_, turn_text_, ask.turns);
    ask.user_parts = req.compaction_user_parts;
    std::vector<compaction::Slot> held;
    std::vector<size_t> held_at(slots_.size(), 0);
    size_t read = 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
        const bool busy = slots_[i].busy();
        const std::vector<int32_t>& stream = busy ? slots_[i].context_tokens : slot_resident_tokens_[i];
        if (stream.empty() || !slot_conversation_[i].empty()) continue;
        compaction::Slot s;
        s.id = static_cast<int>(i);
        s.busy = busy;
        s.n_tokens = stream.size();
        compaction::split_turns(stream, turn_start_, turn_text_, s.turns, &s.turn_begin);
        read += stream.size();
        held_at[i] = held.size();
        held.push_back(std::move(s));
    }
    compaction::Limits lim;
    lim.capacity = config_.max_context > 0 ? static_cast<size_t>(config_.max_context - 1) : SIZE_MAX / 2;
    lim.tail_tokens = raw_tokenize_(compaction::instruction_tail(ask, "<|im_end|>\n")).size() + 2;
    lim.reserve = std::min(static_cast<size_t>(std::max(req.max_tokens, 1)), kCompactionReplyReserve);
    const compaction::Match found = compaction::match(ask, held, lim);
    const auto today = [&](const std::string& why) {
        std::cout << "[fast-compaction] cold request of " << tokens.size() << " tokens served as sent: "
                  << why << " (" << held.size() << " slot(s), " << read << " tokens read in "
                  << ms() << " ms)" << std::endl;
        return false;
    };
    if (found.cuts.empty()) return today(found.reason);

    // Of equivalent slots, the one with a saved state nearest its cut.
    const slot_ckpt::Policy pol = checkpoint_policy();
    compaction::Cut best;
    size_t at = 0;
    for (const compaction::Cut& c : found.cuts) {
        const size_t n = slot_resident_tokens_[c.slot].size();
        const size_t p = c.tokens >= n ? n
            : slot_ckpt::deepest_at_or_below(slot_ckpt::restorable_positions(slot_ckpts_[c.slot], pol), c.tokens);
        if (p > at) { at = p; best = c; }
    }
    if (at == 0)
        return today("slot " + std::to_string(found.cuts[0].slot) + " holds the conversation but no saved state at or below " +
                     std::to_string(found.cuts[0].tokens) + " tokens");
    const std::vector<int32_t>& res = slot_resident_tokens_[best.slot];
    const std::vector<int32_t> tail = raw_tokenize_(
        compaction::instruction_tail(ask, held[held_at[best.slot]].turns[best.turns - 1]));
    std::vector<int32_t> next(res.begin(), res.begin() + static_cast<long>(best.tokens));
    next.insert(next.end(), tail.begin(), tail.end());
    const size_t reread = next.size() - at;
    const size_t back = best.tokens - std::min(at, best.tokens);
    std::string from = "its end";
    if (at != res.size())
        for (const slot_ckpt::Entry& e : slot_ckpts_[best.slot])
            if (e.pos == at) from = std::string("its ") + slot_ckpt::role_name(e.roles) + " checkpoint";
    if (reread >= tokens.size())
        return today("slot " + std::to_string(best.slot) + " holds the conversation but its nearest saved state is " +
                     std::to_string(back) + " tokens before the cut: " + std::to_string(reread) + " to read");
    std::cout << "[fast-compaction] cold request of " << tokens.size() << " tokens answered from slot="
              << best.slot << ": keeps " << best.tokens << " of its " << res.size() << " tokens, appends "
              << tail.size() << "; resumes at " << from << ", " << at << " (" << back
              << " tokens before the cut), reads " << reread << " (" << held.size() << " slot(s), "
              << read << " tokens read in " << ms() << " ms)" << std::endl;
    slot_id = best.slot;
    lcp = at;
    rewind = at != res.size();
    tokens = std::move(next);
    return true;
}

bool InferenceServer::is_warm_text_request(const InferenceRequest& req) const {
    return config_.chat_prefix_cache && req.image_bytes.empty() &&
           !(cached_text_prefill_ && !req.cacheable_prefix_text.empty());
}

void InferenceServer::release_slot_kv(int slot_id) {
    Slot& slot = slots_[slot_id];
    // GreedyDual-Size keep score: the eviction clock plus this slot's
    // rebuild cost, the tokens it holds (see cold_slot_pick).
    slot_keep_score_[slot_id] = eviction_clock_ + slot.context_tokens.size();
    slot_released_at_[slot_id] = std::chrono::steady_clock::now();
    keep_prior_age(slot_id);
    // Conversational slot (--conversational): snapshot the turn into the
    // conversation log + closer and KEEP the KV live + bound (warm for the
    // next turn) instead of the transparent retain/clear below.
    if (!slot_conversation_[slot_id].empty()) {
        release_conversation_turn(slot_id);
        return;
    }
    if (slot.request && is_warm_text_request(*slot.request) && !failure()) {
        // Retain EXACTLY the tokens the KV materialized. context_tokens holds
        // the full prompt + every generated token, but the FINAL sampled
        // token is never fed back into the KV (generation stops on it), and a
        // leading BOS the prefill prepends is not in context_tokens. So the
        // materialized BOS-free length is get_cache_pos - bos; truncate to it
        // to keep the invariant get_cache_pos == bos + resident.size(). A
        // resident longer than the KV would make the next turn's suffix
        // prefill start one position late (a skipped token = corruption).
        const int mat = get_cache_pos_
            ? get_cache_pos_(slot_id) : static_cast<int>(slot.context_tokens.size());
        const int bos = kv_bos_count_ >= 0 ? kv_bos_count_ : 0;
        int keep = mat - bos;
        if (keep < 0) keep = 0;
        if (keep > static_cast<int>(slot.context_tokens.size()))
            keep = static_cast<int>(slot.context_tokens.size());
        slot_resident_tokens_[slot_id].assign(
            slot.context_tokens.begin(), slot.context_tokens.begin() + keep);
        // The store's node up to here, the reply included. Only when the KV
        // ends exactly there (the recurrent state is then that of these
        // tokens), and never after a failed step.
        if (store_ && get_cache_pos_ && mat - bos == keep && keep > 0 &&
            slot.request->finish_reason != "error")
            store_->save(slot_id, slot_resident_tokens_[slot_id], static_cast<size_t>(keep), /*request_end=*/true);
    } else if (clear_slot_) {
        clear_slot_(slot_id);
        forget_checkpoints(slot_id);
    }
}

void InferenceServer::clear_retained_if_any(int slot_id) {
    // A conversation may own this slot's KV; unbind it (its log survives in
    // the registry → it falls back to ContinueRebuild) before the pos-0
    // prefill steals the slot.
    const bool bound = !slot_conversation_[slot_id].empty();
    if (bound) {
        auto it = conversations_.find(slot_conversation_[slot_id]);
        if (it != conversations_.end()) it->second.slot = -1;
        slot_conversation_[slot_id].clear();
    }
    if (bound || !slot_resident_tokens_[slot_id].empty()) {
        if (clear_slot_) clear_slot_(slot_id);
        slot_resident_tokens_[slot_id].clear();
        forget_checkpoints(slot_id);
    }
}

slot_ckpt::Policy InferenceServer::checkpoint_policy() const {
    slot_ckpt::Policy p;
    p.cap = fork_kv_only_ ? 1 : config_.slot_checkpoints;
    p.tail = kCheckpointTail;
    return p;
}

void InferenceServer::forget_checkpoints(int slot_id) {
    for (const slot_ckpt::Entry& e : slot_ckpts_[slot_id]) drop_checkpoint_at(slot_id, e.pos);
    slot_ckpts_[slot_id].clear();
}

size_t InferenceServer::prompt_end_len(size_t slot_id) const {
    return slot_id < slot_ckpts_.size()
        ? slot_ckpt::newest_with_role(slot_ckpts_[slot_id], slot_ckpt::kPromptEnd) : 0;
}

slot_ckpt::Marks InferenceServer::prompt_marks(const std::vector<int32_t>& tokens) const {
    const slot_ckpt::Policy pol = checkpoint_policy();
    if (pol.legacy() || !is_stop_token_) return {};
    std::vector<size_t> stops;
    for (size_t i = 0; i < tokens.size(); ++i)
        if (is_stop_token_(tokens[i])) stops.push_back(i);
    return slot_ckpt::marks_from_stops(stops, pol);
}

int InferenceServer::warm_prefill(int slot_id, const std::vector<int32_t>& part, int start_pos,
                 size_t done, const slot_ckpt::Marks& marks, bool* deferred) {
    const slot_ckpt::Policy pol = checkpoint_policy();
    auto& ents = slot_ckpts_[slot_id];
    const size_t n = done + part.size();
    const bool interleave = deferred && interleave_active();
    if (!checkpointed_prefill_ || !rewind_slot_ || n <= kCheckpointTail) {
        // No checkpoint is taken: the legacy pair forgets its old prompt end
        // (it described the previous prompt).
        if (pol.legacy()) strip_role(slot_id, slot_ckpt::kPromptEnd);
        if (interleave) {
            begin_deferred(slot_id, part, start_pos, done, {}, nullptr);
            *deferred = true;
            return 0;
        }
        return prefill_(slot_id, part, start_pos);
    }
    slot_ckpt::Plan plan = slot_ckpt::plan_prefill(ents, done, n, marks.system_end, pol,
                                                   marks.opening_end, marks.last_msg);
    for (size_t pos : plan.drop) drop_checkpoint_at(slot_id, pos);
    if (interleave) {
        begin_deferred(slot_id, part, start_pos, done, plan.save, &plan);
        *deferred = true;
        return 0;
    }
    CheckpointedPrefill r;
    try {
        r = checkpointed_prefill_(slot_id, part, start_pos, done, plan.save);
    } catch (...) {
        forget_checkpoints(slot_id);   // the set no longer matches what was saved
        throw;
    }
    commit_plan(slot_id, plan, r.saved_at);
    return r.first_token;
}

void InferenceServer::commit_plan(int slot_id, slot_ckpt::Plan& plan, const std::vector<size_t>& saved_at) {
    const slot_ckpt::Policy pol = checkpoint_policy();
    for (size_t pos : plan.save) {
        if (std::find(saved_at.begin(), saved_at.end(), pos) != saved_at.end()) continue;
        plan.entries.erase(std::remove_if(plan.entries.begin(), plan.entries.end(),
            [&](const slot_ckpt::Entry& e) { return e.pos == pos; }), plan.entries.end());
    }
    for (size_t pos : saved_at)
        if (std::find(plan.save.begin(), plan.save.end(), pos) == plan.save.end())
            slot_ckpt::add_role(plan.entries, pos, slot_ckpt::kPromptEnd);
    auto& ents = slot_ckpts_[slot_id];
    ents = plan.entries;
    if (!pol.legacy())
        for (size_t pos : slot_ckpt::evict(ents, pol.cap)) drop_checkpoint_at(slot_id, pos);
}

void InferenceServer::begin_deferred(int slot_id, const std::vector<int32_t>& part, int start_pos, size_t done,
                    const std::vector<size_t>& cuts, const slot_ckpt::Plan* plan) {
    std::unique_ptr<PrefillJob> job;
    try {
        job = prefill_begin_(slot_id, part, start_pos, done, cuts);
    } catch (...) {
        forget_checkpoints(slot_id);
        throw;
    }
    if (!job)
        throw std::runtime_error("slot " + std::to_string(slot_id) +
            ": prefill_begin expected a job, actual: null (server wiring error)");
    Slot& slot = slots_[slot_id];
    slot.pf = std::make_unique<PendingPrefill>();
    slot.pf->job = std::move(job);
    slot.pf->last_stored = done;
    if (plan) { slot.pf->plan_valid = true; slot.pf->plan = *plan; }
}

void InferenceServer::conv_save_point(int slot_id) {
    Slot& slot = slots_[slot_id];
    if (!store_ || !is_warm_text_request(*slot.request)) return;
    const size_t at = slot.pf->job->resident_tokens();
    if (at == 0 || at <= slot.pf->last_stored || at > slot.context_tokens.size()) return;
    const auto& save = slot.pf->plan.save;
    bool planned = slot.pf->plan_valid && std::find(save.begin(), save.end(), at) != save.end();
    // A last-message point is a RAM point for the next side request or retry;
    // a node on disk for it would add a 66 MB state per prompt for nothing.
    bool shared = false;
    if (planned)
        for (const slot_ckpt::Entry& e : slot.pf->plan.entries) {
            if (e.pos != at) continue;
            if (e.roles == slot_ckpt::kLastMsg) planned = false;
            shared = (e.roles & (slot_ckpt::kSystemEnd | slot_ckpt::kOpeningEnd)) != 0;
        }
    if (!planned && at < slot.pf->last_stored + config_.conv_store_step) return;
    store_->save(slot_id, slot.context_tokens, at, /*request_end=*/false, shared);
    slot.pf->last_stored = at;
}

std::unique_ptr<PrefillJob> InferenceServer::conv_start_suffix(int slot_id, size_t at,
                                              const std::vector<int32_t>& prompt) {
    const int pos = get_cache_pos_(slot_id);
    kv_bos_count_ = pos - static_cast<int>(at);
    const std::vector<int32_t> suffix(prompt.begin() + static_cast<long>(at), prompt.end());
    note_reuse_boundary(slot_id, at);
    const slot_ckpt::Marks marks = prompt_marks(prompt);
    slot_ckpt::Plan plan = slot_ckpt::plan_prefill(slot_ckpts_[slot_id], at, prompt.size(),
                                                   marks.system_end, checkpoint_policy(),
                                                   marks.opening_end, marks.last_msg);
    for (size_t p : plan.drop) drop_checkpoint_at(slot_id, p);
    std::unique_ptr<PrefillJob> job = prefill_begin_(slot_id, suffix, pos, at, plan.save);
    if (!job)
        throw std::runtime_error("slot " + std::to_string(slot_id) +
            ": prefill_begin expected a job, actual: null (server wiring error)");
    Slot& slot = slots_[slot_id];
    slot.pf->plan_valid = true;
    slot.pf->plan = std::move(plan);
    slot.pf->last_stored = at;
    return job;
}

void InferenceServer::strip_role(int slot_id, unsigned role) {
    auto& ents = slot_ckpts_[slot_id];
    for (slot_ckpt::Entry& e : ents) e.roles &= ~role;
    for (const slot_ckpt::Entry& e : ents)
        if (e.roles == 0) drop_checkpoint_at(slot_id, e.pos);
    ents.erase(std::remove_if(ents.begin(), ents.end(),
        [](const slot_ckpt::Entry& e) { return e.roles == 0; }), ents.end());
}

void InferenceServer::activate_slot(int slot_id, std::shared_ptr<InferenceRequest> req,
                   std::vector<int32_t>&& tokens, int first_token) {
    auto& slot = slots_[slot_id];
    slot.request = req;
    slot.context_tokens = std::move(tokens);
    slot.prompt_n = slot.context_tokens.size();
    slot.last_token = first_token;
    req->trace.prefilled_at = std::chrono::steady_clock::now();
    // One line per prompt: its token count, not its text (the rendered
    // prompt can be ~150 KB and carries the client's content).
    std::cout << "[server-prompt] slot=" << slot_id
              << " prompt_tokens=" << slot.prompt_n
              << " max_tokens=" << req->max_tokens << std::endl;
    slot.tokens_generated = 1;
    slot.active = true;
    active_slot_ids_.insert(slot_id);
    refresh_active_stat();

    if (deliver_token(slot, first_token)) {
        end_request(slot, Outcome::Delivered, "first-token");
        release_slot_kv(slot_id);
        slots_[slot_id].reset();
        active_slot_ids_.erase(slot_id);
        refresh_active_stat();
    }
}

std::vector<InferenceServer::ForkSource> InferenceServer::fork_sources() const {
    std::vector<ForkSource> out(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        const Slot& sl = slots_[i];
        if (!sl.active || !sl.request || !slot_conversation_[i].empty() ||
            !is_warm_text_request(*sl.request))
            continue;
        out[i].stream = &sl.context_tokens;
        out[i].len = std::min(sl.prompt_n, sl.context_tokens.size());
        out[i].prompt_end = slot_ckpt::newest_with_role(slot_ckpts_[i], slot_ckpt::kPromptEnd);
        out[i].reuse_boundary = slot_ckpt::newest_with_role(slot_ckpts_[i], slot_ckpt::kBoundary);
        if (!checkpoint_policy().legacy())
            out[i].checkpoints = slot_ckpt::positions_of(slot_ckpts_[i]);
    }
    return out;
}

void InferenceServer::note_reuse_boundary(int slot_id, size_t at) {
    const slot_ckpt::Policy pol = checkpoint_policy();
    if (!config_.slot_fork || !fork_slot_ || fork_kv_only_ || !save_boundary_ || at == 0) {
        if (pol.legacy()) strip_role(slot_id, slot_ckpt::kBoundary);  // the old one is replaced
        return;
    }
    std::vector<size_t> drop;
    const bool save = slot_ckpt::plan_boundary(slot_ckpts_[slot_id], at, pol, drop);
    for (size_t pos : drop) drop_checkpoint_at(slot_id, pos);
    if (save) save_boundary_(slot_id, at);
}

std::vector<char> InferenceServer::slot_active_flags() const {
    std::vector<char> a(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) a[i] = slots_[i].busy() ? 1 : 0;
    return a;
}

void InferenceServer::fail_request(const std::shared_ptr<InferenceRequest>& req,
                  const std::string& message, int slot_id,
                  const char* where) {
    req->error_message = message;
    end_request(req, Outcome::Failed, where, slot_id);
}

void InferenceServer::name_failure(InferenceRequest& req) const {
    if (const auto why = failure()) {
        req.error_message = *why;
        req.error_status = 503;
    }
}

std::string InferenceServer::mint_conversation_id() {
    return "conv_" + std::to_string(conv_rng_()) + "_" +
           std::to_string(conv_rng_());
}

void InferenceServer::release_conversation_turn(int slot_id) {
    Slot& slot = slots_[slot_id];
    auto it = conversations_.find(slot_conversation_[slot_id]);
    if (it == conversations_.end()) return;  // shouldn't happen
    Conversation& c = it->second;
    const int mat = get_cache_pos_ ? get_cache_pos_(slot_id)
                                   : static_cast<int>(slot.context_tokens.size());
    const int bos = kv_bos_count_ >= 0 ? kv_bos_count_ : 0;
    int keep = mat - bos;
    if (keep < 0) keep = 0;
    if (keep > static_cast<int>(slot.context_tokens.size()))
        keep = static_cast<int>(slot.context_tokens.size());
    c.log.assign(slot.context_tokens.begin(),
                 slot.context_tokens.begin() + keep);
    c.last_closer = slot.end_token;  // clean closer (stop token) or -1
    c.slot = slot_id;                // stays bound; KV not cleared
    c.last_used = std::chrono::steady_clock::now();
}

std::future<int> InferenceServer::enqueue_control(ControlOp op) {
    auto f = op.result.get_future();
    { std::lock_guard<std::mutex> lock(control_mutex_); control_queue_.push(std::move(op)); }
    return f;
}

void InferenceServer::process_control_ops() {
    std::queue<ControlOp> ops;
    { std::lock_guard<std::mutex> lock(control_mutex_); std::swap(ops, control_queue_); }
    while (!ops.empty()) {
        ControlOp op = std::move(ops.front()); ops.pop();
        const int r = (op.type == ControlOp::Type::ClearAll)
            ? do_clear_all_conversations() : do_clear_conversation(op.id);
        op.result.set_value(r);
    }
}

int InferenceServer::do_clear_conversation(const std::string& id) {
    auto it = conversations_.find(id);
    if (it == conversations_.end()) return -1;
    const int slot = it->second.slot;
    if (slot >= 0) {
        if (!slots_[slot].busy() && clear_slot_) clear_slot_(slot);
        slot_conversation_[slot].clear();
    }
    conversations_.erase(it);
    return 1;
}

int InferenceServer::do_clear_all_conversations() {
    const int n = static_cast<int>(conversations_.size());
    for (int i = 0; i < config_.max_slots; ++i) {
        if (slot_conversation_[i].empty()) continue;
        if (!slots_[i].busy() && clear_slot_) clear_slot_(i);
        slot_conversation_[i].clear();
    }
    conversations_.clear();
    return n;
}

int InferenceServer::pick_slot_for_conversation() {
    int clean = -1, transparent = -1, lru_conv = -1;
    std::chrono::steady_clock::time_point lru_time =
        std::chrono::steady_clock::time_point::max();
    for (int i = 0; i < config_.max_slots; ++i) {
        if (slots_[i].busy()) continue;
        const bool bound = !slot_conversation_[i].empty();
        if (!bound && slot_resident_tokens_[i].empty()) { clean = i; break; }
        if (!bound) { if (transparent < 0) transparent = i; continue; }
        auto it = conversations_.find(slot_conversation_[i]);
        const auto t = (it != conversations_.end())
            ? it->second.last_used
            : std::chrono::steady_clock::time_point::min();
        if (t < lru_time) { lru_time = t; lru_conv = i; }
    }
    const int chosen = clean >= 0 ? clean
                     : (transparent >= 0 ? transparent : lru_conv);
    if (chosen < 0) return -1;
    if (!slot_conversation_[chosen].empty()) {  // evict the prior owner
        auto it = conversations_.find(slot_conversation_[chosen]);
        if (it != conversations_.end()) it->second.slot = -1;
        slot_conversation_[chosen].clear();
    }
    slot_resident_tokens_[chosen].clear();
    forget_checkpoints(chosen);
    return chosen;
}

void InferenceServer::assign_conversational_slot(std::shared_ptr<InferenceRequest> req) {
    const std::string cid = req->conversation_id;
    const bool wants_create = (cid == kNewConversation);
    const bool has_continue_id = !cid.empty() && !wants_create;

    Conversation* conv = nullptr;
    bool id_known = false, kv_resident = false, continuable = false;
    if (has_continue_id) {
        auto it = conversations_.find(cid);
        if (it != conversations_.end()) {
            conv = &it->second;
            id_known = true;
            kv_resident = (conv->slot >= 0 && !slots_[conv->slot].busy());
            continuable = (conv->last_closer >= 0);
        }
    }

    const ConvRoute route = classify_conversation_request(
        config_.conversational, wants_create, has_continue_id,
        id_known, kv_resident, continuable);
    switch (route) {
        case ConvRoute::FailModeOff:
            return fail_request(req, "field 'conversation_id': conversational "
                "mode is not enabled on this server (start it with "
                "--conversational)");
        case ConvRoute::FailUnknown:
            return fail_request(req, "field 'conversation_id': unknown "
                "conversation '" + cid + "'; resend the full history with no "
                "conversation_id to start a new one");
        case ConvRoute::FailNotContinuable:
            return fail_request(req, "field 'conversation_id': conversation '" +
                cid + "' did not end on a turn boundary (last turn hit a length "
                "or stop limit); resend the full history to continue");
        case ConvRoute::Stateless:
            return;  // unreachable: callers delegate only non-empty ids
        case ConvRoute::Create:
        case ConvRoute::ContinueWarm:
        case ConvRoute::ContinueRebuild:
            break;
    }
    const bool warm = (route == ConvRoute::ContinueWarm);

    // Render → this turn's tokens (chat-completions is pre-templated).
    std::vector<int32_t> turn_tokens = (req->skip_template && raw_tokenize_)
        ? raw_tokenize_(req->prompt) : tokenize_(req->prompt);

    const int slot_id = warm ? conv->slot : pick_slot_for_conversation();
    if (slot_id < 0)  // every slot active (run loop shouldn't allow it)
        return fail_request(req, "internal error: no free slot available");

    req->started_at = std::chrono::steady_clock::now();
    req->started_awake = config_.awake_clock();
    if (prepare_slot_) {
        try { prepare_slot_(slot_id, *req); }
        catch (const std::exception& e) { return fail_request(req, e.what()); }
    }

    // Build the prefill stream (fed now) and the full BOS-free stream the KV
    // will hold. Warm appends [closer]+turn at the engine position; create and
    // rebuild prefill the whole thing at pos 0.
    std::vector<int32_t> prefill_tokens, tokens;
    int prefill_pos = 0;
    if (warm) {
        if (!get_cache_pos_)
            return fail_request(req, "slot " + std::to_string(slot_id) +
                ": '--conversational': expected a get_cache_pos callback, "
                "actual: none (server wiring error)");
        if (conv->last_closer >= 0) prefill_tokens.push_back(conv->last_closer);
        prefill_tokens.insert(prefill_tokens.end(),
                              turn_tokens.begin(), turn_tokens.end());
        prefill_pos = get_cache_pos_(slot_id);
        tokens = conv->log;
        tokens.insert(tokens.end(), prefill_tokens.begin(), prefill_tokens.end());
    } else {  // Create or ContinueRebuild
        if (conv) {  // Rebuild: replay the log + its closer, then this turn
            tokens = conv->log;
            if (conv->last_closer >= 0) tokens.push_back(conv->last_closer);
        }
        tokens.insert(tokens.end(), turn_tokens.begin(), turn_tokens.end());
        prefill_tokens = tokens;
        prefill_pos = 0;
    }

    req->prompt_tokens = static_cast<int>(tokens.size());
    // One row is kept for the reply: a prompt that fills the context would
    // be prefilled in full and fail on the first decode row. The CLI uses
    // the same bound (src/cli/prompt_budget.h).
    if (config_.max_context > 0 && req->prompt_tokens >= config_.max_context)
        return fail_request(req, "slot " + std::to_string(slot_id) +
            ": prompt too large; expected: <= " +
            std::to_string(config_.max_context - 1) + " tokens, actual: " +
            std::to_string(req->prompt_tokens));

    if (prefill_pos == 0 && clear_slot_) clear_slot_(slot_id);  // reset KV+recurrent
    const int first_token = prefill_(slot_id, prefill_tokens, prefill_pos);
    if (prefill_pos == 0 && get_cache_pos_ && kv_bos_count_ < 0)
        kv_bos_count_ = get_cache_pos_(slot_id) -
                        static_cast<int>(prefill_tokens.size());

    // Bind the slot to the conversation (create mints + returns the id).
    const std::string id = wants_create ? mint_conversation_id() : cid;
    if (wants_create) req->conversation_id = id;  // OUTPUT: returned to client
    Conversation& centry = conversations_[id];
    centry.slot = slot_id;
    centry.last_used = std::chrono::steady_clock::now();
    slot_conversation_[slot_id] = id;

    req->trace.route = "conversational";
    req->trace.reused = tokens.size() - prefill_tokens.size();
    charge(*req, req->started_awake);
    activate_slot(slot_id, req, std::move(tokens), first_token);
}

void InferenceServer::park_prefilling(int slot_id, std::shared_ptr<InferenceRequest> req,
                     std::vector<int32_t>&& tokens, bool observe_bos) {
    Slot& slot = slots_[slot_id];
    slot.request = std::move(req);
    slot.prompt_n = tokens.size();
    slot.context_tokens = std::move(tokens);
    slot.tokens_generated = 0;
    slot.prefilling = true;
    slot.pf->observe_bos = observe_bos;
    slot.pf->order = prefill_order_++;
    prefilling_ids_.insert(slot_id);
    refresh_active_stat();
}

void InferenceServer::end_prefill_early(int slot_id) {
    Slot& slot = slots_[slot_id];
    const size_t have = keepable_prefill_tokens(slot_id);
    if (have == 0) {
        abort_prefill(slot_id);
        return;
    }
    if (slot.pf->plan_valid) commit_plan(slot_id, slot.pf->plan, slot.pf->job->saved_at());
    for (size_t pos : slot_ckpt::trim_above(slot_ckpts_[slot_id], have))
        drop_checkpoint_at(slot_id, pos);
    slot_resident_tokens_[slot_id].assign(
        slot.context_tokens.begin(), slot.context_tokens.begin() + static_cast<long>(have));
    if (store_) store_->save(slot_id, slot_resident_tokens_[slot_id], have, /*request_end=*/true);
    slot_keep_score_[slot_id] = eviction_clock_ + have;   // as release_slot_kv
    slot_released_at_[slot_id] = std::chrono::steady_clock::now();
    keep_prior_age(slot_id);
    std::cout << "[chat-cache] KEPT slot=" << slot_id << ": " << have << " of "
              << slot.context_tokens.size() << " prompt tokens after a "
              << slot.request->finish_reason << " prefill" << std::endl;
    prefilling_ids_.erase(slot_id);
    slot.reset();
    refresh_active_stat();
}

size_t InferenceServer::keepable_prefill_tokens(int slot_id) {
    const Slot& slot = slots_[slot_id];
    if (failure() || !is_warm_text_request(*slot.request) || !get_cache_pos_) return 0;
    const size_t have = slot.pf->job->resident_tokens();
    if (have == 0 || have > slot.context_tokens.size()) return 0;
    // The warm path appends at get_cache_pos == bos + resident: check it
    // here, a slot off by one would corrupt the next reply.
    const int pos = get_cache_pos_(slot_id);
    const int bos = kv_bos_count_ >= 0 ? kv_bos_count_
                                       : (slot.pf->observe_bos ? pos - static_cast<int>(have) : 0);
    if (bos < 0 || bos > 1 || pos != bos + static_cast<int>(have)) {
        std::cerr << "[chat-cache] error: slot " << slot_id
                  << ": kept prefill: KV position expected " << std::max(bos, 0) + static_cast<int>(have)
                  << ", actual " << pos << "; slot cleared" << std::endl;
        return 0;
    }
    kv_bos_count_ = bos;
    return have;
}

void InferenceServer::abort_prefill(int slot_id) {
    if (clear_slot_) clear_slot_(slot_id);
    slot_resident_tokens_[slot_id].clear();
    forget_checkpoints(slot_id);
    prefilling_ids_.erase(slot_id);
    slots_[slot_id].reset();
    refresh_active_stat();
}

void InferenceServer::prefill_step() {
    for (int id : std::vector<int>(prefilling_ids_.begin(), prefilling_ids_.end())) {
        Slot& slot = slots_[id];
        if (slot.request->cancelled) {
            end_request(slot, Outcome::Cancelled, "cancelled-prefill");
            end_prefill_early(id);
        } else if (request_timed_out(*slot.request)) {
            end_request(slot, Outcome::TimedOut, "timeout-prefill");
            end_prefill_early(id);
        }
    }
    if (prefilling_ids_.empty()) return;
    std::vector<slot_choice::PrefillCandidate> cands;
    for (int pid : prefilling_ids_)
        cands.push_back({pid, slots_[pid].pf->job->remaining_tokens(), slots_[pid].pf->order});
    const int id = slot_choice::prefill_pick(cands);
    Slot& slot = slots_[id];
    bool done = false;
    const auto chunk_start = config_.awake_clock();
    try {
        done = slot.pf->job->step();
        slot.pf->chunks++;
        if (!done) conv_save_point(id);
        charge(*slot.request, chunk_start);
    } catch (const session::ConvStoreError& e) {
        // A damaged node: drop it and its descendants, and serve the request
        // again without it.
        charge(*slot.request, chunk_start);
        std::shared_ptr<InferenceRequest> req = slot.request;
        store_->load_failed(id, e.what());
        abort_prefill(id);
        assign_to_slot(std::move(req));
        return;
    } catch (const std::exception& e) {
        charge(*slot.request, chunk_start);
        slot.request->error_message = e.what();
        end_request(slot, Outcome::Failed, "prefill-error");
        abort_prefill(id);
        return;
    }
    if (done) finish_prefill(id);
}

void InferenceServer::finish_prefill(int slot_id) {
    Slot& slot = slots_[slot_id];
    const int first_token = slot.pf->job->first_token();
    if (slot.pf->plan_valid) commit_plan(slot_id, slot.pf->plan, slot.pf->job->saved_at());
    if (slot.pf->observe_bos && get_cache_pos_ && kv_bos_count_ < 0)
        kv_bos_count_ = get_cache_pos_(slot_id) - static_cast<int>(slot.context_tokens.size());
    std::shared_ptr<InferenceRequest> req = slot.request;
    std::vector<int32_t> tokens = std::move(slot.context_tokens);
    slot.pf.reset();
    slot.prefilling = false;
    prefilling_ids_.erase(slot_id);
    activate_slot(slot_id, req, std::move(tokens), first_token);
}

void InferenceServer::assign_to_slot(std::shared_ptr<InferenceRequest> req) {
    assigning_ = req;
    place_request(std::move(req));
    assigning_.reset();
}

slot_choice::PlacementInput InferenceServer::placement_input(const InferenceRequest& req, bool warm_text,
                                            const std::vector<int32_t>& warm_tokens) const {
    slot_choice::PlacementInput in;
    in.image = !req.image_bytes.empty();
    in.cached_text = cached_text_prefill_ && !req.cacheable_prefix_text.empty();
    in.warm_text = warm_text;
    in.cache_on = config_.chat_prefix_cache;
    in.residents = &slot_resident_tokens_;
    in.active = slot_active_flags();
    in.keep_score = &slot_keep_score_;
    if (!warm_text) return in;
    in.tokens = &warm_tokens;
    const slot_ckpt::Policy ckpt_policy = checkpoint_policy();
    const auto now = std::chrono::steady_clock::now();
    for (size_t i = 0; i < slots_.size(); ++i) {
        in.checkpoint_sets.push_back(slot_ckpt::restorable_positions(slot_ckpts_[i], ckpt_policy));
        in.prompt_ends.push_back(prompt_end_len(i));
        in.idle_s.push_back(std::chrono::duration<double>(now - slot_released_at_[i]).count());
    }
    if (config_.slot_fork && fork_slot_ && get_cache_pos_) {
        in.fork_sources = fork_sources();
        in.fork_kv_only = fork_kv_only_;
        in.fork_min_tokens = config_.slot_fork_min_tokens;
    }
    return in;
}

void InferenceServer::place_request(std::shared_ptr<InferenceRequest> req) {
    // A latched backend computes nothing: do not touch the engine.
    if (const auto why = failure()) return fail_request(req, *why);
    // Warm conversational server: a request carrying a conversation_id routes
    // through the registry (create/continue/fail), NOT the transparent
    // chat-prefix path. An empty id => the stateless/transparent path below
    // (invariant 1). Image requests ignore conversation_id in v1 (text only).
    if (req->image_bytes.empty() && !req->conversation_id.empty()) {
        assign_conversational_slot(std::move(req));
        return;
    }

    // Warm chat-prefix eligibility (a plain text request, cache on). A warm
    // request is tokenized BEFORE slot choice so it can route to the slot
    // whose retained KV is the longest prefix of it.
    const bool warm_text = is_warm_text_request(*req);
    std::vector<int32_t> warm_tokens;
    if (warm_text)
        warm_tokens = (req->skip_template && raw_tokenize_)
            ? raw_tokenize_(req->prompt) : tokenize_(req->prompt);
    const size_t sent_tokens = warm_tokens.size();   // the request as the client sent it
    // --fast-compaction: warm_tokens, the slot and the cut come from the slot
    // that holds the request's history.
    int held_slot = -1;
    size_t held_lcp = 0;
    bool held_rewind = false;
    const bool compacted = warm_text && req->compaction == compaction::Kind::Cold &&
                           use_conversation_slot(*req, warm_tokens, held_slot, held_lcp, held_rewind);
    slot_choice::Placement place = compacted
        ? slot_choice::held_placement(held_slot, held_lcp, held_rewind)
        : slot_choice::place(placement_input(*req, warm_text, warm_tokens));
    const int slot_id = place.slot_id;
    if (slot_id < 0)
        return fail_request(req, "internal error: no free slot available");
    if (store_) store_->release_held(slot_id, warm_text ? &warm_tokens : nullptr);

    // Conversation store: a chain on disk that reaches well past what the
    // slots in memory offer replaces the warm hit, the rewind or the fork.
    std::vector<session::ConvStore::Node> chain;
    const size_t offered = place.fork.src >= 0 ? place.fork.at : place.lcp;
    if (warm_text && !compacted && store_ && get_cache_pos_ && checkpointed_prefill_ &&
        !(config_.max_context > 0 && static_cast<int>(warm_tokens.size()) >= config_.max_context)) {
        chain = store_->files().lookup(warm_tokens);
        if (!chain.empty() && chain.back().key.end < offered + config_.conv_store_min_gain) {
            store_->files().unpin(chain);
            chain.clear();
        }
        if (!chain.empty()) place.route = slot_choice::Route::DiskRestore;
    }
    if (config_.chat_prefix_cache && place.lcp == 0 && !place.superseded)
        note_cold_eviction(slot_id);

    req->started_at = std::chrono::steady_clock::now();
    req->started_awake = config_.awake_clock();
    slots_[slot_id].prior_age.reset();
    if (compacted)
        slots_[slot_id].prior_age.emplace(slot_keep_score_[slot_id], slot_released_at_[slot_id]);

    // Configure this slot's sampler + grammar from the request BEFORE prefill
    // samples the first token, so the whole generation — first token included
    // — honors the request's temperature/top_p/seed and grammar. Fail-loud: a
    // bad GBNF grammar ends the request with a named error and no slot used.
    if (prepare_slot_) {
        try {
            prepare_slot_(slot_id, *req);
        } catch (const std::exception& e) {
            return fail_request(req, e.what());  // slot not consumed
        }
    }

    Carried out;
    if (warm_text) {
        // ── Warm chat-prefix request (--chat-prefix-cache). Already
        // tokenized above for routing. On a HIT the matching slot's KV
        // already holds tokens[0, lcp); we append only the suffix at the
        // engine's current position (which already counts any leading BOS),
        // so the result is token-identical to a cold prefill. On a MISS we
        // drop any stale retained KV and prefill the whole prompt at 0. The
        // FULL token stream is recorded as the slot's resident prefix on
        // completion (release_slot_kv), so the next turn can reuse it.
        out.tokens = std::move(warm_tokens);
        req->prompt_tokens = static_cast<int>(out.tokens.size());
        if (config_.max_context > 0 && req->prompt_tokens >= config_.max_context) {
            return fail_request(req,
                "slot " + std::to_string(slot_id) +
                ": prompt too large; expected: <= " + std::to_string(config_.max_context - 1) +
                " tokens, actual: " + std::to_string(req->prompt_tokens));  // slot not consumed
        }
    }
    bool ok = true;
    switch (place.route) {
        case slot_choice::Route::Image:       ok = carry_image(req, slot_id, out); break;
        case slot_choice::Route::CachedText:  ok = carry_cached_text(req, slot_id, out); break;
        case slot_choice::Route::Stateless:   ok = carry_stateless(req, slot_id, out); break;
        case slot_choice::Route::DiskRestore: ok = carry_restore(req, slot_id, chain, offered, out); break;
        case slot_choice::Route::Fork:        ok = carry_fork(req, place, out); break;
        case slot_choice::Route::WarmHit:
        case slot_choice::Route::WarmRewind:  ok = carry_warm_hit(req, place, out); break;
        case slot_choice::Route::Cold:        carry_cold(req, place, out); break;
    }
    if (!ok) return;   // ended, or placed again

    if (compacted) {
        req->trace.route = "compaction-warm";
        req->prompt_tokens = static_cast<int>(sent_tokens);
    } else if (req->compaction == compaction::Kind::Shared) {
        req->trace.route = "compaction-shared";
        req->prompt_tokens--;   // the route appended </think>
    }
    charge(*req, req->started_awake);   // placement, and a monolithic prefill
    if (out.deferred) {
        park_prefilling(slot_id, std::move(req), std::move(out.tokens),
                        /*observe_bos=*/warm_text && place.fork.src < 0 && place.lcp == 0);
        return;
    }
    activate_slot(slot_id, req, std::move(out.tokens), out.first_token);
}

bool InferenceServer::carry_image(const std::shared_ptr<InferenceRequest>& req, int slot_id, Carried& out) {
    // ── Image request: the integration owns the whole image-prefill flow
    // (tokenize → expand marker → encode → splice → prefill). It writes the
    // expanded token stream (with the soft-token span) back into `tokens`,
    // so slot bookkeeping below is unchanged. Decode after this is identical
    // text decode over the spliced KV cache.
    if (!multimodal_prefill_) {
        fail_request(req,
            "slot " + std::to_string(slot_id) +
            ": parameter 'image': expected a vision-capable server "
            "(started with --mmproj), actual: no multimodal prefill "
            "configured (text-only server)");  // slot not consumed
        return false;
    }
    // A previous warm turn may have retained KV on this slot; an image
    // prefill writes at pos 0, so drop it first (chat-cache off ⇒ no-op).
    clear_retained_if_any(slot_id);
    req->trace.route = "image";
    try {
        out.first_token = multimodal_prefill_(slot_id, *req, /*start_pos=*/0, out.tokens);
    } catch (const std::exception& e) {
        // Fail-loud: malformed image, capability mismatch, or over-ceiling
        // prompt. The callback guards before touching the slot KV, so the
        // slot is not consumed.
        fail_request(req, e.what());
        return false;
    }
    req->prompt_tokens = static_cast<int>(out.tokens.size());
    return true;
}

bool InferenceServer::carry_cached_text(const std::shared_ptr<InferenceRequest>& req, int slot_id, Carried& out) {
    // ── Text prefix-cache request: the integration owns the whole flow
    // (tokenize → split off the cacheable system-prefix → restore/store
    // its KV → prefill only the variable suffix). Like the image branch,
    // it does its own tokenize + oversize guard and writes the full token
    // stream back into `tokens`. Decode after this is identical. The
    // result is byte-identical to the plain prefill below (transparent);
    // a foreign/stale cached blob is refused fail-loud, never re-used.
    clear_retained_if_any(slot_id);  // pos-0 prefill needs a clean slot
    req->trace.route = "system-prefix-cache";
    try {
        out.first_token = cached_text_prefill_(slot_id, *req, /*start_pos=*/0, out.tokens);
    } catch (const std::exception& e) {
        fail_request(req, e.what());  // slot not consumed
        return false;
    }
    req->prompt_tokens = static_cast<int>(out.tokens.size());
    return true;
}

bool InferenceServer::carry_stateless(const std::shared_ptr<InferenceRequest>& req, int slot_id, Carried& out) {
    // Tokenize prompt. skip_template requests (chat-completions, already
    // fully <|im_start|>-rendered) bypass the single-user-turn wrap.
    out.tokens = (req->skip_template && raw_tokenize_)
        ? raw_tokenize_(req->prompt)
        : tokenize_(req->prompt);
    req->prompt_tokens = static_cast<int>(out.tokens.size());

    // Fail-loud guard: an oversized prompt would overflow the per-slot KV
    // cache (a downstream GGML_ASSERT abort). Reject it here with a named
    // error naming the slot, the expected ceiling, and the actual count.
    if (config_.max_context > 0 && req->prompt_tokens >= config_.max_context) {
        fail_request(req,
            "slot " + std::to_string(slot_id) +
            ": prompt too large; expected: <= " + std::to_string(config_.max_context - 1) +
            " tokens, actual: " + std::to_string(req->prompt_tokens));  // slot not consumed
        return false;
    }

    // Stateless: every request prefills its full prompt fresh at
    // position 0 (no system-prompt prefix cache). Drop any retained KV /
    // conversation binding first (no-op unless a cache/mode left some) so
    // the pos-0 prefill — and hybrid recurrent state — starts clean.
    clear_retained_if_any(slot_id);
    // Wrapped like every sibling prefill above (multimodal :1004,
    // cached-text :1025). It was NOT, and that was a real defect: this is
    // the ordinary /v1/completions path, and prefill_ genuinely throws
    // here — the oversize-prompt guard and any engine fail-loud both
    // surface as exceptions. Unwrapped, such a throw escaped
    // assign_to_slot, so the request was never activated, its TokenQueue
    // was never finish()ed, and the HTTP thread blocked forever in
    // pop_blocking: the client hung instead of getting an error. Found
    // 2026-09-02 while testing a slot-hygiene assertion on this path.
    try {
        if (interleave_active()) {
            begin_deferred(slot_id, out.tokens, /*start_pos=*/0, 0, {}, nullptr);
            out.deferred = true;
        } else {
            out.first_token = prefill_(slot_id, out.tokens, /*start_pos=*/0);
        }
    } catch (const std::exception& e) {
        // Leave the SLOT recoverable, not just the server. A prefill can
        // fail part-way with KV already written, and nothing else clears
        // it: the slot is never activated, so no release fires, and every
        // later request routed here would fail on the same debris —
        // one failure would poison the slot for the process lifetime.
        if (clear_slot_) clear_slot_(slot_id);
        fail_request(req, e.what());  // slot not consumed
        return false;
    }
    return true;
}

bool InferenceServer::carry_restore(const std::shared_ptr<InferenceRequest>& req, int slot_id,
                   std::vector<session::ConvStore::Node>& chain, size_t offered, Carried& out) {
    // ── Restore from the conversation store into this slot.
    clear_retained_if_any(slot_id);
    const size_t at = chain.back().key.end;
    req->trace.route = "disk-restore";
    req->trace.reused = at;
    try {
        if (clear_slot_) clear_slot_(slot_id);
        if (interleave_active()) {
            Slot& slot = slots_[slot_id];
            slot.request = req;   // cancel, timeout and errors find it
            slot.pf = std::make_unique<PendingPrefill>();
            slot.pf->last_stored = at;
            slot.pf->job = std::make_unique<RestoreJob>(
                *store_, slot_id, std::move(chain), out.tokens, offered,
                [this, slot_id](size_t done, const std::vector<int32_t>& prompt) {
                    return conv_start_suffix(slot_id, done, prompt);
                });
            out.deferred = true;
        } else {
            const auto t0 = std::chrono::steady_clock::now();
            try {
                for (size_t i = 0; i < chain.size(); ++i)
                    store_->load_node(slot_id, chain, i, out.tokens);
            } catch (...) {
                store_->files().unpin(chain);
                throw;
            }
            store_->restored(slot_id, chain, offered, std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count());
            store_->files().unpin(chain);
            const int pos = get_cache_pos_(slot_id);
            kv_bos_count_ = pos - static_cast<int>(at);
            const std::vector<int32_t> suffix(out.tokens.begin() + static_cast<long>(at), out.tokens.end());
            note_reuse_boundary(slot_id, at);
            out.first_token = warm_prefill(slot_id, suffix, pos, at, prompt_marks(out.tokens), &out.deferred);
        }
    } catch (const session::ConvStoreError& e) {
        store_->load_failed(slot_id, e.what());
        if (clear_slot_) clear_slot_(slot_id);
        forget_checkpoints(slot_id);
        assign_to_slot(req);
        return false;
    } catch (const std::exception& e) {
        if (clear_slot_) clear_slot_(slot_id);
        forget_checkpoints(slot_id);
        fail_request(req, e.what());
        return false;
    }
    return true;
}

bool InferenceServer::carry_fork(const std::shared_ptr<InferenceRequest>& req,
                const slot_choice::Placement& place, Carried& out) {
    const int slot_id = place.slot_id;
    // ── Slot fork: the closest prefix is in a slot that is still
    // decoding. Copy its state up to place.fork.at into this free slot,
    // prefill the rest. The source is not touched.
    clear_retained_if_any(slot_id);  // the destination's stale warm state goes
    const int bos = kv_bos_count_ >= 0 ? kv_bos_count_ : 0;
    try {
        fork_slot_(place.fork.src, slot_id, bos + static_cast<int>(place.fork.at), place.fork.from, place.fork.at);
        const int pos = get_cache_pos_(slot_id);
        const std::vector<int32_t> suffix(
            out.tokens.begin() + static_cast<long>(place.fork.at), out.tokens.end());
        note_reuse_boundary(slot_id, place.fork.at);
        out.first_token = warm_prefill(slot_id, suffix, pos, place.fork.at,
                                   prompt_marks(out.tokens), &out.deferred);
        std::cout << "[chat-cache] FORK slot=" << slot_id << " from slot="
                  << place.fork.src << " at pos=" << place.fork.at << ", prefilled "
                  << suffix.size() << " suffix (matched " << place.fork.matched
                  << (place.fork.from == ForkFrom::PromptEnd ? ", its prompt-end checkpoint"
                      : place.fork.from == ForkFrom::ReuseBoundary ? ", its reuse-boundary checkpoint"
                      : place.fork.from == ForkFrom::Checkpoint ? ", one of its checkpoints"
                      : ", KV only")
                  << ")" << std::endl;
    } catch (const std::exception& e) {
        // The destination may hold half a fork: leave the SLOT usable.
        if (clear_slot_) clear_slot_(slot_id);
        slot_resident_tokens_[slot_id].clear();
        forget_checkpoints(slot_id);
        fail_request(req,
            "slot " + std::to_string(slot_id) + ": fork from slot " +
            std::to_string(place.fork.src) + " at " + std::to_string(place.fork.at) +
            " failed; expected: a copied prefix, actual: " + e.what());
        return false;
    }
    req->trace.route = "fork";
    req->trace.reused = place.fork.at;
    req->trace.closest_slot = place.fork.src;
    req->trace.closest_matched = place.fork.matched;
    req->trace.closest_checkpoint = prompt_end_len(static_cast<size_t>(place.fork.src));
    return true;
}

bool InferenceServer::carry_warm_hit(const std::shared_ptr<InferenceRequest>& req,
                    const slot_choice::Placement& place, Carried& out) {
    const int slot_id = place.slot_id;
    const bool rewind = place.route == slot_choice::Route::WarmRewind;
    if (!get_cache_pos_) {
        fail_request(req,
            "slot " + std::to_string(slot_id) +
            ": '--chat-prefix-cache': expected a get_cache_pos "
            "callback, actual: none (server wiring error)");  // slot not consumed
        return false;
    }
    // A checkpoint hit first cuts the slot back to its last prompt
    // end: recurrent state restored, KV position = bos + lcp (the
    // rows past it are rewritten by the suffix).
    const char* rewind_to = "prompt-end";
    if (rewind) {
        const int bos = kv_bos_count_ >= 0 ? kv_bos_count_ : 0;
        for (const slot_ckpt::Entry& e : slot_ckpts_[slot_id])
            if (e.pos == place.lcp) rewind_to = slot_ckpt::role_name(e.roles);
        rewind_slot_(slot_id, bos + static_cast<int>(place.lcp), place.lcp);
        slot_resident_tokens_[slot_id].resize(place.lcp);
        // States saved past the cut describe a stream that is gone.
        for (size_t pos : slot_ckpt::trim_above(slot_ckpts_[slot_id], place.lcp))
            drop_checkpoint_at(slot_id, pos);
    }
    const int pos = get_cache_pos_(slot_id);
    const std::vector<int32_t> suffix(
        out.tokens.begin() + static_cast<long>(place.lcp), out.tokens.end());
    note_reuse_boundary(slot_id, place.lcp);
    out.first_token = warm_prefill(slot_id, suffix, pos, place.lcp,
                               prompt_marks(out.tokens), &out.deferred);
    req->trace.route = rewind ? "warm-rewind" : "warm-hit";
    req->trace.reused = place.lcp;
    std::cout << "[chat-cache] HIT slot=" << slot_id << ": reused "
              << place.lcp << " tokens"
              << (rewind ? std::string(" (rewound to its ") + rewind_to + " checkpoint)"
                              : std::string())
              << ", prefilled " << suffix.size()
              << " suffix at pos " << pos << std::endl;
    return true;
}

void InferenceServer::carry_cold(const std::shared_ptr<InferenceRequest>& req,
                const slot_choice::Placement& place, Carried& out) {
    const int slot_id = place.slot_id;
    clear_retained_if_any(slot_id);  // drop stale KV; prefill at 0
    out.first_token = warm_prefill(slot_id, out.tokens, /*start_pos=*/0, 0,
                               prompt_marks(out.tokens), &out.deferred);
    // Observe the model's leading-BOS count once: after a pos-0
    // prefill of N tokens the KV is at bos + N (the callback prepends
    // BOS for Gemma -it). Needed to retain exactly the materialized KV.
    // A deferred prefill observes it when its job ends.
    if (!out.deferred && get_cache_pos_ && kv_bos_count_ < 0)
        kv_bos_count_ = get_cache_pos_(slot_id) - static_cast<int>(out.tokens.size());
    req->trace.route = place.superseded ? "cold-superseded" : "cold";
    req->trace.closest_slot = place.closest.slot_id;
    req->trace.closest_matched = place.closest.matched;
    req->trace.closest_checkpoint = place.closest_checkpoint;
    std::cout << "[chat-cache] MISS slot=" << slot_id << ": prefilled "
              << out.tokens.size() << " tokens cold";
    if (place.closest.slot_id < 0) {
        std::cout << " (no cached prefix matches)";
    } else {
        std::cout << " (closest cache: slot " << place.closest.slot_id
                  << " matched " << place.closest.matched << " tokens";
        if (place.closest_checkpoint > 0)
            std::cout << ", its prompt ended at " << place.closest_checkpoint;
        std::cout << ")";
    }
    std::cout << std::endl;
}

bool InferenceServer::deliver_token(Slot& slot, int token) {
    auto& req = *slot.request;

    // Always deliver the raw token id to streaming consumers.
    req.token_queue->push(token);
    stats_.tokens_generated++;
    if (!config_.token_log_path.empty()) slot.generated_ids.push_back(token);

    if (is_stop_token_(token)) {
        req.finish_reason = "stop";
        slot.end_token = token;  // clean turn closer for conversational continue
        return true;
    }

    req.completion_tokens = slot.tokens_generated;
    req.output_text += detokenize_(token);
    slot.context_tokens.push_back(token);
    slot.last_token = token;

    // Stop strings (item 2): end the output *before* the first match.
    for (const auto& s : req.stop) {
        if (s.empty()) continue;
        size_t pos = req.output_text.find(s);
        if (pos != std::string::npos) {
            req.output_text.erase(pos);
            req.finish_reason = "stop";
            return true;
        }
    }

    // Grammar completion (item 4): the slot's grammar has reached an
    // accepting state after this token — the constrained output is complete,
    // so stop (mirrors the CLI's is_accepting_state() break). The grammar
    // was already advanced by accept_token in the prefill/decode callback,
    // so this reflects post-token state. No-op when no grammar is attached.
    if (slot_complete_ && slot_complete_(slot.slot_id)) {
        req.finish_reason = "stop";
        return true;
    }

    // max_tokens bound (item 3): clean termination, reason reported.
    if (slot.tokens_generated >= req.max_tokens) {
        req.finish_reason = "length";
        return true;
    }

    // Context bound: the next step would decode this token at position
    // context_tokens.size() - 1 (+ BOS); past the last one the reply is cut
    // off like max_tokens.
    if (context_room(slot) < 0) {
        req.finish_reason = "length";
        return true;
    }

    // Runaway guard: every delivery path (first token, batched, speculative)
    // comes through here, so one check covers all of them.
    if (config_.repetition_guard &&
        slot.tokens_generated % kLoopCheckEvery == 0 &&
        slot.context_tokens.size() >= slot.prompt_n &&
        tail_is_verbatim_loop(slot.context_tokens, slot.prompt_n)) {
        req.finish_reason = "repetition";
        return true;
    }
    return false;
}

void InferenceServer::end_request(Slot& slot, Outcome outcome, const char* where) {
    set_outcome(*slot.request, outcome);
    log_slot_end(slot, where);
    close_request(*slot.request, outcome);
}

void InferenceServer::end_request(const std::shared_ptr<InferenceRequest>& req, Outcome outcome,
                 const char* where, int slot_id) {
    set_outcome(*req, outcome);
    log_request_end(req, slot_id, where);
    close_request(*req, outcome);
}

void InferenceServer::set_outcome(InferenceRequest& req, Outcome outcome) const {
    switch (outcome) {
        case Outcome::Delivered: break;
        case Outcome::Cancelled: req.finish_reason = "cancelled"; break;
        case Outcome::TimedOut:  req.finish_reason = "timeout"; break;
        case Outcome::Failed:    req.finish_reason = "error"; name_failure(req); break;
    }
}

void InferenceServer::close_request(InferenceRequest& req, Outcome outcome) {
    req.token_queue->finish();
    switch (outcome) {
        case Outcome::Delivered:
            // "repetition" is its own outcome, stop and length are completions.
            if (req.finish_reason == "repetition") stats_.requests_repetition++;
            else stats_.requests_completed++;
            break;
        case Outcome::Cancelled: stats_.requests_cancelled++; break;
        case Outcome::TimedOut:  stats_.requests_timed_out++; break;
        case Outcome::Failed:    stats_.requests_failed++; break;
    }
}

void InferenceServer::log_slot_end(const Slot& slot, const char* where) {
    const auto& req = *slot.request;
    const double elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - req.started_at).count();
    // elapsed minus any time the machine slept.
    const double awake_s = std::chrono::duration<double>(
        config_.awake_clock() - req.started_awake).count();
    // The timeout's own measure.
    const double charged_s =
        std::chrono::duration<double>(req.charged).count();
    std::cout << "[server-stop] slot=" << slot.slot_id
              << " reason=" << req.finish_reason
              << " where=" << where
              << " gen=" << slot.tokens_generated
              << " max_tokens=" << req.max_tokens
              << " elapsed=" << elapsed_s << "s"
              << " awake=" << awake_s << "s"
              << " charged=" << charged_s << "s"
              << " timeout=" << config_.request_timeout.count() << "s"
              << std::endl;
    // Every completion path converges here, so no exit route can skip the logs.
    if (!config_.token_log_path.empty())
        request_trace::write_token_log(config_.token_log_path, slot);
    write_request_trace(slot, where);
}

void InferenceServer::write_request_trace(const Slot& slot, const char* where) {
    write_request_trace(slot.request, slot.slot_id, slot.prompt_n,
                        slot.context_tokens, slot.tokens_generated, where);
}

void InferenceServer::write_request_trace(const std::shared_ptr<InferenceRequest>& req,
                         int slot_id, size_t prompt_n,
                         const std::vector<int32_t>& context_tokens,
                         int generated, const char* where) {
    if (config_.request_trace_path.empty()) return;
    request_trace::append_trace_line(config_.request_trace_path, request_trace::make_trace_line(
        *req, slot_id, prompt_n, context_tokens, generated, where, config_.trace_drafter, is_stop_token_));
}

void InferenceServer::log_request_end(const std::shared_ptr<InferenceRequest>& req,
                     int slot_id, const char* where) {
    const auto& r = *req;
    const bool started = r.started_at.time_since_epoch().count() != 0;
    const auto start = started ? r.started_at : r.submitted_at;
    const double elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    std::cout << "[server-stop] slot=" << slot_id
              << " reason=" << r.finish_reason
              << " where=" << where
              << " gen=" << r.completion_tokens
              << " max_tokens=" << r.max_tokens
              << " elapsed=" << elapsed_s << "s"
              << " timeout=" << config_.request_timeout.count() << "s"
              << std::endl;
    write_request_trace(req, slot_id, 0, {}, 0, where);
}

int InferenceServer::context_room(const Slot& slot) const {
    if (config_.max_context <= 0) return INT_MAX;
    const int bos = kv_bos_count_ >= 0 ? kv_bos_count_ : 0;
    return config_.max_context - static_cast<int>(slot.context_tokens.size()) - bos;
}

bool InferenceServer::any_slot_near_context_edge() const {
    for (int id : active_slot_ids_)
        if (context_room(slots_[id]) <= kSpeculationEdge) return true;
    return false;
}

void InferenceServer::decode_step() {
    // Speculative decoding (--speculative): engage ONLY when exactly one
    // slot is active. speculative_decode_ unset (the default) leaves this
    // whole branch dead — decode_step() falls straight through to the
    // unchanged batched path below, which is what the byte-identical
    // gate (speculation OFF) depends on. See the SpeculativeDecodeFunc
    // comment above for why >1 slot is never attempted.
    // Near a slot's context end every slot takes plain steps: a draft could
    // write past the end, and a batched copy pass verifies all slots at once.
    const bool near_edge = any_slot_near_context_edge();
    if (speculative_decode_ && !near_edge) {
        if (active_slot_ids_.size() == 1) {
            const int slot_id = *active_slot_ids_.begin();
            const bool eligible =
                !speculative_eligible_ || speculative_eligible_(slot_id);
            if (eligible) {
                spec_fallback_logged_ = false;  // re-arm the edge-triggered log
                decode_step_speculative(slot_id);
                return;
            }
            log_speculative_fallback(
                "grammar active on slot " + std::to_string(slot_id));
        } else {
            log_speculative_fallback(
                std::to_string(active_slot_ids_.size()) +
                " active slots (>1) — speculation's draft-position batch "
                "axis does not compose with the slot batch axis");
        }
    }

    if (copy_speculate_ && !near_edge && active_slot_ids_.size() > 1 && copy_speculate_batch_step()) return;
    if (copy_speculate_ && !near_edge && copy_speculate_step()) return;

    // Gather tokens from all active slots
    std::vector<int32_t> batch_tokens;
    std::vector<int> batch_slot_ids;

    for (int slot_id : active_slot_ids_) {
        batch_tokens.push_back(slots_[slot_id].last_token);
        batch_slot_ids.push_back(slot_id);
    }

    // Single batched forward pass - returns next token for each slot.
    //
    // A throw here is a backend compute failure (engine/graph_compute.h) —
    // in practice a Metal command-buffer failure, usually GPU OOM. It is not
    // per-request bad input: the pass computed nothing, so EVERY slot in this
    // batch is affected and none of them has a next token. Fail them all with
    // the named error rather than let the exception escape run(), which is
    // launched as a bare std::thread and would std::terminate the server.
    //
    // Metal latches this state, so subsequent batches will fail the same way.
    // That is deliberate and honest: every client gets a clear error until the
    // process is restarted, instead of one wrong answer followed by more.
    std::vector<int> next_tokens;
    // Every slot of the batch takes part in the step and is charged all of
    // it (not 1/n): a request's budget does not grow with its neighbours.
    const auto step_start = config_.awake_clock();
    try {
        next_tokens = batched_decode_(batch_tokens, batch_slot_ids);
    } catch (const std::exception& e) {
        for (int slot_id : batch_slot_ids) {
            auto& slot = slots_[slot_id];
            if (slot.request) {
                charge(*slot.request, step_start);
                slot.request->error_message = e.what();
                end_request(slot, Outcome::Failed, "decode-error");
            }
            // Same teardown the normal completion path uses.
            release_slot_kv(slot_id);
            slots_[slot_id].reset();
            active_slot_ids_.erase(slot_id);
        }
        refresh_active_stat();
        return;
    }

    const auto step_time = config_.awake_clock() - step_start;
    for (int slot_id : batch_slot_ids) {
        slots_[slot_id].request->charged += step_time;
        slots_[slot_id].request->trace.undrafted_steps++;
    }

    // Process results
    std::vector<int> slots_to_remove;

    for (size_t i = 0; i < batch_slot_ids.size(); ++i) {
        int slot_id = batch_slot_ids[i];
        auto& slot = slots_[slot_id];
        int next_token = next_tokens[i];

        // Check for cancellation
        if (slot.request->cancelled) {
            end_request(slot, Outcome::Cancelled, "cancelled");
            slots_to_remove.push_back(slot_id);
            continue;
        }

        // Check for timeout
        if (request_timed_out(*slot.request)) {
            end_request(slot, Outcome::TimedOut, "timeout");
            slots_to_remove.push_back(slot_id);
            continue;
        }

        // Deliver token, fold into output_text, decide completion (eos / stop / max_tokens)
        slot.tokens_generated++;
        if (deliver_token(slot, next_token)) {
            end_request(slot, Outcome::Delivered, "deliver");
            slots_to_remove.push_back(slot_id);
        }
    }

    // Cleanup completed slots: retain the KV as a warm prefix (chat-cache,
    // warm text request) or clear it (default). Reads slot state, so it runs
    // BEFORE reset().
    for (int slot_id : slots_to_remove) {
        release_slot_kv(slot_id);
        slots_[slot_id].reset();
        active_slot_ids_.erase(slot_id);
    }
    refresh_active_stat();
}

void InferenceServer::log_speculative_fallback(const std::string& reason) {
    if (spec_fallback_logged_) return;
    std::cout << "[speculative] fallback to batched decode: " << reason
              << std::endl;
    spec_fallback_logged_ = true;
}

void InferenceServer::count_copy_pass(int slot_id, bool shared) {
    auto& t = slots_[slot_id].request->trace;
    const DraftCount c = draft_count_ ? draft_count_(slot_id) : DraftCount{};
    if (c.drafted > 0) t.drafted_steps++;
    else t.undrafted_steps++;
    t.tokens_drafted += c.drafted;
    t.tokens_accepted += c.accepted;
    if (c.drafter) {
        t.drafter_steps++;
        t.drafter_drafted += c.drafted;
        t.drafter_accepted += c.accepted;
    }
    if (shared) t.multi_slot_passes++;
}

bool InferenceServer::copy_speculate_step() {
    if (active_slot_ids_.size() != 1) {
        if (!copy_speculate_batch_)
            log_speculative_fallback(std::to_string(active_slot_ids_.size()) +
                                     " active slots (>1) — one pass per step verifies one slot's draft");
        else if (active_slot_ids_.size() > copy_batch_max_slots_)
            log_speculative_fallback(std::to_string(active_slot_ids_.size()) +
                                     " active slots, one pass takes " + std::to_string(copy_batch_max_slots_));
        return false;
    }
    const int slot_id = *active_slot_ids_.begin();
    if (speculative_eligible_ && !speculative_eligible_(slot_id)) {
        log_speculative_fallback("grammar or banned tokens on slot " + std::to_string(slot_id));
        return false;
    }
    spec_fallback_logged_ = false;
    Slot& slot = slots_[slot_id];
    if (slot.request->cancelled || request_timed_out(*slot.request)) return false;

    const std::vector<int32_t> prompt_tokens(
        slot.context_tokens.begin(), slot.context_tokens.begin() + slot.request->prompt_tokens);
    const std::vector<int32_t> generated_tokens(
        slot.context_tokens.begin() + slot.request->prompt_tokens, slot.context_tokens.end());
    bool ended = false;
    auto emit = [&](int32_t tok) {
        slot.tokens_generated++;
        ended = deliver_token(slot, tok);
        return !ended;
    };
    auto teardown = [this, slot_id]() {
        release_slot_kv(slot_id);
        slots_[slot_id].reset();
        active_slot_ids_.erase(slot_id);
        refresh_active_stat();
    };
    const auto step_start = config_.awake_clock();
    try {
        const bool stepped = copy_speculate_(slot_id, prompt_tokens, generated_tokens, emit);
        charge(*slot.request, step_start);
        if (!stepped) return false;
        count_copy_pass(slot_id, /*shared=*/false);
    } catch (const std::exception& e) {
        charge(*slot.request, step_start);
        // Same fail-loud contract as the batched path's compute failure.
        slot.request->error_message = e.what();
        end_request(slot, Outcome::Failed, "decode-error");
        teardown();
        return true;
    }
    if (ended) {
        end_request(slot, Outcome::Delivered, "deliver-speculative");
        teardown();
    }
    return true;
}

bool InferenceServer::copy_speculate_batch_step() {
    if (!copy_speculate_batch_ || active_slot_ids_.size() < 2 ||
        active_slot_ids_.size() > copy_batch_max_slots_)
        return false;
    const std::vector<int> ids(active_slot_ids_.begin(), active_slot_ids_.end());
    for (int id : ids)
        if (slots_[id].request->cancelled || request_timed_out(*slots_[id].request)) return false;

    std::vector<char> ended(ids.size(), 0);
    std::vector<CopySlot> batch(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        Slot& slot = slots_[id];
        const auto split = slot.context_tokens.begin() + slot.request->prompt_tokens;
        batch[i].slot_id = id;
        batch[i].prompt_tokens.assign(slot.context_tokens.begin(), split);
        batch[i].generated_tokens.assign(split, slot.context_tokens.end());
        batch[i].draft = !speculative_eligible_ || speculative_eligible_(id);
        batch[i].emit = [this, id, i, &ended](int32_t tok) {
            Slot& s = slots_[id];
            s.tokens_generated++;
            ended[i] = deliver_token(s, tok);
            return !ended[i];
        };
    }
    auto teardown = [this](int id) {
        release_slot_kv(id);
        slots_[id].reset();
        active_slot_ids_.erase(id);
        refresh_active_stat();
    };
    // As the batched step: every slot takes part and is charged all of it.
    const auto step_start = config_.awake_clock();
    try {
        if (!copy_speculate_batch_(batch)) return false;
    } catch (const std::exception& e) {
        // The pass computes for every slot at once: all of them fail.
        for (int id : ids) {
            Slot& slot = slots_[id];
            charge(*slot.request, step_start);
            slot.request->error_message = e.what();
            end_request(slot, Outcome::Failed, "decode-error");
            teardown(id);
        }
        return true;
    }
    spec_fallback_logged_ = false;
    const auto step_time = config_.awake_clock() - step_start;
    for (int id : ids) {
        slots_[id].request->charged += step_time;
        count_copy_pass(id, /*shared=*/true);
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!ended[i]) continue;
        Slot& slot = slots_[ids[i]];
        end_request(slot, Outcome::Delivered, "deliver-speculative");
        teardown(ids[i]);
    }
    return true;
}

void InferenceServer::decode_step_speculative(int slot_id) {
    Slot& slot = slots_[slot_id];
    auto teardown = [this, slot_id]() {
        release_slot_kv(slot_id);
        slots_[slot_id].reset();
        active_slot_ids_.erase(slot_id);
        refresh_active_stat();
    };

    // A token drafted/verified by the PRIOR speculative step but not yet
    // delivered must be delivered now — see Slot::last_token_pending.
    // Cleared unconditionally: whether or not it turns out to be a stop
    // token, this step is done deciding its fate.
    if (slot.last_token_pending) {
        slot.last_token_pending = false;
        slot.tokens_generated++;
        if (deliver_token(slot, slot.last_token)) {
            end_request(slot, Outcome::Delivered, "deliver-speculative");
            teardown();
            return;
        }
    }

    // Draft sources read the same two vectors the CLI passes them
    // (sampling/draft_source.h DraftContext): the original prompt, and
    // everything generated since — INCLUDING the token just delivered
    // above, which is what this step is about to feed through the model
    // and draft a continuation from.
    std::vector<int32_t> prompt_tokens(
        slot.context_tokens.begin(),
        slot.context_tokens.begin() + slot.request->prompt_tokens);
    std::vector<int32_t> generated_tokens(
        slot.context_tokens.begin() + slot.request->prompt_tokens,
        slot.context_tokens.end());

    SpeculativeStepResult result;
    const auto step_start = config_.awake_clock();
    try {
        result = speculative_decode_(slot_id, slot.last_token,
                                     prompt_tokens, generated_tokens);
        charge(*slot.request, step_start);
    } catch (const std::exception& e) {
        charge(*slot.request, step_start);
        // Same fail-loud contract as the batched path's compute failure:
        // this slot's request gets a named error, the slot is released.
        slot.request->error_message = e.what();
        end_request(slot, Outcome::Failed, "decode-error");
        teardown();
        return;
    }

    // Cancellation / timeout: checked once per step, same contract as
    // the batched path. A step here can now cover several tokens (up to
    // the draft width), so a cancelled/timed-out request may discard
    // that many already-computed-but-undelivered tokens instead of at
    // most one — the compute already happened either way (the batched
    // path also discards one already-computed token on the same check);
    // this bounds the discard at the draft width, not an unbounded
    // amount. Detection itself is not delayed: still checked every step.
    if (slot.request->cancelled) {
        end_request(slot, Outcome::Cancelled, "cancelled");
        teardown();
        return;
    }
    if (request_timed_out(*slot.request)) {
        end_request(slot, Outcome::TimedOut, "timeout");
        teardown();
        return;
    }

    for (int32_t tok : result.delivered_tokens) {
        slot.tokens_generated++;
        if (deliver_token(slot, tok)) {
            end_request(slot, Outcome::Delivered, "deliver-speculative");
            teardown();
            return;
        }
    }

    if (result.has_next) {
        slot.last_token = result.next_token;
        slot.last_token_pending = true;
    }
    // !has_next with no delivered token having completed the slot would
    // mean the integration returned a result that neither continues nor
    // terminates — a wiring bug in the SpeculativeDecodeFunc, not a
    // request-level condition. try_speculative_step's contract (an
    // attempted draft always yields either an accepted prefix ending on
    // eos, or a bonus token to continue with) rules this out; nothing
    // else to do here.
}

}  // namespace qinf
