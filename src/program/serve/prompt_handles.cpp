// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (the slots).
#include "prefix_anchor.hpp"
#include "prompt_parts.hpp"
#include "state.hpp"

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media) const {
    (void) media;
    std::vector<SlotMeet> out(bs.size());
    const bool respell = text_tokenizer_note.empty();
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        const int64_t h_len = (int64_t) h->size();
        out[b].held = h_len;
        const int64_t n = (int64_t) prompt.size();
        const int64_t shared = shared_start(prompt.data(), n, h->data(), h_len);
        const bool from_solo = b == 0 && slot0_solo() && live_ok && !live.empty();
        const auto& cks = from_solo ? checks : bs[b].checks;
        const auto* extra_cks = (!from_solo && b == 0 && slot0_solo() && bs[0].cached && !bs[0].active &&
                                 cvec_cached == bs[0].cvec)
                                    ? &checks
                                    : nullptr;
        std::vector<const ConvCheckpoint*> turn_cks;
        const int64_t root_len = collect_slot_turn_checkpoints(
            cks, extra_cks, *h,
            [](const ConvCheckpoint& c) { return c.source == ConvCheckpoint::kRoot; },
            [](const int32_t* a, size_t n_ids, const int32_t* q) {
                return basalt::core::conversation_ids_equal(a, n_ids, q);
            },
            turn_cks);
        out[b].turn = !turn_cks.empty() ? (int64_t) turn_cks.front()->ids.size() : h_len;
        const HeldMeet m_live = n > 0 && h_len > 0 ? meet_held(prompt.data(), n, h->data(), h_len, respell, bytes) : HeldMeet{};
        int64_t match = slot_cover(prompt.data(), n, h->data(), h_len, shared, respell, bytes);
        if (m_live.held == 0 && root_len > 0 && shared <= root_len) match = 0;
        // The slot's turn checkpoints (never the shared system-prompt kRoot), longest first: a client's next turn that
        // drops an earlier reply's or tool sub-turn's <think> block (or follows a thinking wrap-up) continues from here.
        bool turn_matched = false;
        for (const ConvCheckpoint* turn_ck : turn_cks) {
            const int64_t cl = (int64_t) turn_ck->ids.size();
            if (cl <= shared && cl < n &&
                basalt::core::conversation_ids_equal(turn_ck->ids.data(), turn_ck->ids.size(), prompt.data())) {
                match = std::max(match, cl);
                turn_matched = true;
                break;
            } else if (respell && cl < n) {
                const HeldMeet cm = meet_held(prompt.data(), n, turn_ck->ids.data(), cl, true, bytes);
                if (cm.held > 0) {
                    match = std::max(match, std::min(cm.held, n - 1));
                    turn_matched = true;
                    break;
                }
            }
        }
        if ((m_live.held == h_len || turn_matched) && match > 0 && match < out[b].turn) out[b].turn = match;
        out[b].match = match;
    }
    return out;
}

uint64_t Runtime::hold_prompt(HeldPrompt&& p) {
    std::lock_guard<std::mutex> lk(gent_mu);
    const uint64_t handle = ++gent_seq;
    while (prompts.size() >= prompts_cap()) prompts.erase(prompts.begin());   // a request that never freed its prompt
    prompts[handle] = std::move(p);
    return handle;
}

void Runtime::take_prompt_ids(const std::string& cmd) {
    HeldPrompt p;
    const char* at = cmd.c_str() + 7;
    while (*at == ' ') ++at;
    if (std::strncmp(at, "img", 3) == 0) {
        p.media = true;
        at += 3;
    }
    std::vector<int64_t> v;
    std::string pe;
    if (!cli::parse_i64_list(at, v, pe)) {
        std::printf("PROMPT ERR bad request: %s\n", pe.c_str());
        std::fflush(stdout);
        return;
    }
    p.ids.assign(v.begin(), v.end());
    const size_t n = p.ids.size();
    const uint64_t handle = hold_prompt(std::move(p));
    std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);
    std::fflush(stdout);
}

void Runtime::prompt_command(const std::string& cmd) {
    const uint64_t handle = std::strtoull(cmd.c_str() + 6, nullptr, 10);
    if (cmd.rfind("PFREE ", 0) == 0) {
        std::lock_guard<std::mutex> lk(gent_mu);
        prompts.erase(handle);
        return;
    }
    HeldPrompt p;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        if (it == prompts.end()) {
            std::printf("ERR the held prompt is gone\n");
            std::fflush(stdout);
            return;
        }
        p = it->second;
    }
    std::string reply = "PMATCH " + std::to_string((unsigned long long) handle);
    for (const SlotMeet& m : slot_meets(p.ids, p.media)) {
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held);
        if (m.turn != m.held) reply += ":" + std::to_string((long long) m.turn);
    }
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
