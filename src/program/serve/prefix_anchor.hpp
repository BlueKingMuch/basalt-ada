// src/program/serve/prefix_anchor.hpp - a held conversation met against a prompt (header-only, CPU).
//
// A conversation a session holds is the prompt it read, then every token the model wrote. The model can write a text
// in other pieces than the tokenizer cuts it into (two ids where the tokenizer makes one); a client that sends the
// reply back unchanged is tokenized canonically, so the prompt stops matching the held ids inside the reply although
// the bytes agree. `meet_held` finds that case: the held ids past the common prefix spell exactly the bytes of the
// prompt's next tokens and end on a prompt token boundary, so the held ids stand for those tokens.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program::serve {

/// How a held sequence meets a prompt.
struct HeldMeet {
    int64_t held = 0;     ///< the tokens of the held sequence the prompt continues; 0: it does not
    int64_t resume = 0;   ///< where the prompt's own tokens go on after them
    bool exact = false;   ///< the held ids are the prompt's first tokens as they are
    bool respelled() const { return held > 0 && !exact; }
};

/// Whether a respelled held prefix ends before the first image (`-1` means no image).
inline bool respell_before_media(const HeldMeet& meet, int64_t media_start) {
    return meet.respelled() && (media_start < 0 || meet.resume <= media_start);
}

/// Whether a held prefix's pictures (`held_imgs` with `start < meet.held`) match the prompt's pictures before
/// `meet.resume` (`req_imgs` with `start < meet.resume`) in count, content hash, and pad-token ID.
template <class Img>
bool media_prefix_matches(const HeldMeet& meet, const int32_t* held, const int32_t* prompt,
                          const std::vector<Img>& held_imgs, const std::vector<Img>& req_imgs) {
    if (meet.held <= 0) return false;
    size_t hi = 0, ri = 0;
    while (hi < held_imgs.size() && held_imgs[hi].start < meet.held &&
           ri < req_imgs.size() && req_imgs[ri].start < meet.resume) {
        if (meet.exact ? !(held_imgs[hi] == req_imgs[ri])
                       : (held_imgs[hi].hash != req_imgs[ri].hash ||
                          held_imgs[hi].start < 0 || req_imgs[ri].start < 0 ||
                          held[held_imgs[hi].start] != prompt[req_imgs[ri].start]))
            return false;
        ++hi;
        ++ri;
    }
    const bool h_done = hi == held_imgs.size() || held_imgs[hi].start >= meet.held;
    const bool r_done = ri == req_imgs.size() || req_imgs[ri].start >= meet.resume;
    return h_done && r_done;
}

/// The held ids past the common prefix that may be respelled: a reply's worth.
constexpr int64_t kRespellMax = 1 << 17;

/// `bytes(id)` is the raw bytes a token stands for (empty when it has none). An exact prefix meets a prompt only when it is
/// shorter than it: the prompt's last token always starts the first window. With `respell` false only an exact
/// prefix meets the prompt.  Equal tokens on a synchronized byte boundary (including chat-template special tokens and
/// matching media pad runs) advance together; divergent text tokens are matched byte-for-byte up to `kRespellMax`
/// respelled held tokens.
template <class Bytes>
HeldMeet meet_held(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, bool respell, Bytes bytes) {
    if (h < 1 || n < 1) return {};
    const int64_t k = std::mismatch(held, held + std::min(h, n), prompt).first - held;
    if (k == h) return h < n ? HeldMeet{h, h, true} : HeldMeet{};
    if (!respell || k == 0) return {};
    int64_t i = k, j = k, respelled = 0;
    while (i < h) {
        if (j >= n) return {};
        if (held[i] == prompt[j]) {
            ++i;
            ++j;
            continue;
        }
        std::string_view hb = bytes(held[i]);
        std::string_view pb = bytes(prompt[j]);
        if (hb.empty() || pb.empty()) return {};
        size_t hoff = 0, poff = 0;
        for (;;) {
            const size_t take = std::min(hb.size() - hoff, pb.size() - poff);
            if (hb.compare(hoff, take, pb.data() + poff, take) != 0) return {};
            hoff += take;
            poff += take;
            const bool h_end = hoff == hb.size();
            const bool p_end = poff == pb.size();
            if (h_end) {
                ++i;
                if (++respelled > kRespellMax) return {};
                hoff = 0;
            }
            if (p_end) {
                ++j;
                poff = 0;
            }
            if (h_end && p_end) break;
            if (h_end) {
                if (i >= h) return {};
                hb = bytes(held[i]);
                if (hb.empty()) return {};
            }
            if (p_end) {
                if (j >= n) return {};
                pb = bytes(prompt[j]);
                if (pb.empty()) return {};
            }
        }
    }
    if (j >= n) return {};
    return {h, j, false};
}

/// Maps a prompt position `pos` (`0 <= pos <= n`) to its position after `splice_held(held, meet, prompt, n, ...)`.
template <class Bytes>
int64_t map_spliced_pos(const int32_t* prompt, int64_t n, const int32_t* held, const HeldMeet& meet, int64_t pos,
                        Bytes bytes) {
    if (!meet.respelled() || pos <= 0) return pos;
    if (pos >= meet.resume) return pos + (meet.held - meet.resume);
    const int64_t k = std::mismatch(held, held + std::min(meet.held, n), prompt).first - held;
    if (pos <= k) return pos;
    int64_t i = k, j = k;
    while (i < meet.held && j < pos) {
        if (held[i] == prompt[j]) { ++i; ++j; continue; }
        std::string_view hb = bytes(held[i]), pb = bytes(prompt[j]);
        if (hb.empty() || pb.empty()) break;
        size_t hoff = 0, poff = 0;
        for (;;) {
            const size_t take = std::min(hb.size() - hoff, pb.size() - poff);
            hoff += take;
            poff += take;
            const bool h_end = hoff == hb.size(), p_end = poff == pb.size();
            if (h_end) { ++i; hoff = 0; }
            if (p_end) { ++j; poff = 0; }
            if ((h_end && p_end) || j >= pos) break;
            if (h_end) hb = bytes(held[i]);
            if (p_end) pb = bytes(prompt[j]);
        }
    }
    return i;
}

/// Whether a prompt that grows from `n` to `grown` tokens still leaves `want` tokens of answer in a context of `ctx`
/// (the engine keeps 8 free). A prompt that does not grow always fits: the request was admitted with it.
inline bool respell_fits(int64_t grown, int64_t n, int64_t want, int64_t ctx) {
    return grown <= n || (ctx >= 8 && grown <= ctx - 8 && want <= ctx - 8 - grown);
}

/// The ids two sequences share from the start.
inline int64_t shared_start(const int32_t* a, int64_t an, const int32_t* b, int64_t bn) {
    const int64_t lim = std::min(an, bn);
    return lim > 0 ? std::mismatch(a, a + lim, b).first - a : 0;
}

/// Whether the held ids from `k` on spell the bytes of the prompt's tokens from `k` on: the model wrote the start of
/// the prompt in other pieces than the tokenizer cuts it into (a reply the client sends back), so the ids part where
/// the bytes agree.  The prompt may end inside the held ids' last token, or run on past them into the next message.
template <class Bytes>
bool spells_the_prompt(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, int64_t k, Bytes bytes) {
    int64_t hi = k;
    size_t hoff = 0;
    for (int64_t j = k; j < n; ++j) {
        if (hoff == 0 && hi < h && prompt[j] == held[hi]) {
            ++hi;
            continue;
        }
        const std::string_view pb = bytes(prompt[j]);
        if (pb.empty()) return false;
        size_t po = 0;
        while (po < pb.size()) {
            if (hi == h) return true;                       // the held ids end inside this prompt token
            const std::string_view hb = bytes(held[hi]);
            if (hb.empty()) return false;
            const size_t take = std::min(hb.size() - hoff, pb.size() - po);
            if (hb.compare(hoff, take, pb.data() + po, take) != 0) return false;
            po += take;
            hoff += take;
            if (hoff == hb.size()) {
                hoff = 0;
                ++hi;
            }
        }
    }
    return true;                                            // the prompt ends inside (or at) the held ids: they spell it
}

/// The prompt tokens a slot's held conversation continues: the ids the two share from the start when the slot's
/// conversation goes on as this prompt (its reply the client sent back, cut into other pieces - `meet_held`, or the
/// bytes of its tail spelling the prompt's; `shared` is the ids the two share), else 0 - two conversations that share
/// a system prompt continue nothing of each other.  Never the prompt's last token, which starts the first window.
template <class Bytes>
int64_t slot_cover(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, int64_t shared, bool respell,
                   Bytes bytes) {
    if (n <= 0 || h <= 0) return 0;
    const HeldMeet m = meet_held(prompt, n, held, h, respell, bytes);
    if (m.held > 0) return std::min(m.held, n - 1);
    if (shared >= n) return n - 1;                          // the prompt is the start of the slot's conversation
    if (respell && shared > 0 && spells_the_prompt(prompt, n, held, h, shared, bytes)) return std::min(shared, n - 1);
    return 0;
}

/// The prompt with the held ids standing for the tokens they spell: the held sequence, then the prompt from `m.resume`.
template <class Out>
void splice_held(const int32_t* held, const HeldMeet& m, const int32_t* prompt, int64_t n, std::vector<Out>& out) {
    std::vector<Out> next;
    next.reserve((size_t) (m.held + n - m.resume));
    next.insert(next.end(), held, held + m.held);
    next.insert(next.end(), prompt + m.resume, prompt + n);
    out.swap(next);
}

}  // namespace basalt::program::serve
