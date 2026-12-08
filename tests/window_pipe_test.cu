// tests/window_pipe_test.cu - unit & parity tests for GPU window pipeline primitives.
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_pipe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::kernels;

#define CHECK_CUDA(expr)                                                                               \
    do {                                                                                               \
        const cudaError_t err_ = (expr);                                                               \
        if (err_ != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA failure at %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,       \
                         cudaGetErrorString(err_));                                                    \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

#define REQUIRE(cond, msg)                                                                             \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "ASSERTION FAILED at %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

void test_accept_solo_and_batch(cudaStream_t st) {
    GpuAcceptOut d_out;
    std::string err;
    REQUIRE(d_out.alloc(err), err.c_str());

    void* h_ptr = nullptr;
    void* d_ptr = nullptr;
    REQUIRE(alloc_mapped_host(sizeof(MappedWindowResult), &h_ptr, &d_ptr, err), err.c_str());
    auto* h_res = static_cast<MappedWindowResult*>(h_ptr);

    // Solo tests (S = 1): full accept, partial accept, zero accept, EOS mid-window, max_new mid-window.
    struct SoloCase {
        const char* name;
        std::vector<int32_t> win;
        std::vector<int32_t> out;
        int64_t pos0;
        int64_t rem;
        std::vector<int32_t> eos;
        int exp_a;
        int exp_keep;
        int exp_commit_keep;
        int exp_emit;
        int exp_stop;
        int32_t exp_anchor;
    };
    const std::vector<SoloCase> solo_cases = {
        {"full_accept", {10, 20, 30, 40}, {20, 30, 40, 50}, 100, 10, {2}, 3, 4, 4, 4, 0, 50},
        {"partial_accept", {10, 20, 30, 40}, {20, 99, 40, 50}, 200, 10, {2}, 1, 2, 2, 2, 0, 99},
        {"zero_accept", {10, 20, 30}, {77, 30, 99}, 50, 10, {2}, 0, 1, 1, 1, 0, 77},
        {"eos_mid_window_trunc", {10, 20, 2, 40}, {20, 2, 40, 50}, 300, 10, {2, 9}, 3, 4, 2, 2, 1, 2},
        {"eos_at_mismatch", {10, 20, 30, 40}, {20, 2, 40, 50}, 310, 10, {2, 9}, 1, 2, 2, 2, 1, 2},
        {"max_new_mid_window", {10, 20, 30, 40, 50}, {20, 30, 40, 50, 60}, 400, 3, {2}, 4, 5, 3, 3, 1, 40},
        {"single_row_eos", {10}, {9}, 12, 5, {2, 9}, 0, 1, 1, 1, 1, 9},
    };

    int32_t* d_win = nullptr;
    int32_t* d_tok = nullptr;
    CHECK_CUDA(cudaMalloc(&d_win, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tok, 64 * sizeof(int32_t)));

    uint32_t epoch = 10;
    for (const auto& c : solo_cases) {
        h_res->done_epoch = 0;
        CHECK_CUDA(cudaMemcpyAsync(d_win, c.win.data(), c.win.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_tok, c.out.data(), c.out.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        GpuAcceptArgs args{};
        args.n_segs = 1;
        args.epoch = ++epoch;
        args.n_eos = (int32_t) c.eos.size();
        for (size_t i = 0; i < c.eos.size(); ++i) args.eos_ids[i] = c.eos[i];
        args.row0[0] = 0;
        args.len[0] = (int32_t) c.win.size();
        args.pos0[0] = c.pos0;
        args.rem_tokens[0] = c.rem;

        gpu_accept_window(d_win, d_tok, args, d_out, static_cast<MappedWindowResult*>(d_ptr), st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        REQUIRE(h_res->done_epoch == epoch, c.name);
        REQUIRE(h_res->a[0] == c.exp_a, c.name);
        REQUIRE(h_res->keep[0] == c.exp_keep, c.name);
        REQUIRE(h_res->commit_keep[0] == c.exp_commit_keep, c.name);
        REQUIRE(h_res->emit_n[0] == c.exp_emit, c.name);
        REQUIRE(h_res->stop_flag[0] == c.exp_stop, c.name);
        REQUIRE(h_res->any_stop == c.exp_stop, c.name);
        REQUIRE(h_res->next_anchor[0] == c.exp_anchor, c.name);
        REQUIRE(h_res->next_pos[0] == c.pos0 + c.exp_commit_keep, c.name);
        for (size_t i = 0; i < c.out.size(); ++i) {
            REQUIRE(h_res->outv[i] == c.out[i], c.name);
        }
    }

    // Batch test (S = 4) with heterogeneous lengths, EOS in seg 2, max_new in seg 3.
    const std::vector<int32_t> b_win = {
        101, 102, 103, 104, // seg 0 (len 4): all accepted -> outv {102,103,104,105}, a=3, keep=4, commit=4, anchor=105
        10, 11, 12,         // seg 1 (len 3): partial -> outv {11,99,12}, a=1, keep=2, commit=2, anchor=99
        20, 21, 22, 23,     // seg 2 (len 4): EOS=2 at idx 2 -> outv {21,22,2,24}, a=2, keep=3, commit=3, emit=3, stop=1, anchor=2
        30, 31, 32,         // seg 3 (len 3): rem=1 stops at 0 -> outv {31,32,33}, a=2, keep=3, commit=1, emit=1, stop=1, anchor=31
    };
    const std::vector<int32_t> b_out = {
        102, 103, 104, 105,
        11, 99, 12,
        21, 22, 2, 24,
        31, 32, 33,
    };
    h_res->done_epoch = 0;
    CHECK_CUDA(cudaMemcpyAsync(d_win, b_win.data(), b_win.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_tok, b_out.data(), b_out.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    GpuAcceptArgs bargs{};
    bargs.n_segs = 4;
    bargs.epoch = ++epoch;
    bargs.n_eos = 1;
    bargs.eos_ids[0] = 2;
    bargs.row0[0] = 0;  bargs.len[0] = 4; bargs.pos0[0] = 10; bargs.rem_tokens[0] = 10;
    bargs.row0[1] = 4;  bargs.len[1] = 3; bargs.pos0[1] = 20; bargs.rem_tokens[1] = 10;
    bargs.row0[2] = 7;  bargs.len[2] = 4; bargs.pos0[2] = 30; bargs.rem_tokens[2] = 10;
    bargs.row0[3] = 11; bargs.len[3] = 3; bargs.pos0[3] = 40; bargs.rem_tokens[3] = 1;

    gpu_accept_window(d_win, d_tok, bargs, d_out, static_cast<MappedWindowResult*>(d_ptr), st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    REQUIRE(h_res->done_epoch == epoch, "batch epoch");
    REQUIRE(h_res->n_segs == 4 && h_res->any_stop == 1, "batch any_stop");
    REQUIRE(h_res->a[0] == 3 && h_res->commit_keep[0] == 4 && h_res->next_anchor[0] == 105 && h_res->next_pos[0] == 14, "seg0");
    REQUIRE(h_res->a[1] == 1 && h_res->commit_keep[1] == 2 && h_res->next_anchor[1] == 99 && h_res->next_pos[1] == 22, "seg1");
    REQUIRE(h_res->a[2] == 2 && h_res->commit_keep[2] == 3 && h_res->stop_flag[2] == 1 && h_res->next_anchor[2] == 2 && h_res->next_pos[2] == 33, "seg2");
    REQUIRE(h_res->a[3] == 2 && h_res->keep[3] == 3 && h_res->commit_keep[3] == 1 && h_res->stop_flag[3] == 1 && h_res->next_anchor[3] == 31 && h_res->next_pos[3] == 41, "seg3");

    // Verify device array mirrors m_res too.
    int32_t d_ck[4] = {};
    int32_t d_anch[4] = {};
    CHECK_CUDA(cudaMemcpyAsync(d_ck, d_out.d_commit_keep, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaMemcpyAsync(d_anch, d_out.d_next_anchor, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    for (int s = 0; s < 4; ++s) {
        REQUIRE(d_ck[s] == h_res->commit_keep[s], "d_commit_keep mirror");
        REQUIRE(d_anch[s] == h_res->next_anchor[s], "d_next_anchor mirror");
    }

    CHECK_CUDA(cudaFree(d_win));
    CHECK_CUDA(cudaFree(d_tok));
    free_mapped_host(h_ptr);
    d_out.free();
    std::printf("PASS: test_accept_solo_and_batch\n");
}

void test_penalty_ring_materialize_and_update(cudaStream_t st) {
    std::mt19937 rng(42);
    auto gen_toks = [&](size_t n) {
        std::vector<int32_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = (int32_t) (rng() % 50000);
        return v;
    };

    const std::vector<int64_t> seed_lens = {0, 1, 7, 256, 4095, 4096, 4097, 8200};
    for (int64_t n0 : seed_lens) {
        GpuPenaltyRing ring;
        std::string err;
        REQUIRE(ring.alloc(err), err.c_str());

        std::vector<int32_t> hist = gen_toks((size_t) n0);
        REQUIRE(ring.seed(hist.data(), n0, st, err), err.c_str());
        // Test immediate consecutive seed() on small subset works cleanly thanks to seed_ev_.
        if (n0 > 4096) {
            hist.push_back(77777);
            REQUIRE(ring.seed(hist.data(), (int64_t) hist.size(), st, err), err.c_str());
        }

        const int pen_n = 256;
        const int T = 6;
        std::vector<int32_t> win(T);
        for (int i = 0; i < T; ++i) win[i] = 90000 + i;

        int32_t* d_win = nullptr;
        int32_t* d_out = nullptr;
        CHECK_CUDA(cudaMalloc(&d_win, T * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out, (size_t) T * pen_n * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_win, win.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        GpuPenaltyBatchArgs args{};
        args.n_segs = 1;
        args.max_pen_h = pen_n;
        args.row0[0] = 0;
        args.seg_len[0] = T;
        args.pen_n[0] = pen_n;
        args.d_ring[0] = ring.d_ring;
        args.d_len[0] = ring.d_len;
        args.d_undo_tok[0] = ring.d_undo_tok;
        args.d_undo_old_len[0] = ring.d_undo_old_len;
        args.d_undo_count[0] = ring.d_undo_count;
        args.d_undo_head[0] = ring.d_undo_head;

        gpu_penalty_ring_materialize(args, T, d_win, d_out, st);
        std::vector<int32_t> got((size_t) T * pen_n);
        std::vector<int32_t> ref((size_t) T * pen_n);
        CHECK_CUDA(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        penalty_rows(hist.data(), (int64_t) hist.size(), win.data(), T, pen_n, ref.data());
        REQUIRE(got == ref, "solo materialize mismatch");

        // Update ring with d_commit_keep == nullptr (uses seg_len=4) and compare next window across wraparound.
        args.seg_len[0] = 4;
        gpu_penalty_ring_update(args, d_win, nullptr, st);
        for (int i = 0; i < 4; ++i) hist.push_back(win[i]);

        std::vector<int32_t> win2 = {88001, 88002, 88003, 88004, 88005};
        CHECK_CUDA(cudaMemcpyAsync(d_win, win2.data(), win2.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        args.seg_len[0] = (int32_t) win2.size();
        gpu_penalty_ring_materialize(args, (int) win2.size(), d_win, d_out, st);
        got.resize(win2.size() * pen_n);
        ref.resize(win2.size() * pen_n);
        CHECK_CUDA(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        penalty_rows(hist.data(), (int64_t) hist.size(), win2.data(), (int) win2.size(), pen_n, ref.data());
        REQUIRE(got == ref, "post-update materialize mismatch");

        CHECK_CUDA(cudaFree(d_win));
        CHECK_CUDA(cudaFree(d_out));
        ring.free();
    }

    // Batch test S = 4 with mixed pen_n = {0, 64, 256, 512} across wraparound, plus device d_commit_keep.
    constexpr int S = 4;
    const int pen_ns[S] = {0, 64, 256, 512};
    const int max_pen_h = 512;
    const int64_t init_lens[S] = {10, 4094, 4096, 5000};
    const int seg_lens[S] = {4, 5, 3, 6};
    const int keeps[S] = {2, 5, 1, 4};

    GpuPenaltyRing rings[S];
    std::vector<std::vector<int32_t>> host_hist(S);
    GpuPenaltyBatchArgs bargs{};
    bargs.n_segs = S;
    bargs.max_pen_h = max_pen_h;

    int total_rows = 0;
    std::string err;
    for (int s = 0; s < S; ++s) {
        host_hist[s] = gen_toks((size_t) init_lens[s]);
        if (pen_ns[s] > 0) {
            REQUIRE(rings[s].seed(host_hist[s].data(), init_lens[s], st, err), err.c_str());
        }
        bargs.row0[s] = total_rows;
        bargs.seg_len[s] = seg_lens[s];
        bargs.pen_n[s] = pen_ns[s];
        bargs.d_ring[s] = rings[s].d_ring;
        bargs.d_len[s] = rings[s].d_len;
        bargs.d_undo_tok[s] = rings[s].d_undo_tok;
        bargs.d_undo_old_len[s] = rings[s].d_undo_old_len;
        bargs.d_undo_count[s] = rings[s].d_undo_count;
        bargs.d_undo_head[s] = rings[s].d_undo_head;
        total_rows += seg_lens[s];
    }

    std::vector<int32_t> bwin = gen_toks((size_t) total_rows);
    int32_t* d_bwin = nullptr;
    int32_t* d_bout = nullptr;
    int32_t* d_keep = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bwin, (size_t) total_rows * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bout, (size_t) total_rows * max_pen_h * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_keep, S * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_bwin, bwin.data(), (size_t) total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_keep, keeps, S * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    gpu_penalty_ring_materialize(bargs, total_rows, d_bwin, d_bout, st);
    gpu_penalty_ring_update(bargs, d_bwin, d_keep, st);

    std::vector<int32_t> bgot((size_t) total_rows * max_pen_h);
    CHECK_CUDA(cudaMemcpyAsync(bgot.data(), d_bout, bgot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaStreamSynchronize(st));

    for (int s = 0; s < S; ++s) {
        const int rows = seg_lens[s];
        const int r0 = bargs.row0[s];
        if (pen_ns[s] > 0) {
            std::vector<int32_t> sref((size_t) rows * pen_ns[s]);
            penalty_rows(host_hist[s].data(), (int64_t) host_hist[s].size(), bwin.data() + r0, rows, pen_ns[s],
                         sref.data());
            const int left_pad = max_pen_h - pen_ns[s];
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < left_pad; ++k) {
                    REQUIRE(bgot[(size_t) (r0 + r) * max_pen_h + k] == -1, "left_pad != -1");
                }
                for (int k = 0; k < pen_ns[s]; ++k) {
                    REQUIRE(bgot[(size_t) (r0 + r) * max_pen_h + left_pad + k] == sref[(size_t) r * pen_ns[s] + k],
                            "batch materialize row mismatch");
                }
            }
        } else {
            for (int r = 0; r < rows; ++r)
                for (int k = 0; k < max_pen_h; ++k)
                    REQUIRE(bgot[(size_t) (r0 + r) * max_pen_h + k] == -1, "pen_n==0 row != -1");
        }
        for (int j = 0; j < keeps[s]; ++j) host_hist[s].push_back(bwin[r0 + j]);
    }

    // Materialize a second batch round after d_commit_keep updates across 4096 wraparound!
    std::vector<int32_t> bwin2 = gen_toks((size_t) total_rows);
    CHECK_CUDA(cudaMemcpyAsync(d_bwin, bwin2.data(), (size_t) total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    gpu_penalty_ring_materialize(bargs, total_rows, d_bwin, d_bout, st);
    CHECK_CUDA(cudaMemcpyAsync(bgot.data(), d_bout, bgot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaStreamSynchronize(st));

    for (int s = 0; s < S; ++s) {
        if (pen_ns[s] == 0) continue;
        const int rows = seg_lens[s];
        const int r0 = bargs.row0[s];
        const int left_pad = max_pen_h - pen_ns[s];
        std::vector<int32_t> sref((size_t) rows * pen_ns[s]);
        penalty_rows(host_hist[s].data(), (int64_t) host_hist[s].size(), bwin2.data() + r0, rows, pen_ns[s], sref.data());
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < pen_ns[s]; ++k) {
                REQUIRE(bgot[(size_t) (r0 + r) * max_pen_h + left_pad + k] == sref[(size_t) r * pen_ns[s] + k],
                        "batch round2 materialize mismatch");
            }
        }
    }

    CHECK_CUDA(cudaFree(d_bwin));
    CHECK_CUDA(cudaFree(d_bout));
    CHECK_CUDA(cudaFree(d_keep));
    for (int s = 0; s < S; ++s) rings[s].free();
    std::printf("PASS: test_penalty_ring_materialize_and_update\n");
}

void test_penalty_ring_rollback(cudaStream_t st) {
    GpuPenaltyRing ring;
    std::string err;
    REQUIRE(ring.alloc(err), err.c_str());

    // Start at length 4093 so pushes wrap directly over indices 4093..4095, 0..10 (overwriting 0..10!).
    const int64_t n0 = 4093;
    std::vector<int32_t> base(n0);
    for (int64_t i = 0; i < n0; ++i) base[(size_t) i] = (int32_t) (10000 + i);
    REQUIRE(ring.seed(base.data(), n0, st, err), err.c_str());

    const int pen_n = 32;
    GpuPenaltyBatchArgs args{};
    args.n_segs = 1;
    args.max_pen_h = pen_n;
    args.row0[0] = 0;
    args.pen_n[0] = pen_n;
    args.d_ring[0] = ring.d_ring;
    args.d_len[0] = ring.d_len;
    args.d_undo_tok[0] = ring.d_undo_tok;
    args.d_undo_old_len[0] = ring.d_undo_old_len;
    args.d_undo_count[0] = ring.d_undo_count;
    args.d_undo_head[0] = ring.d_undo_head;

    int32_t* d_win = nullptr;
    int32_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_win, 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t) 16 * pen_n * sizeof(int32_t)));

    // Push 3 windows: len 4093 -> 4098 -> 4102 -> 4107.
    const int keeps[3] = {5, 4, 5};
    std::vector<int32_t> wtoks[3] = {
        {701, 702, 703, 704, 705},
        {801, 802, 803, 804},
        {901, 902, 903, 904, 905},
    };
    for (int w = 0; w < 3; ++w) {
        args.seg_len[0] = keeps[w];
        CHECK_CUDA(cudaMemcpyAsync(d_win, wtoks[w].data(), (size_t) keeps[w] * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        gpu_penalty_ring_update(args, d_win, nullptr, st);
    }
    CHECK_CUDA(cudaStreamSynchronize(st));

    // Rollback to mid-window-1 (len = 4093 + 5 + 2 = 4100), check exact_ok and materialized tail.
    bool ok = false;
    REQUIRE(gpu_penalty_ring_rollback(ring, 4100, st, ok, err), err.c_str());
    REQUIRE(ok, "mid-window rollback failed");

    std::vector<int32_t> expected_hist = base;
    for (int i = 0; i < 5; ++i) expected_hist.push_back(wtoks[0][i]);
    for (int i = 0; i < 2; ++i) expected_hist.push_back(wtoks[1][i]);

    const std::vector<int32_t> probe = {12345};
    args.seg_len[0] = 1;
    CHECK_CUDA(cudaMemcpyAsync(d_win, probe.data(), sizeof(int32_t), cudaMemcpyHostToDevice, st));
    gpu_penalty_ring_materialize(args, 1, d_win, d_out, st);
    std::vector<int32_t> got(pen_n), ref(pen_n);
    CHECK_CUDA(cudaMemcpyAsync(got.data(), d_out, pen_n * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    penalty_rows(expected_hist.data(), (int64_t) expected_hist.size(), probe.data(), 1, pen_n, ref.data());
    REQUIRE(got == ref, "post-mid-rollback materialize mismatch");

    // Push another window from 4100 -> 4104, then roll all the way back to 4093 (verifying old slot 0..4 preserved too!).
    const std::vector<int32_t> wnew = {991, 992, 993, 994};
    args.seg_len[0] = 4;
    CHECK_CUDA(cudaMemcpyAsync(d_win, wnew.data(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    gpu_penalty_ring_update(args, d_win, nullptr, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    REQUIRE(gpu_penalty_ring_rollback(ring, 4093, st, ok, err), err.c_str());
    REQUIRE(ok, "full rollback to 4093 failed");

    // Check slot[0]..slot[10] of ring still equal original base[0]..base[10] AND ring.len == 4093!
    std::vector<int32_t> ring_head(16);
    int64_t rlen = 0;
    CHECK_CUDA(cudaMemcpyAsync(ring_head.data(), ring.d_ring, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaMemcpyAsync(&rlen, ring.d_len, sizeof(int64_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    REQUIRE(rlen == 4093, "rlen != 4093");
    for (int i = 0; i < 16; ++i) REQUIRE(ring_head[i] == base[i], "wrapped ring entry not restored");

    // Exceed kPenaltyUndoDepth (4): push 5 windows -> rollback before undo depth returns exact_ok = false cleanly.
    const std::vector<int32_t> step1 = {11};
    CHECK_CUDA(cudaMemcpyAsync(d_win, step1.data(), sizeof(int32_t), cudaMemcpyHostToDevice, st));
    args.seg_len[0] = 1;
    for (int k = 0; k < 5; ++k) gpu_penalty_ring_update(args, d_win, nullptr, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    REQUIRE(gpu_penalty_ring_rollback(ring, 4093, st, ok, err), err.c_str());
    REQUIRE(!ok, "expected exact_ok=false past kPenaltyUndoDepth");

    CHECK_CUDA(cudaFree(d_win));
    CHECK_CUDA(cudaFree(d_out));
    ring.free();
    std::printf("PASS: test_penalty_ring_rollback\n");
}

__global__ void inc_counter_kernel(int32_t* cnt) {
    if (threadIdx.x == 0) *cnt += 1;
}

void test_prepare_dflash2_meta(cudaStream_t st) {
    int32_t *d_anchor = nullptr, *d_meta = nullptr;
    int64_t* d_pos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos, sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_meta, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(d_meta, 0, 64 * sizeof(int32_t)));

    const int32_t h_anchor = 4242;
    const int64_t h_pos = 12345;
    CHECK_CUDA(cudaMemcpyAsync(d_anchor, &h_anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_pos, &h_pos, sizeof(int64_t), cudaMemcpyHostToDevice, st));

    // Case 1: tripled=true (block=8 -> meta[0]=anchor, meta[1+3*t..3+3*t]=pos+t).
    gpu_prepare_dflash2_meta(d_anchor, d_pos, 8, d_meta, true, st);
    std::vector<int32_t> got(1 + 3 * 8, -1);
    CHECK_CUDA(cudaMemcpyAsync(got.data(), d_meta, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    REQUIRE(got[0] == h_anchor, "tripled anchor");
    for (int t = 0; t < 8; ++t) {
        for (int k = 0; k < 3; ++k)
            REQUIRE(got[1 + 3 * t + k] == (int32_t) (h_pos + t), "tripled pos");
    }

    // Case 2: tripled=false (meta[0]=anchor, meta[1]=pos).
    CHECK_CUDA(cudaMemsetAsync(d_meta, 0, 64 * sizeof(int32_t), st));
    gpu_prepare_dflash2_meta(d_anchor, d_pos, 8, d_meta, false, st);
    std::vector<int32_t> got2(2, -1);
    CHECK_CUDA(cudaMemcpyAsync(got2.data(), d_meta, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    REQUIRE(got2[0] == h_anchor && got2[1] == (int32_t) h_pos, "pair meta");

    CHECK_CUDA(cudaFree(d_anchor));
    CHECK_CUDA(cudaFree(d_pos));
    CHECK_CUDA(cudaFree(d_meta));
    std::printf("PASS: test_prepare_dflash2_meta\n");
}

void test_draft_pub_and_cond_flags(cudaStream_t st) {
    // 1. MappedDraftPub test.
    void* pub_h = nullptr;
    void* pub_d = nullptr;
    std::string err;
    REQUIRE(alloc_mapped_host(sizeof(MappedDraftPub), &pub_h, &pub_d, err), err.c_str());
    auto* m_pub = static_cast<MappedDraftPub*>(pub_h);
    m_pub->done_epoch = 0;

    int32_t* d_toks = nullptr;
    float* d_confs = nullptr;
    const std::vector<int32_t> h_toks = {101, 102, 103};
    const std::vector<float> h_confs = {0.9f, 0.8f, 0.7f};
    CHECK_CUDA(cudaMalloc(&d_toks, 3 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_confs, 3 * sizeof(float)));
    CHECK_CUDA(cudaMemcpyAsync(d_toks, h_toks.data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_confs, h_confs.data(), 3 * sizeof(float), cudaMemcpyHostToDevice, st));

    GpuDraftPubArgs pargs{};
    pargs.n_segs = 1;
    pargs.epoch = 55;
    pargs.n_draft[0] = 3;
    pargs.static_anchor[0] = 42;
    pargs.static_pos[0] = 999;
    pargs.d_tokens[0] = d_toks;
    pargs.d_conf[0] = d_confs;
    gpu_publish_draft_tokens(pargs, static_cast<MappedDraftPub*>(pub_d), st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    REQUIRE(m_pub->done_epoch == 55, "MappedDraftPub epoch");
    REQUIRE(m_pub->n_draft[0] == 3 && m_pub->anchor[0] == 42 && m_pub->pos[0] == 999, "MappedDraftPub meta");
    for (int i = 0; i < 3; ++i) {
        REQUIRE(m_pub->tokens[i] == h_toks[i], "MappedDraftPub token");
        REQUIRE(m_pub->conf[i] == h_confs[i], "MappedDraftPub conf");
    }
    CHECK_CUDA(cudaFree(d_toks));
    CHECK_CUDA(cudaFree(d_confs));
    free_mapped_host(pub_h);

    // 2. cudaGraphCondTypeIf + gpu_set_cond_from_flags(..., d_cond_ran) + gpu_publish_draft_tokens(..., d_ran)
    //    across all 4 combinations of (any_stop, host_yield) in {0, 1}^2.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    void *yf_h = nullptr, *yf_d = nullptr, *pub_h2 = nullptr, *pub_d2 = nullptr;
    REQUIRE(alloc_mapped_host(sizeof(uint32_t), &yf_h, &yf_d, err), err.c_str());
    REQUIRE(alloc_mapped_host(sizeof(MappedDraftPub), &pub_h2, &pub_d2, err), err.c_str());
    auto* yield_h = static_cast<uint32_t*>(yf_h);
    auto* m_pub2 = static_cast<MappedDraftPub*>(pub_h2);
    m_pub2->done_epoch = 0;

    uint32_t *d_stop = nullptr, *d_cond_ran = nullptr;
    int32_t *d_cnt = nullptr, *d_toks2 = nullptr, *d_anchor2 = nullptr;
    int64_t* d_pos2 = nullptr;
    const std::vector<int32_t> h_toks2 = {701, 702, 703};
    CHECK_CUDA(cudaMalloc(&d_stop, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_cond_ran, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_cnt, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_toks2, 3 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anchor2, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos2, sizeof(int64_t)));
    CHECK_CUDA(cudaMemset(d_cnt, 0, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_toks2, h_toks2.data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    const int32_t a2 = 555;
    const int64_t p2 = 888;
    CHECK_CUDA(cudaMemcpyAsync(d_anchor2, &a2, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_pos2, &p2, sizeof(int64_t), cudaMemcpyHostToDevice, st));

    cudaGraph_t graph = nullptr;
    CHECK_CUDA(cudaGraphCreate(&graph, 0));
    cudaGraphConditionalHandle handle{};
    CHECK_CUDA(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault));

    cudaStream_t cap_st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal));
    REQUIRE(gpu_set_cond_from_flags((unsigned long long) handle, d_stop, static_cast<const uint32_t*>(yf_d), cap_st,
                                    d_cond_ran),
            "gpu_set_cond_from_flags failed");
    cudaGraph_t g0 = nullptr;
    CHECK_CUDA(cudaStreamEndCapture(cap_st, &g0));
    cudaGraphNode_t prev = nullptr;
    CHECK_CUDA(cudaGraphAddChildGraphNode(&prev, graph, nullptr, 0, g0));
    cudaGraphDestroy(g0);

    cudaGraphNodeParams cparams{};
    cparams.type = cudaGraphNodeTypeConditional;
    cparams.conditional.handle = handle;
    cparams.conditional.type = cudaGraphCondTypeIf;
    cparams.conditional.size = 1;
    cudaGraphNode_t cond_node = nullptr;
    CHECK_CUDA(cudaGraphAddNode(&cond_node, graph, &prev, nullptr, 1, &cparams));
    cudaGraph_t body = cparams.conditional.phGraph_out[0];

    CHECK_CUDA(cudaStreamBeginCaptureToGraph(cap_st, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    inc_counter_kernel<<<1, 1, 0, cap_st>>>(d_cnt);
    CHECK_CUDA(cudaStreamEndCapture(cap_st, &body));
    CHECK_CUDA(cudaStreamDestroy(cap_st));

    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));

    uint32_t epoch_ctr = 100;
    struct Case { uint32_t stop, yield; int exp_cnt, exp_nd; };
    const Case cases[4] = {
        {0u, 0u, 1, 3},
        {0u, 1u, 1, 0},
        {1u, 0u, 1, 0},
        {1u, 1u, 1, 0},
    };
    for (int ci = 0; ci < 4; ++ci) {
        const Case& tc = cases[ci];
        *yield_h = tc.yield;
        CHECK_CUDA(cudaMemcpyAsync(d_stop, &tc.stop, sizeof(uint32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        GpuDraftPubArgs pa2{};
        pa2.n_segs = 1;
        pa2.epoch = ++epoch_ctr;
        pa2.n_draft[0] = 3;
        pa2.d_anchor = d_anchor2;
        pa2.d_pos = d_pos2;
        pa2.d_tokens[0] = d_toks2;
        pa2.d_ran = d_cond_ran;
        gpu_publish_draft_tokens(pa2, static_cast<MappedDraftPub*>(pub_d2), st);
        int32_t h_cnt = -1;
        CHECK_CUDA(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        REQUIRE(h_cnt == tc.exp_cnt, "cond counter mismatch");
        REQUIRE(m_pub2->done_epoch == epoch_ctr, "cond pub epoch mismatch");
        REQUIRE(m_pub2->n_draft[0] == tc.exp_nd, "cond pub n_draft mismatch");
        REQUIRE(m_pub2->anchor[0] == a2 && m_pub2->pos[0] == p2, "cond pub anchor/pos mismatch");
        if (tc.exp_nd == 3) {
            for (int k = 0; k < 3; ++k) REQUIRE(m_pub2->tokens[k] == h_toks2[k], "cond pub tok mismatch");
        }
    }

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaFree(d_stop));
    CHECK_CUDA(cudaFree(d_cond_ran));
    CHECK_CUDA(cudaFree(d_cnt));
    CHECK_CUDA(cudaFree(d_toks2));
    CHECK_CUDA(cudaFree(d_anchor2));
    CHECK_CUDA(cudaFree(d_pos2));
    free_mapped_host(yf_h);
    free_mapped_host(pub_h2);
    std::printf("PASS: test_draft_pub_and_cond_flags\n");
#else
    std::printf("SKIP: cudaGraphCondTypeIf requires CUDART >= 12.4\n");
#endif
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("No CUDA device; skipping window_pipe_test\n");
        return 77;
    }
    CHECK_CUDA(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    test_accept_solo_and_batch(st);
    test_penalty_ring_materialize_and_update(st);
    test_penalty_ring_rollback(st);
    test_prepare_dflash2_meta(st);
    test_draft_pub_and_cond_flags(st);

    CHECK_CUDA(cudaStreamDestroy(st));
    return 0;
}
