#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_f16.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/log.hpp"
#include <algorithm>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::fp4_fused() {
    if (static bool said = false; !said) {
        said = true;
        basalt::log::info("basalt", "prompt experts on the fused flat NVFP4 kernels (GPU-grouped)");
    }
    const int E = (int) m.g->n_expert;
    const Fp4FusedPtrs fp = fp4_fused_ptrs(m.Xq, m.Hq, m.GU, m.T, E);
    if (m.mixed32_ok) fp4::quantize_tokens(m.mixed, T, N, N, fp.a4x, fp.gsx, m.cs);
    else fp4::quantize_tokens_f16(m.mixed_h, T, N, N, fp.a4x, fp.gsx, m.cs);
    fused::group(m.ids, T * K, (int) K, E, fp.grp, m.slot_dev, m.src_dev, m.cs);
    // Tables layout in moe_fused.cu: cnt[E] at offset 0, off[E + 1] immediately after at offset E.
    const int32_t* off_dev = reinterpret_cast<const int32_t*>(fp.grp) + E;
    fp4::plan_blocks(off_dev, E, fp.tile_off, fp.blk_off, m.cs, fp.blk_gate);
    // the TMA down product leaves BF16 slot rows in Dm's region
    const bool tma = fp4::tma_fits((int) N, (int) FF);
    const auto& f = lay.fmt[(size_t) l];
    const size_t per = (size_t) std::min<int>(fp4::kMaxBatch, std::max(1, m.ring / 3));
    size_t k = seq_start[(size_t) l];
    const size_t kend = seq_start[(size_t) l + 1];
    for (int32_t e = 0; e < E;) {
        fp4::Batch b;
        const int32_t e0 = e;
        const size_t k0 = k;
        for (; e < E && e - e0 < fp4::kMaxBatch; ++e) {
            if (k < kend && seq[k].e == e) {
                if (k - k0 == per) break;
                b.blob[e - e0] = m.stage_dev[k % (size_t) m.ring];
                ++k;
            } else {
                const int32_t rs = m.host_res && m.cache ? m.host_res[(size_t) l * (size_t) E + (size_t) e] : -1;
                if (rs < 0) {
                    err = "prefill: an expert is neither resident nor streamed";
                    return false;
                }
                b.blob[e - e0] = m.cache->device_slot(rs);
                ++owner.stats_.experts_resident;
            }
        }
        b.n = e - e0;
        b.bounds = off_dev + e0;
        b.tile_off = fp.tile_off + e0;
        b.blk_off = fp.blk_off + e0;
        b.blk_gate = fp.blk_gate + e0;
        b.ids = m.src_dev;
        b.a4x = fp.a4x;
        b.gsx = fp.gsx;
        b.tokens = T;
        b.total_rows = T * K;
        b.down_off = f.down_off;
        b.tail_off = f.bytes - f.tail;
        b.h_bf16 = reinterpret_cast<uint16_t*>(m.H);
        b.a4h = fp.a4h;
        b.gsh = fp.gsh;
        b.dm = m.Dm;
        b.n_embd = (int) N; b.ff = (int) FF;
        if (tma) b.dm16 = reinterpret_cast<uint16_t*>(m.Dm);
        if (k > k0) {
            wait_issued(k - 1);
            cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
        }
        core::progress_beat();
        fp4::run_batch(b, m.cs);
        if (k > k0) {
            const int rel = (int) ((k - 1) % (size_t) m.ring);
            cudaEventRecord(m.used[rel], m.cs);
            for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
            consumed = k;
            give_back(consumed);
        }
    }
    return true;
}

bool Prefill::Run::Chunk::Experts::e4m3_fused() {
    if (static bool said = false; !said) {
        said = true;
        basalt::log::info("basalt", "prompt experts on Ada NVFP4 -> FP8 E4M3 Tensor Core kernels (GPU-grouped)");
    }
    const int E = (int) m.g->n_expert;
    if (E <= 0 || E > f16::kPlanBlockThreads) {
        err = "prefill e4m3: unsupported expert count";
        return false;
    }
    const E4m3FusedPtrs ep = e4m3_fused_ptrs(m.Xq, m.Hq, m.H, m.GU, m.T, E);
    if (m.mixed32_ok) f16::tokens_e4m3(m.mixed, T, N, N, ep.x_e4m3, ep.x_sc, m.cs);
    else f16::tokens_e4m3_f16(m.mixed_h, T, N, N, ep.x_e4m3, ep.x_sc, m.cs);
    fused::group(m.ids, T * K, (int) K, E, ep.grp, m.slot_dev, m.src_dev, m.cs);
    const int32_t* off_dev = reinterpret_cast<const int32_t*>(ep.grp) + E;
    const auto& f = lay.fmt[(size_t) l];
    const size_t per = (size_t) std::max(1, m.ring / 3);
    size_t k = stream_all ? seq_start[(size_t) l] : 0;
    const size_t kend = stream_all ? seq_start[(size_t) l + 1] : 0;
    const uint8_t* ptrs[f16::kPlanBlockThreads];
    for (int32_t e = 0; e < E;) {
        const int32_t e0 = e;
        const size_t k0 = k;
        for (; e < E && e - e0 < f16::kPlanBlockThreads; ++e) {
            if (k < kend && seq[k].e == e) {
                if (k - k0 == per) break;
                ptrs[e - e0] = m.stage_dev[k % (size_t) m.ring];
                ++k;
            } else {
                const int32_t rs = m.host_res && m.cache ? m.host_res[(size_t) l * (size_t) E + (size_t) e] : -1;
                if (rs < 0) {
                    err = "prefill: an expert is neither resident nor streamed";
                    return false;
                }
                ptrs[e - e0] = m.cache->device_slot(rs);
                ++owner.stats_.experts_resident;
            }
        }
        const int n = e - e0;
        if (k > k0) {
            wait_issued(k - 1);
            cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
        }
        core::progress_beat();
        f16::put_ptr_table(ep.table, n, ptrs, m.cs);
        f16::plan_blocks(off_dev + e0, n, ep.blk_off, m.cs);
        f16::Product gu;
        gu.type = 40;
        gu.stages = 2;
        gu.table = ep.table;
        gu.w_rows = 2 * FF;
        gu.w_cols = N;
        gu.n = n;
        gu.bounds = off_dev + e0;
        gu.blk_off = ep.blk_off;
        gu.blocks = f16::max_blocks(T * K, n);
        gu.a_e4m3 = ep.x_e4m3;
        gu.a_scales_e4m3 = ep.x_sc;
        gu.ids = m.src_dev;
        gu.lda = N;
        gu.swiglu = true;
        gu.tail_off = f.bytes - f.tail;
        gu.h = ep.h16;
        gu.ld_h = FF;
        f16::run_e4m3(gu, m.cs);
        if (n == E) f16::tokens_e4m3_f16(ep.h16, T * K, FF, FF, ep.h_e4m3, ep.h_sc, m.cs);
        else f16::tokens_e4m3_f16_span(ep.h16, off_dev + e0, n, T * K, FF, FF, ep.h_e4m3, ep.h_sc, m.cs);
        f16::Product dn = gu;
        dn.swiglu = false;
        dn.w_off = f.down_off;
        dn.w_rows = N;
        dn.w_cols = FF;
        dn.a_e4m3 = ep.h_e4m3;
        dn.a_scales_e4m3 = ep.h_sc;
        dn.ids = nullptr;
        dn.lda = FF;
        dn.h = nullptr;
        dn.dst = m.Dm;
        dn.dst_ids = nullptr;
        dn.ld_dst = N;
        f16::run_e4m3(dn, m.cs);
        if (k > k0) {
            const int rel = (int) ((k - 1) % (size_t) m.ring);
            cudaEventRecord(m.used[rel], m.cs);
            for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
            consumed = k;
            give_back(consumed);
        }
    }
    return true;
}

void Prefill::Run::Chunk::Experts::Group::fp4_flush() {
    if (fp4_n == 0) return;
    if (gg_nslots > 0) cudaStreamWaitEvent(m.cs, m.copied[gg_slots[gg_nslots - 1]], 0);
    const Fp4Ptrs fp = fp4_ptrs(m.Xq, m.Hq, m.T, m.g->n_expert);
    // runs of consecutive experts of at most the rows H holds: H indexes a run's own rows, the
    // layer's Dm and row -> token table the absolute ones
    fp4::Group fg;
    fg.n = fp4_n;
    for (int i = 0; i < fp4_n; ++i) fg.blob[i] = fp4_blob[i];
    fg.bounds_host = m.bounds_host.data() + fp4_j0;
    fg.bounds_dev = m.bounds_dev + fp4_j0;
    fg.ids = m.src_dev; fg.a4x = fp.a4x; fg.gsx = fp.gsx; fg.tokens = T;
    fg.down_off = lay.fmt[(size_t) l].down_off;
    fg.tail_off = lay.fmt[(size_t) l].bytes - lay.fmt[(size_t) l].tail;
    fg.h = m.H; fg.dm = m.Dm;
    fg.n_embd = (int) N; fg.ff = (int) FF;
    fg.a4h = fp.a4h; fg.gsh = fp.gsh; fg.toh = fp.toh; fg.rel = fp.rel;
    fp4::run_group(fg, (int64_t) group_rows_cap((size_t) m.T), m.cs);
    if (gg_nslots > 0) {   // the blobs are read: give the ring slots back
        const int rel_slot = gg_slots[gg_nslots - 1];
        cudaEventRecord(m.used[rel_slot], m.cs);
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel_slot;
        gg_nslots = 0;
    }
    fp4_n = 0;
}

bool Prefill::Run::Chunk::Experts::Group::compute_fp4(size_t j, const uint8_t* blob_dev, int slot) {
    if (fp4_n == 0) fp4_j0 = j;
    fp4_blob[fp4_n++] = blob_dev;
    if (slot >= 0) gg_slots[gg_nslots++] = slot;
    // groups of MMQ_GROUP experts: the streamed walk's, and the staged walk's, whose ring
    // holds two groups (each copy is waited for before its expert joins the group)
    if ((group_gather || !stream_all) && j % MMQ_GROUP != MMQ_GROUP - 1 && j + 1 < order.size())
        return true;
    fp4_flush();
    return true;

}

}  // namespace basalt::prefill
