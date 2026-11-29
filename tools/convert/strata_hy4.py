"""Hy4-flash from Strata's .strata packs (huggingface.co/strata-engine/Hy4-Flash-Strata: SQ-64, SQ-96 or SQ-128 and the
Engram file they share), for src/models/hy4flash:

    python tools/convert/strata_hy4.py --pack Hy4-Flash-SQ-64.strata --engram Hy4-Flash-Engram-Q8.strata \\
        --manifest MANIFEST.json --tokenizer DIR --out Hy4-Flash-SQ-64-S4.basalt [--workers 8] [--dry-run]
    python tools/convert/strata_hy4.py --verify OUT.basalt --pack ... --manifest ...
    python tools/convert/strata_hy4.py --retype OUT.basalt --pack ... --manifest ...
    python tools/convert/strata_hy4.py --remeta OUT.basalt --manifest ... --tokenizer DIR

--retype brings a pack an earlier version of this file wrote to the current trunk types: the tensors whose type differs
go into a section of their own (model_file.append_section; nothing else moves, undo with model_file.undo_append from
OUT.basalt.retype-undo). --remeta rewrites the meta section of such a pack (the last section) with the current meta.gguf_kv,
in place: the file is then the bytes a fresh build writes (OUT.basalt.remeta-undo keeps the old header and meta).

--manifest is the pack's Section 0 as JSON (it is zstd in the file), --tokenizer the directory Strata's
terminal/tools/hy4_tokenizer.py writes from it (vocab.json, merges.txt, token_type.json, tokenizer.json,
chat_template.jinja). The .strata layout: Strata's engine/include/strata/artifact/strata_reader.hpp; the S_K codes:
include/basalt/ggml/ggml_common.h.

  experts / experts.layout  every routed expert as S4_K (ggml type 104) gate | up | down, then its 1,536 fp16 SwiGLU
                            divisors (the pack's per-expert vector before the gate rows) as a tail. The pack mixes
                            S2_K, S3_K and S4_K experts in a layer; S2_K and S3_K codes widen to S4_K without loss
                            (q + 6, q + 4: same steps, same values). Experts in id order.
  gguf                      the other tensors under llama.cpp's hy_v4_flash names (its conversion/hy_v4_flash.py at
                            0a054d0b0): S5_K, S6_K and S8_K projections as Q8_0 with the same codes (2q - (2^b - 1), or
                            q for S8_K) and each 64-value group's step (halved for S5/S6) rounded once to an fp16 block
                            scale; kv_b split into attn_k_b (transposed per head) and attn_v_b as llama.cpp does,
                            dequantized and rounded to Q8_0 as ggml's reference does; the Engram projections stacked as
                            llama.cpp stacks them; F32 as stored; Q8_ROW as F32. Exceptions, as src/models/hy4flash
                            reads them and the upstream packs store them: indexer.proj F32 (any source format,
                            dequantized), indexer_compressor_gate and _value Q8_0 (rounded as ggml's reference).
  dfly                      the DFly2 drafter as a safetensors file of BF16 tensors (its S4_K matrices dequantized,
                            its F32 tensors rounded to BF16).
  tokenizer/*               the given directory's files; tokenizer.json names the pre-tokenizer hy_v4 (tools/tokenizer.py).
  meta.engram               the Engram rows stay in the Engram file: its path, page layout and the hash constants.
  meta.gguf_kv              what a GGUF of the model carries and the engine reads (src/models/hy4flash/meta.hpp): the
                            geometry under llama.cpp's hy_v4_flash. prefix, the vocabulary and token types, the chat
                            template, the Engram token map.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, ModelFile, ModelWriter, Stream  # noqa: E402

BLOCK = {2: 70, 3: 102, 4: 134, 5: 166, 6: 198, 8: 262}
FMT_BITS = {"S2_K": 2, "S3_K": 3, "S4_K": 4, "S5_K": 5, "S6_K": 6, "S8_K": 8}
TYPE_ID = {"F32": 0, "Q8_0": 8, "S4_K": 104}
STRATA_ENGRAM_TYPE = 110        # meta.engram.type_id of Strata's rows: f32 scale + int8 values, whole rows in 4 KiB pages
P = "hy_v4_flash."
DFLY_PREFIX = "model.dfly_layers."
N_EXPERT_LAYERS_SQ = 3072       # bytes of the per-expert SwiGLU divisors (1,536 fp16)


class ConvertError(Exception):
    pass


# ------------------------------------------------------------------ the .strata container

def strata_sections(path: str) -> list[tuple[int, int, bytes, int, int]]:
    with open(path, "rb") as f:
        head = f.read(4096)
    if head[:8] != b"STRATA\x00\x01":
        raise ConvertError(f"{path}: not a .strata v1 file")
    n = struct.unpack_from("<H", head, 14)[0]
    return [struct.unpack_from("<QQ32sIIQ", head, 0x10 + 64 * i)[:5] for i in range(n)]


def pread(path: str, off: int, n: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(off)
        b = f.read(n)
    if len(b) != n:
        raise ConvertError(f"{path}: short read at {off}")
    return b


def expert_directory(path: str, secs) -> list[tuple]:
    off, length, _, _, flags = secs[3]
    rec = 34 if flags & 1 else 32
    raw = pread(path, off, length)
    return [struct.unpack_from("<HBBHHQIIII", raw, i * rec) for i in range(length // rec)]


# ------------------------------------------------------------------ S_K codes (value for value as Strata's dequant_sk_row)

def sk_blocks(raw: bytes, bits: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8)
    if b.size % BLOCK[bits]:
        raise ConvertError(f"{b.size} bytes are not whole S{bits}_K blocks")
    return b.reshape(-1, BLOCK[bits])


def sk_steps(blk: np.ndarray) -> np.ndarray:
    """[nb, 4] float32: d * (u / 255.0f) in single precision."""
    d = blk[:, 0:2].copy().view(np.float16).astype(np.float32)          # [nb, 1]
    u = blk[:, 2:6].astype(np.float32)
    return d * (u / np.float32(255.0))


def _crumbs(p: np.ndarray) -> np.ndarray:   # [nb, k] bytes of 2-bit fields -> [nb, 4k], byte j = values 4j .. 4j+3
    return np.stack([p & 3, (p >> 2) & 3, (p >> 4) & 3, p >> 6], axis=-1).reshape(p.shape[0], -1)


def _nibbles(p: np.ndarray) -> np.ndarray:  # [nb, k] -> [nb, 2k], byte j = values 2j, 2j+1
    return np.stack([p & 15, p >> 4], axis=-1).reshape(p.shape[0], -1)


def sk_codes(blk: np.ndarray, bits: int) -> np.ndarray:
    """[nb, 256] codes: uint8 for S2..S6, int8 for S8."""
    p = blk[:, 6:]
    if bits == 8:
        return p.view(np.int8)
    if bits == 2:
        return _crumbs(p)
    if bits == 3:
        return _crumbs(p[:, :64]) | (np.unpackbits(p[:, 64:96], axis=1, bitorder="little") << 2)
    if bits == 4:
        return _nibbles(p)
    if bits == 5:
        return _nibbles(p[:, :128]) | (np.unpackbits(p[:, 128:160], axis=1, bitorder="little") << 4)
    if bits == 6:
        return _nibbles(p[:, :128]) | (_crumbs(p[:, 128:192]) << 4)
    raise ConvertError(f"S{bits}_K")


def sk_dequant(raw: bytes, bits: int) -> np.ndarray:
    blk = sk_blocks(raw, bits)
    q = sk_codes(blk, bits).astype(np.float32).reshape(-1, 4, 64)
    st = sk_steps(blk)[:, :, None]
    half = np.float32(0.0 if bits == 8 else ((1 << bits) - 1) * 0.5)
    return ((q - half) * st).reshape(-1)


def sk_to_s4(raw: bytes, bits: int) -> bytes:
    """S2_K / S3_K / S4_K blocks as S4_K blocks with the same steps and values."""
    if bits == 4:
        return raw
    blk = sk_blocks(raw, bits)
    q = sk_codes(blk, bits) + np.uint8({2: 6, 3: 4}[bits])
    out = np.empty((blk.shape[0], BLOCK[4]), dtype=np.uint8)
    out[:, :6] = blk[:, :6]
    out[:, 6:] = q[:, 0::2] | (q[:, 1::2] << 4)
    return out.tobytes()


def sk_to_q8_0(raw: bytes, bits: int) -> bytes:
    """Q8_0 blocks with the S_K codes: q for S8_K, 2q - (2^b - 1) for S2..S6 (step / 2); the fp16 scale is the only
    rounding."""
    blk = sk_blocks(raw, bits)
    nb = blk.shape[0]
    q = sk_codes(blk, bits)
    if bits == 8:
        v, sc = q, sk_steps(blk)
    else:
        v = (q.astype(np.int16) * 2 - ((1 << bits) - 1)).astype(np.int8)
        sc = sk_steps(blk) * np.float32(0.5)
    d = np.repeat(sc.astype(np.float16), 2, axis=1)             # [nb, 8]: two 32-value blocks a group
    out = np.empty((nb, 8, 34), dtype=np.uint8)
    out[:, :, :2] = d.view(np.uint8).reshape(nb, 8, 2)
    out[:, :, 2:] = v.reshape(nb, 8, 32).view(np.uint8)
    return out.tobytes()


def q8_0_ref(x: np.ndarray) -> bytes:
    """ggml's quantize_row_q8_0_ref: d = amax / 127, q = roundf(x / d) (half away from zero), d as fp16."""
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(x).max(axis=1)
    d = amax / np.float32(127.0)
    with np.errstate(divide="ignore"):
        idv = np.where(d > 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    y = x * idv[:, None]
    q = np.trunc(y + np.copysign(np.float32(0.5), y)).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def bf16(x: np.ndarray) -> bytes:
    """float32 -> bf16, to nearest, ties to even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r.tobytes()


# ------------------------------------------------------------------ the trunk

class Trunk:
    """The manifest's trunk tensors, read from Section 1."""

    def __init__(self, pack: str, manifest: dict, secs):
        self.pack, self.base = pack, secs[1][0]
        self.t = {t["name"]: t for t in manifest["trunk_tensors"]}

    def has(self, n: str) -> bool:
        return n in self.t

    def fmt(self, n: str) -> str:
        return self.t[n]["format"]

    def shape(self, n: str) -> list[int]:
        return [int(d) for d in self.t[n]["shape"]]

    def raw(self, n: str) -> bytes:
        t = self.t[n]
        return pread(self.pack, self.base + int(t["offset"]), int(t["bytes"]))

    def f32(self, n: str) -> np.ndarray:
        """Any trunk tensor dequantized to float32, in its HF shape."""
        f, raw, sh = self.fmt(n), self.raw(n), self.shape(n)
        if f == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(sh)
        if f == "Q8_ROW":
            rows = sh[0]
            sc = np.frombuffer(raw[: 4 * rows], dtype=np.float32)
            q = np.frombuffer(raw[4 * rows:], dtype=np.int8).reshape(rows, -1)
            return (q.astype(np.float32) * sc[:, None]).reshape(sh)
        return sk_dequant(raw, FMT_BITS[f]).reshape(sh)


def gguf_shape(hf_shape: list[int]) -> list[int]:
    return list(reversed(hf_shape))


def layer_map(il: int) -> dict[str, str]:
    """HF name tail -> GGUF name tail for model.layers.{il} (llama.cpp's tensor_mapping and hy_v4_flash.py)."""
    return {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_a_proj.weight": "attn_q_a.weight",
        "self_attn.q_a_layernorm.weight": "attn_q_a_norm.weight",
        "self_attn.q_b_proj.weight": "attn_q_b.weight",
        "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a_mqa.weight",
        "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.linear_gate.weight": "attn_gate.weight",
        "self_attn.post_proj_norm.weight": "post_attention_norm.weight",
        "self_attn.learnable_sink_param": "attn_sinks.weight",
        "hc_attn_layer.hc_pre.hc_fn": "hc_attn_fn.weight",
        "hc_attn_layer.hc_pre.hc_base": "hc_attn_base.weight",
        "hc_attn_layer.hc_pre.hc_scale": "hc_attn_scale.weight",
        "hc_mlp_layer.hc_pre.hc_fn": "hc_ffn_fn.weight",
        "hc_mlp_layer.hc_pre.hc_base": "hc_ffn_base.weight",
        "hc_mlp_layer.hc_pre.hc_scale": "hc_ffn_scale.weight",
        "mlp.gate.weight": "ffn_gate_inp.weight",
        "mlp.gate.e_score_correction_bias": "exp_probs_b.bias",
        "mlp.routed_expert_down_proj.weight": "ffn_routed_down.weight",
        "mlp.routed_expert_up_proj.weight": "ffn_routed_up.weight",
        "mlp.shared_experts.gate_proj.weight": "ffn_gate_shexp.weight",
        "mlp.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
        "mlp.shared_experts.down_proj.weight": "ffn_down_shexp.weight",
        "mlp.combine_output_norm.weight": "post_ffw_norm.weight",
        "mlp.post_fc2_norm.weight": "post_ffw_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
        "self_attn.compressed_indexer.token_key_projection.weight": "indexer.attn_k.weight",
        "self_attn.compressed_indexer.token_key_norm.weight": "indexer.k_norm.weight",
        "self_attn.compressed_indexer.key_value_projection.weight": "indexer_compressor_value.weight",
        "self_attn.compressed_indexer.key_gate_projection.weight": "indexer_compressor_gate.weight",
        "self_attn.compressed_indexer.intra_group_ape": "indexer_compressor_ape.weight",
        "self_attn.compressed_indexer.key_norm.weight": "indexer_compressor_norm.weight",
        "self_attn.compressed_indexer.query_projection.weight": "indexer.attn_q_b.weight",
        "self_attn.compressed_indexer.head_weight_projection.weight": "indexer.proj.weight",
    }


GLOBAL_MAP = {
    "model.embed_tokens.weight": "token_embd.weight",
    "lm_head.weight": "output.weight",
    "model.norm.weight": "output_norm.weight",
    "model.hc_head.hc_head_fn": "output_hc_fn.weight",
    "model.hc_head.hc_head_base": "output_hc_base.weight",
    "model.hc_head.hc_head_scale": "output_hc_scale.weight",
}


class Part:
    """One GGUF tensor: name, type, shape and a producer of its bytes."""

    def __init__(self, name: str, ty: str, shape: list[int], nbytes: int, make):
        self.name, self.ty, self.shape, self.nbytes, self.make = name, ty, shape, nbytes, make


def q8_bytes(n_values: int) -> int:
    return n_values // 32 * 34


# Trunk tensors the engine reads in another type than the rule above gives (src/models/hy4flash/session.cpp): indexer.proj
# through f32_gemm_rows (F32 rows), the compressor matrices through gemm (Q8_0; native_mmvq has no F32 path). The upstream
# packs (tools/convert/hy4flash_bf16.py) store them so.
AS_F32 = {"indexer.proj.weight"}
AS_Q8_0 = {"indexer_compressor_gate.weight", "indexer_compressor_value.weight"}


def plan_trunk(tr: Trunk, cfg: dict) -> list[Part]:
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    hc = int(tc["hc_mult"])
    nope, vdim, lora = int(tc["qk_nope_head_dim"]), int(tc["v_head_dim"]), int(tc["kv_lora_rank"])
    swa = [t == "sliding_attention" for t in tc["layer_types"]]
    parts: list[Part] = []
    used: set[str] = set()

    def plain(hf: str, gg: str):
        used.add(hf)
        f, sh = tr.fmt(hf), tr.shape(hf)
        n = int(np.prod(sh))
        tail = gg.split(".", 2)[2] if gg.startswith("blk.") else gg
        if tail in AS_F32:
            parts.append(Part(gg, "F32", gguf_shape(sh), 4 * n, lambda hf=hf: tr.f32(hf).astype(np.float32).tobytes()))
        elif tail in AS_Q8_0:
            if sh[-1] % 32:
                raise ConvertError(f"{hf}: rows of {sh[-1]} values are not whole Q8_0 blocks")
            parts.append(Part(gg, "Q8_0", gguf_shape(sh), q8_bytes(n), lambda hf=hf: q8_0_ref(tr.f32(hf))))
        elif f in ("F32", "Q8_ROW"):
            parts.append(Part(gg, "F32", gguf_shape(sh), 4 * n, lambda hf=hf: tr.f32(hf).astype(np.float32).tobytes()))
        elif f in FMT_BITS and f != "S4_K":
            if sh[-1] % 256:
                raise ConvertError(f"{hf}: rows of {sh[-1]} values are not whole S_K blocks")
            parts.append(Part(gg, "Q8_0", gguf_shape(sh), q8_bytes(n), lambda hf=hf, f=f: sk_to_q8_0(tr.raw(hf), FMT_BITS[f])))
        else:
            raise ConvertError(f"{hf}: trunk format {f} has no conversion")

    for hf, gg in GLOBAL_MAP.items():
        plain(hf, gg)
    for il in range(n_layers):
        pre, blk = f"model.layers.{il}.", f"blk.{il}."
        for tail, gg in layer_map(il).items():
            if tr.has(pre + tail):
                plain(pre + tail, blk + gg)
        # kv_b -> attn_k_b [n_head, lora, nope] (transposed per head) and attn_v_b [n_head, v, lora], Q8_0
        kvb = pre + "self_attn.kv_b_proj.weight"
        used.add(kvb)
        n_head = int(tc["swa_num_attention_heads"] if swa[il] else tc["num_attention_heads"])
        if tr.shape(kvb) != [n_head * (nope + vdim), lora]:
            raise ConvertError(f"{kvb} is {tr.shape(kvb)}, expected [{n_head * (nope + vdim)}, {lora}]")

        def kv_split(kvb=kvb, n_head=n_head):
            kv = tr.f32(kvb).reshape(n_head, nope + vdim, lora)
            return np.ascontiguousarray(kv[:, :nope, :].transpose(0, 2, 1)), np.ascontiguousarray(kv[:, nope:, :])

        cache: dict = {}

        def k_b(kv_split=kv_split, cache=cache):
            cache["kv"] = kv_split()
            return q8_0_ref(cache["kv"][0])

        def v_b(cache=cache):
            return q8_0_ref(cache.pop("kv")[1])

        parts.append(Part(blk + "attn_k_b.weight", "Q8_0", [nope, lora, n_head], q8_bytes(n_head * lora * nope), k_b))
        parts.append(Part(blk + "attn_v_b.weight", "Q8_0", [lora, vdim, n_head], q8_bytes(n_head * vdim * lora), v_b))
        # the Engram layer: projections, biases and norms stacked as llama.cpp's _engram_modify stacks them
        eg = pre + "engram_layer."
        if tr.has(eg + "value_proj.weight"):
            kv_names = [eg + f"key_projs.{c}.weight" for c in range(hc)] + [eg + "value_proj.weight"]
            used.update(kv_names)
            rows = sum(tr.shape(n)[0] for n in kv_names)
            cols = tr.shape(kv_names[0])[1]
            parts.append(Part(blk + "engram_kv.weight", "Q8_0", [cols, rows], q8_bytes(rows * cols),
                              lambda kv_names=kv_names: b"".join(sk_to_q8_0(tr.raw(n), FMT_BITS[tr.fmt(n)]) for n in kv_names)))

            def stack(names, op=None):
                used.update(names)
                return np.stack([tr.f32(n) for n in names]).astype(np.float32)

            bias = [eg + f"key_projs.{c}.bias" for c in range(hc)] + [eg + "value_proj.bias"]
            parts.append(Part(blk + "engram_kv_b.weight", "F32", [tr.shape(bias[0])[0], len(bias)], 4 * len(bias) * tr.shape(bias[0])[0],
                              lambda bias=bias: stack(bias).tobytes()))
            nk = [eg + f"norm_key.{c}.weight" for c in range(hc)]
            nq = [eg + f"norm_query.{c}.weight" for c in range(hc)]
            used.update(nk + nq)
            parts.append(Part(blk + "engram_gate.weight", "F32", [tr.shape(nk[0])[0], hc], 4 * hc * tr.shape(nk[0])[0],
                              lambda nk=nk, nq=nq: (np.stack([tr.f32(a) for a in nk]) * np.stack([tr.f32(b) for b in nq])).astype(np.float32).tobytes()))
            n_lh = len([n for n in tr.t if n.startswith(eg + "lookup_per_head_norms.")])
            lh = [eg + f"lookup_per_head_norms.{h}.weight" for h in range(n_lh)]
            parts.append(Part(blk + "engram_lookup_norm.weight", "F32", [tr.shape(lh[0])[0], n_lh], 4 * n_lh * tr.shape(lh[0])[0],
                              lambda lh=lh: stack(lh).tobytes()))
            hs = [eg + f"unified_per_hc_scales.{c}" for c in range(hc)]
            parts.append(Part(blk + "engram_hc_scale.weight", "F32", [tr.shape(hs[0])[0], hc], 4 * hc * tr.shape(hs[0])[0],
                              lambda hs=hs: stack(hs).tobytes()))
            plain(eg + "unified_pre_gamma", blk + "engram_pre_gamma.weight")
            used.update(bias + lh + hs)
    left = sorted(n for n in tr.t if n not in used and not n.startswith(DFLY_PREFIX))
    if left:
        raise ConvertError(f"{len(left)} trunk tensors have no mapping: {', '.join(left[:6])}")
    return parts


# ------------------------------------------------------------------ the experts

_W: dict = {}


def _worker_init(pack: str, sec4: int):
    _W["f"] = open(pack, "rb")
    _W["sec4"] = sec4


def expert_blob(entry) -> bytes:
    """One expert as S4_K gate | up | down | the 1,536 fp16 SwiGLU divisors."""
    eid, gu, dn, _cl, _fl, body_off, body_bytes, dn_off, _a0, _a1 = entry
    f = _W["f"]
    f.seek(_W["sec4"] + body_off)
    body = f.read(body_bytes)
    if len(body) != body_bytes:
        raise ConvertError(f"expert {eid}: short read")
    gu_bytes = 3072 * 6 * BLOCK[gu]
    dn_bytes = 1536 * 6 * BLOCK[dn]
    if dn_off != N_EXPERT_LAYERS_SQ + gu_bytes or dn_off + dn_bytes > body_bytes:
        raise ConvertError(f"expert {eid}: body layout {dn_off} / {body_bytes} is not sq | gate_up | down")
    sq = body[:N_EXPERT_LAYERS_SQ]
    return sk_to_s4(body[N_EXPERT_LAYERS_SQ:dn_off], gu) + sk_to_s4(body[dn_off:dn_off + dn_bytes], dn) + sq


S4_BLOB = 3072 * 6 * BLOCK[4] + 1536 * 6 * BLOCK[4] + N_EXPERT_LAYERS_SQ   # 3,707,904 bytes


def expert_order(directory, n_moe: int, n_expert: int) -> list[tuple]:
    """Directory entries of MoE layer 0 .. n_moe-1 by expert id (the directory lists them by rank)."""
    out = []
    for l in range(n_moe):
        rows = directory[l * n_expert:(l + 1) * n_expert]
        by_id = {r[0]: r for r in rows}
        if sorted(by_id) != list(range(n_expert)):
            raise ConvertError(f"MoE layer {l}: the directory does not list every expert once")
        out += [by_id[e] for e in range(n_expert)]
    return out


# ------------------------------------------------------------------ the drafter

def dfly_safetensors(tr: Trunk) -> tuple[bytes, dict]:
    names = sorted(n for n in tr.t if n.startswith(DFLY_PREFIX))
    head, data, pos = {}, [], 0
    for n in names:
        b = bf16(tr.f32(n))
        head[n] = {"dtype": "BF16", "shape": tr.shape(n), "data_offsets": [pos, pos + len(b)]}
        data.append(b)
        pos += len(b)
    h = json.dumps(head, separators=(",", ":")).encode()
    h += b" " * ((-len(h)) % 8)
    blob = struct.pack("<Q", len(h)) + h + b"".join(data)
    return blob, head, 8 + len(h)


def dfly_record(cfg: dict, head: dict, base: int, size: int) -> dict:
    text = {**cfg.get("text_config", {}), **cfg}
    for k in ("dfly_num_hidden_layers", "dfly_mask_token_id", "dfly_target_kv_layers", "dfly_target_index_layer"):
        if text.get(k) is None:
            raise ConvertError(f"the manifest's config has no {k}")
    if text.get("dfly_mtp_fusion", "slot0") != "slot0" or text.get("dfly_enable_hidden_correction", True) is not True:
        raise ConvertError("the engine runs slot0 fusion with hidden correction, the only drafter configuration there is")
    window = text.get("dfly_context_local_window")
    return {
        "section": "dfly", "format": "safetensors", "bytes": size, "layers": int(text["dfly_num_hidden_layers"]),
        "mask_token_id": int(text["dfly_mask_token_id"]),
        "target_kv_layers": [int(x) for x in text["dfly_target_kv_layers"]],
        "target_index_layers": [int(x) for x in text["dfly_target_index_layer"]],
        "target_index_topk": int(text.get("dfly_target_index_topk") or 2048),
        "context_local_window": int(window) if window else 0,
        "tensors": {n[len(DFLY_PREFIX):]: {"dtype": "BF16", "shape": t["shape"], "offset": base + t["data_offsets"][0],
                                           "bytes": t["data_offsets"][1] - t["data_offsets"][0]} for n, t in head.items()},
    }


# ------------------------------------------------------------------ meta

def geometry(cfg: dict) -> dict:
    tc = cfg["text_config"]
    n = int(tc["num_hidden_layers"])
    swa = [t == "sliding_attention" for t in tc["layer_types"]][:n]
    rp = tc["rope_parameters"]
    sparse_key = next(k for k in rp if k != "sliding_attention")
    return {
        "block_count": n + int(tc.get("num_nextn_predict_layers") or 0),
        "nextn_predict_layers": int(tc.get("num_nextn_predict_layers") or 0),
        "context_length": int(tc["max_position_embeddings"]),
        "embedding_length": int(tc["hidden_size"]),
        "feed_forward_length": int(tc["intermediate_size"]),
        "leading_dense_block_count": int(tc["first_k_dense_replace"]),
        "attention.head_count": [int(tc["swa_num_attention_heads"] if s else tc["num_attention_heads"]) for s in swa],
        "attention.q_lora_rank": int(tc["q_lora_rank"]),
        "attention.kv_lora_rank": int(tc["kv_lora_rank"]),
        "attention.key_length_mla": int(tc["qk_nope_head_dim"]) + int(tc["qk_rope_head_dim"]),
        "attention.value_length_mla": int(tc["v_head_dim"]),
        "attention.layer_norm_rms_epsilon": float(tc["rms_norm_eps"]),
        "attention.sliding_window": int(tc["sliding_window"]),
        "attention.sliding_window_pattern": swa,
        "attention.indexer.head_count": int(tc["index_n_heads"]),
        "attention.indexer.key_length": int(tc["index_head_dim"]),
        "attention.indexer.top_k": int(tc["index_topk"]),
        "attention.indexer.kpool": int(tc["compressed_indexer_compress_ratio"]),
        "attention.indexer.kpool_select_tail": True,
        "attention.indexer.types": [not s for s in swa],
        "rope.dimension_count": int(tc["qk_rope_head_dim"]),
        "rope.freq_base": float(rp[sparse_key]["rope_theta"]),
        "rope.freq_base_swa": float(rp["sliding_attention"]["rope_theta"]),
        "expert_count": int(tc["n_routed_experts"]),
        "expert_used_count": int(tc["num_experts_per_tok"]),
        "expert_feed_forward_length": int(tc["moe_intermediate_size"]),
        "expert_shared_count": int(tc["n_shared_experts"]),
        "expert_latent_length": int(tc["routed_expert_hidden_size"]),
        "expert_weights_scale": float(tc["routed_scaling_factor"]),
        "expert_weights_norm": bool(tc.get("norm_topk_prob", True)),
        "expert_gating_func": 2,
        "swiglu_clamp_exp": [float(tc["swiglu_limit"])] * n,
        "hyper_connection.count": int(tc["hc_mult"]),
        "hyper_connection.epsilon": float(tc["hc_eps"]),
        "hyper_connection.magnitude": float(tc["hc_magnitude"]),
        "vocab_size": int(tc["vocab_size"]),
    }


def mrope(cfg: dict) -> dict:
    rp = cfg["text_config"]["rope_parameters"]
    secs = {json.dumps([v["mrope_section"], v["mrope_interleaved"]]) for v in rp.values()}
    if len(secs) != 1:
        raise ConvertError("the config's layer kinds disagree on the MRoPE sections")
    section, interleaved = json.loads(secs.pop())
    return {"mrope_section": section, "interleaved": interleaved}


def engram_meta(em: dict, engram_path: str, esecs) -> dict:
    # the rows run from Section 4 to the end of the file (the published file's Section 4 length field does not count
    # them in bytes: 16,504,256 for 16,500,161 pages)
    off = esecs[4][0]
    length = os.path.getsize(engram_path) - off
    rows = int(em["total_rows"])
    if em.get("format") != "Q8_INT8_SCALE_F32" or int(em["row_bytes"]) != 100 or int(em["rows_per_4k_page"]) != 40:
        raise ConvertError(f"the Engram rows are {em.get('format')} {em.get('row_bytes')} B, not f32 scale + 96 int8, 40 a page")
    if (rows + 39) // 40 * 4096 > length:
        raise ConvertError("the Engram file's row section is shorter than its rows")
    return {
        "external": str(Path(engram_path).resolve()), "file_offset": off, "section_bytes": length,
        "type": "STRATA_Q8_PAGE", "type_id": STRATA_ENGRAM_TYPE, "rows": rows, "row_values": int(em["row_dim"]),
        "row_bytes": 100, "rows_per_page": 40, "page_bytes": 4096,
        "ple.layers": [int(x) for x in em["ple_layers"]], "ple.ngram_size": int(em["ple_ngram_size"]),
        "ple.heads_per_ngram": int(em["ple_heads_per_ngram"]),
        "ple.layer_multipliers": [int(x) for x in em["ple_layer_multipliers"]],
        "ple.head_offsets": [int(x) for x in em["ple_head_offsets"]],
        "ple.head_vocab_sizes": [int(x) for x in em["ple_head_vocab_sizes"]],
        "embedding_length_per_layer_input": int(em["ple_head_dim"]),
        "engram.pad_token_id": int(em["engram_pad_id"]),
        "token_map": "gguf_kv:" + P + "engram.token_map",
    }


TOKENIZER_FILES = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja")


def tokenizer_files(tdir: Path) -> dict[str, bytes]:
    out = {}
    for n in TOKENIZER_FILES:
        p = tdir / n
        if not p.is_file():
            raise ConvertError(f"missing {p}")
        out[n] = p.read_bytes()
    # Strata's tokenizer tool writes merges.txt in text mode, CRLF on Windows; the server and the engine split it at "\n"
    # (byte-level BPE writes a CR as its own character, so none belongs to a merge)
    out["merges.txt"] = out["merges.txt"].replace(b"\r\n", b"\n")
    if b"\r" in out["merges.txt"]:
        raise ConvertError(f"{tdir / 'merges.txt'}: a CR outside a line end")
    cfg = json.loads(out["tokenizer.json"])
    cfg["pre"] = "hy_v4"           # tools/tokenizer.py's name for Hy4's pre-tokenizer (Strata calls it deepseek3)
    out["tokenizer.json"] = json.dumps(cfg, ensure_ascii=False, indent=1).encode("utf-8")
    return out


def gguf_kv(cfg: dict, tok: dict[str, bytes], manifest: dict, name: str) -> dict:
    """meta.gguf_kv: the keys a GGUF of the model carries that the engine reads (the adapter checks the geometry under
    the hy_v4_flash. prefix, src/models/hy4flash/meta.hpp; the vocabulary size comes from tokenizer.ggml.tokens)."""
    vocab = json.loads(tok["vocab.json"])
    tokens: list = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    if any(t is None for t in tokens):
        raise ConvertError("vocab.json: the ids are not 0 .. n-1")
    kv = {"general.architecture": "hy4flash", "general.name": name}
    kv.update({P + k: v for k, v in geometry(cfg).items()})
    kv.update({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "hy_v4", "tokenizer.ggml.tokens": tokens,
               "tokenizer.ggml.token_type": json.loads(tok["token_type.json"]),
               "tokenizer.chat_template": tok["chat_template.jinja"].decode("utf-8"),
               P + "engram.token_map": [int(x) for x in manifest["engram_meta"]["engram_token_map"]]})
    return kv


def meta_bytes(meta: dict) -> bytes:
    return json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# ------------------------------------------------------------------ build

def build(a) -> None:
    t0 = time.time()
    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"strata_hy4: {out} exists (use --force)")
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    if manifest.get("format") != "strata/1.0" or manifest["config"]["text_config"].get("model_type") != "hy_v4_flash":
        raise ConvertError("the manifest is not a strata/1.0 Hy4-flash pack")
    secs = strata_sections(a.pack)
    esecs = strata_sections(a.engram)
    tr = Trunk(a.pack, manifest, secs)
    cfg = manifest["config"]
    tc = cfg["text_config"]
    n_moe, n_expert = int(manifest["n_moe_layers"]), int(manifest["n_experts_per_layer"])
    dense = int(tc["first_k_dense_replace"])
    directory = expert_directory(a.pack, secs)
    if len(directory) != n_moe * n_expert:
        raise ConvertError(f"the directory lists {len(directory)} experts, the manifest {n_moe} x {n_expert}")
    order = expert_order(directory, n_moe, n_expert)
    parts = plan_trunk(tr, cfg)
    tok = tokenizer_files(Path(a.tokenizer))
    em = engram_meta(manifest["engram_meta"], a.engram, esecs)
    exp_bytes = len(order) * S4_BLOB
    print(f"{len(parts)} trunk tensors ({sum(p.nbytes for p in parts) / 1e9:.2f} GB), {len(order)} experts "
          f"({exp_bytes / 1e9:.2f} GB as S4_K), Engram {em['rows']} rows left in {a.engram}", flush=True)
    if a.dry_run:
        for p in parts[:12]:
            print(f"  {p.name:42s} {p.ty:5s} {p.shape}")
        return
    partial = Path(str(out) + ".partial")
    w = ModelWriter(str(partial))
    pool = None
    try:
        for n, b in tok.items():
            w.add_bytes("tokenizer/" + n, b)
        print("experts ...", flush=True)
        pool = multiprocessing.Pool(a.workers, initializer=_worker_init, initargs=(a.pack, secs[4][0]))
        t1 = time.time()
        done = [0]

        def chunks():
            for b in pool.imap(expert_blob, order, chunksize=4):
                if len(b) != S4_BLOB:
                    raise ConvertError(f"an expert blob of {len(b)} bytes")
                done[0] += 1
                if done[0] % 2048 == 0:
                    print(f"  {done[0]} / {len(order)} experts, {time.time() - t1:.0f} s", flush=True)
                yield b

        n = w.add_chunks("experts", chunks())
        if n != exp_bytes:
            raise ConvertError(f"experts: {n} bytes written, {exp_bytes} planned")
        lines = ["# layer gate_up_type down_type offset blob_bytes (S4_K gate | up | down, then 1536 fp16 SwiGLU divisors)"]
        lines += [f"{dense + l} {TYPE_ID['S4_K']} {TYPE_ID['S4_K']} {l * n_expert * S4_BLOB} {S4_BLOB}" for l in range(n_moe)]
        w.add_bytes("experts.layout", ("\n".join(lines) + "\n").encode())
        print("trunk ...", flush=True)
        def lazy(p):   # each tensor made only when its turn to be written comes
            yield p.make()

        offs = w.add_parts("gguf", [Stream(p.nbytes, lazy(p)) for p in parts], TENSOR_ALIGN)
        tensors = {p.name: {"type": p.ty, "type_id": TYPE_ID[p.ty], "shape": p.shape, "bytes": p.nbytes, "offset": o}
                   for p, o in zip(parts, offs)}
        print("drafter ...", flush=True)
        dfly_blob, dfly_head, dfly_base = dfly_safetensors(tr)
        w.add_bytes("dfly", dfly_blob)
        kv = gguf_kv(cfg, tok, manifest, a.name)
        sources = [{"path": Path(p).name, "size": os.path.getsize(p)} for p in (a.pack, a.engram)]
        meta = {
            "format": "basalt", "version": 2, "name": a.name,
            "converter": {"tool": "tools/convert/strata_hy4.py"},
            "sources": sources,
            "arch": "hy4flash",
            "geometry": geometry(cfg),
            "gguf_kv": kv,
            "tensors": tensors,
            "engram": em,
            "dfly2": dfly_record(cfg, dfly_head, dfly_base, len(dfly_blob)),
            "mtp": None, "vision": None,
            "license": {"name": "Tencent Hy License, Version 1.0", "quantized_by": "Strata (strata-engine/Hy4-Flash-Strata)"},
            "quantized_from": {
                "source": f"Strata .strata {manifest.get('build')} ({manifest.get('model_repo')} @ {manifest.get('model_revision')})",
                "experts": "S4_K gate | up | down, S2_K / S3_K codes widened without loss; tail: the pack's 1,536 fp16 SwiGLU "
                           "divisors (h = swiglu(g, u) / sq)",
                "dense": "Q8_0: the S_K codes with each 64-value group's step rounded to fp16; kv_b dequantized, split as "
                         "llama.cpp splits it and rounded as ggml's reference Q8_0; F32 as stored; Q8_ROW as F32; "
                         "indexer.proj F32, indexer_compressor_gate and _value Q8_0 (as the engine reads them)",
                "head": "Q8_0 as the dense projections (the engine reads it as it is)",
                "engram": "Strata's f32-scale + int8 rows, read in place from the Engram file",
                "drafter": "BF16: S4_K dequantized, F32 rounded",
            },
            "hf_config": cfg,
            "rope": mrope(cfg),
        }
        w.add_bytes("meta", meta_bytes(meta))
        w.close()
        pool.close()
        pool.join()
        pool = None
    except BaseException:
        if pool is not None:
            pool.terminate()
        try:
            w.f.close()
        except OSError:
            pass
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, out)
    print(f"done: {out} ({out.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ retype

RETYPE_SECTION = "gguf.retype"


def retype(a) -> bool:
    """Brings a pack an earlier version wrote to the current trunk types: the planned bytes of every tensor whose type
    differs from the pack's go into the section RETYPE_SECTION and the meta points those tensors there (no other section
    moves or changes). False when there is nothing to change."""
    from model_file import append_section
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    tr = Trunk(a.pack, manifest, strata_sections(a.pack))
    m = ModelFile(a.retype)
    meta = json.loads(m.read("meta"))
    if RETYPE_SECTION in m.names():
        raise ConvertError(f"{a.retype} has a {RETYPE_SECTION} section already")
    plan = plan_trunk(tr, manifest["config"])
    missing = [p.name for p in plan if p.name not in meta["tensors"]]
    if missing:
        raise ConvertError(f"{a.retype} lacks {len(missing)} planned tensors ({missing[0]}, ...): rebuild it")
    todo = [p for p in plan if meta["tensors"][p.name]["type"] != p.ty]
    if not todo:
        print("retype: every tensor has its planned type")
        return False
    tmp = Path(str(a.retype) + ".retype.bin")
    off = 0
    with open(tmp, "wb") as f:
        for p in todo:
            b = p.make()
            if len(b) != p.nbytes:
                raise ConvertError(f"{p.name}: {len(b)} bytes, {p.nbytes} planned")
            print(f"  {p.name}: {meta['tensors'][p.name]['type']} -> {p.ty} ({p.nbytes} bytes)")
            meta["tensors"][p.name] = {"type": p.ty, "type_id": TYPE_ID[p.ty], "shape": p.shape, "bytes": p.nbytes,
                                       "offset": off, "section": RETYPE_SECTION}
            pad = (-len(b)) % TENSOR_ALIGN
            f.write(b + bytes(pad))
            off += len(b) + pad
    meta.setdefault("converter", {})["retyped"] = [p.name for p in todo]
    append_section(str(a.retype), RETYPE_SECTION, str(tmp),
                   json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), str(a.retype) + ".retype-undo")
    tmp.unlink()
    print(f"retype: {len(todo)} tensors in {RETYPE_SECTION} of {a.retype}")
    return True


# ------------------------------------------------------------------ remeta

def remeta(a) -> bool:
    """The pack's meta with the current gguf_kv, written over the old meta in place (it is the last section): the same
    bytes a fresh build of the same sources writes. False when the meta is current already."""
    import hashlib
    from model_file import ENTRY, HEADER, HEADER_BYTES
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    path = str(a.remeta)
    m = ModelFile(path)
    meta = json.loads(m.read("meta"))
    names = m.names()
    off, size = m.section("meta")
    with open(path, "rb") as f:
        head = f.read(HEADER_BYTES)
    magic, version, n, file_bytes, reserved = HEADER.unpack_from(head, 0)
    if names[-1] != "meta" or off + size != file_bytes or os.path.getsize(path) != file_bytes or not m.verify("meta"):
        raise ConvertError(f"{path}: the meta is not an intact last section")
    meta["gguf_kv"] = gguf_kv(manifest["config"], tokenizer_files(Path(a.tokenizer)), manifest, meta["name"])
    new = meta_bytes(meta)
    if new == m.read("meta"):
        print("remeta: the meta is current")
        return False
    undo = Path(path + ".remeta-undo")
    undo.mkdir()
    (undo / "header.bin").write_bytes(head)
    (undo / "meta.bin").write_bytes(m.read("meta"))
    table = [(k, *m.sections[k]) for k in names[:-1]] + [("meta", off, len(new), hashlib.sha256(new).digest())]
    new_head = HEADER.pack(magic, version, len(table), off + len(new), reserved)
    new_head += b"".join(ENTRY.pack(k.encode(), o, b, d, b"\0" * 16) for k, o, b, d in table)
    with open(path, "r+b") as f:
        f.seek(off)
        f.write(new)
        f.truncate(off + len(new))
        f.flush()
        os.fsync(f.fileno())
        f.seek(0)
        f.write(new_head + b"\0" * (HEADER_BYTES - len(new_head)))
        f.flush()
        os.fsync(f.fileno())
    if not ModelFile(path).verify("meta"):
        raise ConvertError(f"{path}: the new meta does not match its hash (the old header and meta are in {undo})")
    print(f"remeta: {len(new)} bytes of meta (was {size}); the old header and meta are in {undo}")
    return True


# ------------------------------------------------------------------ verify

def verify(a) -> bool:
    """Samples against the pack: expert blobs equal to the dequantized S_K experts value for value (and their divisors),
    the Q8_0 conversions within their fp16 scale rounding."""
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    secs = strata_sections(a.pack)
    tr = Trunk(a.pack, manifest, secs)
    m = ModelFile(a.verify)
    meta = json.loads(m.read("meta"))
    ok = True
    n_moe, n_expert = int(manifest["n_moe_layers"]), int(manifest["n_experts_per_layer"])
    order = expert_order(expert_directory(a.pack, secs), n_moe, n_expert)
    eoff, _ = m.section("experts")
    rng = np.random.default_rng(7)
    picks = sorted(set(rng.integers(0, len(order), 24).tolist()) | {0, len(order) - 1})
    with open(a.pack, "rb") as fp, open(a.verify, "rb") as fb:
        for i in picks:
            eid, gu, dn, _c, _f, bo, bb, dno, _a, _b = order[i]
            fp.seek(secs[4][0] + bo)
            body = fp.read(bb)
            fb.seek(eoff + i * S4_BLOB)
            blob = fb.read(S4_BLOB)
            g_ref = sk_dequant(body[3072:dno], gu)
            d_ref = sk_dequant(body[dno:dno + 1536 * 6 * BLOCK[dn]], dn)
            gu_b = 3072 * 6 * BLOCK[4]
            g_new = sk_dequant(blob[:gu_b], 4)
            d_new = sk_dequant(blob[gu_b:gu_b + 1536 * 6 * BLOCK[4]], 4)
            same = (g_ref.view(np.uint32) == g_new.view(np.uint32)).all() and (d_ref.view(np.uint32) == d_new.view(np.uint32)).all() \
                and blob[-3072:] == body[:3072]
            ok &= bool(same)
            print(f"{'ok  ' if same else 'FAIL'} expert {i} (layer {i // n_expert}, id {eid}, S{gu}/S{dn}): "
                  f"{'bit-identical values and divisors' if same else 'differs'}")
    for p in plan_trunk(tr, manifest["config"]):   # every tensor's type, shape and size as planned
        t = meta["tensors"].get(p.name)
        if t is None or t["type"] != p.ty or list(t["shape"]) != list(p.shape) or t["bytes"] != p.nbytes:
            what = "not in the pack" if t is None else f"{t['type']} {t['shape']}"
            print(f"FAIL {p.name}: {what}, planned {p.ty} {p.shape}")
            ok = False
    for name in sorted(n for n in meta["tensors"] if n.split(".", 2)[-1] in AS_F32 | AS_Q8_0)[:6]:
        t = meta["tensors"][name]
        soff, _ = m.section(t.get("section", "gguf"))
        raw = pread(a.verify, soff + t["offset"], t["bytes"])
        il, tail = int(name.split(".")[1]), name.split(".", 2)[2]
        ref = tr.f32(next(f"model.layers.{il}.{k}" for k, v in layer_map(il).items() if v == tail)).reshape(-1)
        if t["type"] == "F32":
            good = bool((np.frombuffer(raw, dtype=np.float32).view(np.uint32) == ref.astype(np.float32).view(np.uint32)).all())
            how = "bit-identical to the source values"
        else:
            q = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
            got = (q[:, 2:].view(np.int8).astype(np.float32) * q[:, :2].copy().view(np.float16).astype(np.float32)).reshape(-1)
            good = bool(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30) <= 1.0 / 127)
            how = "within 1/127 of the largest value"
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {name}: {t['type']} {how}")
    goff, _ = m.section("gguf")
    for name in ("token_embd.weight", "output.weight", "blk.1.attn_q_a.weight", "blk.0.ffn_down.weight", "blk.1.engram_kv.weight",
                 "blk.2.attn_output.weight", "blk.1.attn_k_b.weight"):
        t = meta["tensors"].get(name)
        if t is None:
            print(f"FAIL {name}: not in the pack")
            ok = False
            continue
        raw = pread(a.verify, goff + t["offset"], t["bytes"])
        q = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        got = (q[:, 2:].view(np.int8).astype(np.float32) * q[:, :2].copy().view(np.float16).astype(np.float32)).reshape(-1)
        hf = {v: k for k, v in GLOBAL_MAP.items()}.get(name)
        if hf is None:
            il = int(name.split(".")[1])
            tail = name.split(".", 2)[2]
            hf = next((f"model.layers.{il}.{k}" for k, v in layer_map(il).items() if v == tail), None)
        if name.endswith("engram_kv.weight"):
            eg = f"model.layers.1.engram_layer."
            ref = np.concatenate([tr.f32(eg + f"key_projs.{c}.weight").reshape(-1) for c in range(4)] + [tr.f32(eg + "value_proj.weight").reshape(-1)])
        elif name.endswith("attn_k_b.weight"):
            tc = manifest["config"]["text_config"]
            nope, vdim, lora = int(tc["qk_nope_head_dim"]), int(tc["v_head_dim"]), int(tc["kv_lora_rank"])
            kv = tr.f32("model.layers.1.self_attn.kv_b_proj.weight").reshape(-1, nope + vdim, lora)
            ref = kv[:, :nope, :].transpose(0, 2, 1).reshape(-1)
        else:
            ref = tr.f32(hf).reshape(-1)
        err = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30)
        lim = 1.0 / 127 if name.endswith("attn_k_b.weight") else 2.0 ** -10
        good = err <= lim
        ok &= bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: max error {err:.3g} of the largest value (limit {lim:.3g})")
    # the keys src/models/hy4flash/meta.hpp's validate_meta needs non-zero, and the vocabulary the engine sizes by
    kv = meta.get("gguf_kv") or {}
    need = ("block_count", "embedding_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
            "attention.kv_lora_rank", "expert_latent_length")
    missing = [k for k in need if not kv.get(P + k)]
    vocab = int(manifest["config"]["text_config"]["vocab_size"])
    n_tok = len(kv.get("tokenizer.ggml.tokens") or [])
    good = not missing and kv.get("general.architecture") in ("hy4flash", "hy_v4_flash") and n_tok == vocab
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} gguf_kv: {'the adapter keys present' if not missing else 'missing ' + ', '.join(missing)}, "
          f"{n_tok} tokens (vocab_size {vocab})")
    print("verify:", "passed" if ok else "FAILED")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--engram")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--out")
    ap.add_argument("--name", default="Hy4-flash SQ-64 (Strata, S4_K experts)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify")
    ap.add_argument("--retype")
    ap.add_argument("--remeta")
    a = ap.parse_args(argv)
    try:
        if a.remeta:
            if not a.tokenizer:
                ap.error("--remeta needs --tokenizer")
            remeta(a)
            return 0
        if a.retype:
            retype(a)
            return 0
        if a.verify:
            return 0 if verify(a) else 1
        if not (a.engram and a.tokenizer and a.out):
            ap.error("--engram, --tokenizer and --out are needed to build")
        build(a)
    except ConvertError as e:
        raise SystemExit(f"strata_hy4: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
