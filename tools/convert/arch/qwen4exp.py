"""Flash-Next (and any architecture without its own entry)."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

from . import Arch, gguf_stem, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")
# Qwen's LICENSE file of Qwen/Qwen4-35B-A3B
APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")
QWEN4_35B_WIDTH = 2048   # embedding_length of Qwen4-35B-A3B, the Apache-2.0 model of this architecture

# float form the engine reads each dense tensor in; other forms are converted and recorded in meta.conversions:
#   F32 -> BF16 when exactly BF16 (low 16 bits zero)              exact, by default
#   other F32, F16 or quantized -> BF16                           rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                       index kind 3, narrowed by the loader
#   F16 / BF16 -> F32                                             exact widening
# tensors not listed are written as stored (floats) or served from the `gguf` section (quantized)
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# PLE key encodings the engine reads natively; other quantized keys need --compat-bf16
NATIVE_PLE_KEY = {"Q2_0", "Q8_0"}


class Qwen4Exp(Arch):
    name = "qwen4exp"
    form_table = FORM
    # the PLE table comes from the `gguf` section, never the dense pool
    not_in_dense = frozenset({"per_layer_token_embd.weight"})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def native(self, name, type_name):
        return self.form_of(name) is None or (re.fullmatch(r"blk\.\d+\.ple_key\.weight", name) is not None and type_name in NATIVE_PLE_KEY)

    def split_source(self, model, kv, keep_nextn: bool = False):
        """llama.cpp's converter writes the matmuls that read one input as one weight [a | b] (rows of a, then rows of b) when the
        checkpoint is not pre-quantized: `attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`. The pack
        keeps them apart as Flash-Next's GGUFs did: each half is the rows of the merged tensor, a view of the same bytes.
        A GGUF that carries the model's next-n (MTP) layers as its last blocks has them left out first (drop_nextn) unless
        keep_nextn=True so convert.py can extract the built-in MTP drafter."""
        if not keep_nextn:
            kv = self.drop_nextn(model, kv)
        S = int(kv.get("qwen4exp.ssm.state_size", 0))
        k_heads, v_heads = int(kv.get("qwen4exp.ssm.group_count", 0)), int(kv.get("qwen4exp.ssm.time_step_rank", 0))
        lowrank, hc = int(kv.get("qwen4exp.hyper_connection.low_rank", 0)), int(kv.get("qwen4exp.hyper_connection.count", 0))
        halves = {"attn_qkv_gate": (("attn_qkv", 2 * k_heads * S + v_heads * S), ("attn_gate", v_heads * S)),
                  "ssm_beta_alpha": (("ssm_beta", v_heads), ("ssm_alpha", v_heads)),
                  "hc_attn_down_inject": (("hc_attn_down", lowrank), ("hc_attn_inject", hc)),
                  "hc_ffn_down_inject": (("hc_ffn_down", lowrank), ("hc_ffn_inject", hc))}
        where = {}
        for name, (g, t, p) in model.where.items():
            m = re.fullmatch(r"(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha|hc_attn_down_inject|hc_ffn_down_inject)\.weight", name)
            if m is None:
                where[name] = (g, t, p)
                continue
            from model_sections import ConvertError
            rows = t.shape[1] if len(t.shape) == 2 else 0
            parts = halves[m.group(2)]
            if rows != sum(r for _, r in parts) or t.expected_bytes() is None or t.expected_bytes() % rows:
                raise ConvertError(f"{name}: [{', '.join(str(d) for d in t.shape)}] does not hold {parts[0][1]} + {parts[1][1]} rows "
                                   f"(check the ssm, hyper_connection keys)")
            row_bytes = t.expected_bytes() // rows
            at = 0
            for part, n in parts:
                where[m.group(1) + part + ".weight"] = (g, dataclasses.replace(
                    t, name=m.group(1) + part + ".weight", shape=[t.shape[0], n], offset=t.offset + at * row_bytes), p)
                at += n
        model.where.clear()
        model.where.update(where)

    def check_external_ple(self, model, kv):
        """Verify all required backbone tensors are present when --external-ple omits shard 2's PLE table."""
        from model_sections import ConvertError
        if kv.get("general.architecture") != "qwen4exp":
            if "token_embd.weight" not in model.where:
                raise ConvertError("shard 1 lacks token_embd.weight")
            return
        n_layers = int(kv.get("qwen4exp.block_count", 0))
        if n_layers <= 0:
            raise ConvertError("missing or invalid qwen4exp.block_count")
        need = ["token_embd.weight", "output.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"]
        rec = kv.get("qwen4exp.attention.recurrent_layers")
        interval = int(kv.get("qwen4exp.full_attention_interval", 4))
        has_experts = int(kv.get("qwen4exp.expert_count", 0)) > 0
        ple_layers = {int(x) for x in (kv.get("qwen4exp.ple.layers") or ())}
        for l in range(n_layers):
            p = f"blk.{l}."
            for half in ("attn", "ffn"):
                for w in ("norm", "down", "up", "inject"):
                    need.append(f"{p}hc_{half}_{w}.weight")
            is_rec = bool(rec[l]) if isinstance(rec, list) and l < len(rec) else bool((l + 1) % interval)
            if is_rec:
                need += [f"{p}attn_qkv.weight", f"{p}attn_gate.weight", f"{p}ssm_a", f"{p}ssm_conv1d.weight",
                         f"{p}ssm_dt.bias", f"{p}ssm_alpha.weight", f"{p}ssm_beta.weight", f"{p}ssm_norm.weight",
                         f"{p}ssm_out.weight"]
            else:
                need += [f"{p}attn_q.weight", f"{p}attn_k.weight", f"{p}attn_v.weight", f"{p}attn_output.weight",
                         f"{p}attn_q_norm.weight", f"{p}attn_k_norm.weight", f"{p}indexer.q_proj.weight",
                         f"{p}indexer.k_proj.weight", f"{p}indexer.q_norm.weight", f"{p}indexer.k_norm.weight"]
            if has_experts:
                need += [f"{p}ffn_gate_inp.weight", f"{p}ffn_gate_exps.weight", f"{p}ffn_up_exps.weight",
                         f"{p}ffn_down_exps.weight", f"{p}ffn_gate_inp_shexp.weight", f"{p}ffn_gate_shexp.weight",
                         f"{p}ffn_up_shexp.weight", f"{p}ffn_down_shexp.weight"]
            else:
                need += [f"{p}ffn_gate.weight", f"{p}ffn_up.weight", f"{p}ffn_down.weight"]
            if l in ple_layers:
                need += [f"{p}ple_key.weight", f"{p}ple_value.weight", f"{p}ple_conv1d.weight",
                         f"{p}ple_norm_conv.weight", f"{p}ple_norm_key.weight", f"{p}ple_norm_query.weight"]
        missing = [n for n in need if n not in model.where]
        if missing:
            raise ConvertError(f"--external-ple: shard lacks {len(missing)} required backbone tensors: "
                               + ", ".join(missing[:8]) + (f" ... and {len(missing) - 8} more" if len(missing) > 8 else ""))

    @staticmethod
    def drop_nextn(model, kv):
        """Some llama.cpp Qwen4 GGUFs (Unsloth's, bartowski's) store the next-n draft layer as the last `nextn_predict_layers`
        blocks (block_count 41 for Qwen4-35B-A3B, `blk.40.nextn.*` beside an ordinary block's tensors). The engine reads no
        drafter from a qwen4exp GGUF's blocks: kept, the layer would become one more main layer. So its tensors leave the source,
        and the metadata reads as the GGUF without them (llama.cpp's own split of the same model: block_count 40, no
        nextn_predict_layers, the per-layer arrays one entry shorter); the drafter comes from --sections-from or there is none.
        Returns the metadata as the rest of the conversion reads it."""
        k, n = int(kv.get("qwen4exp.nextn_predict_layers", 0) or 0), int(kv.get("qwen4exp.block_count", 0) or 0)
        if k <= 0:
            return kv
        from model_sections import ConvertError
        if k >= n:
            raise ConvertError(f"qwen4exp.nextn_predict_layers {k} leaves no main layer of block_count {n}")
        drop = set(range(n - k, n))
        layer = lambda name: int(m.group(1)) if (m := re.match(r"blk\.(\d+)\.", name)) else None
        for L in sorted(drop):
            if not any(name.startswith(f"blk.{L}.nextn.") for name in model.where):
                raise ConvertError(f"blk.{L} is a next-n layer by qwen4exp.nextn_predict_layers but has no blk.{L}.nextn.* tensors")
        gone = [name for name in model.where if layer(name) in drop]
        for name in gone:
            del model.where[name]

        def trimmed(md):
            out = {}
            for key, v in md.items():
                if key == "qwen4exp.nextn_predict_layers":
                    continue
                if key == "qwen4exp.block_count":
                    v = n - k
                elif key.startswith("qwen4exp.") and isinstance(v, list) and len(v) == n:
                    v = v[:n - k]
                out[key] = v
            return out
        # the shards' own metadata, which the tensor table and the pack's gguf_kv are read from
        for g in getattr(model, "files", ()):
            new = trimmed(g.metadata)
            g.metadata.clear()
            g.metadata.update(new)
        print(f"note: blocks {', '.join(f'blk.{L}' for L in sorted(drop))} are the GGUF's next-n draft layer ({len(gone)} tensors): "
              f"left out; the pack has {n - k} layers and takes its drafter from --sections-from, if given", flush=True)
        return trimmed(kv)

    def license(self, kv):
        """The model's license, with its full text (the license requires it in every copy)."""
        declared = str(kv.get("general.license", "")).lower()
        if declared == "apache-2.0" or (not declared and kv.get("qwen4exp.embedding_length") == QWEN4_35B_WIDTH):
            lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        else:
            lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        stem = gguf_stem(first_gguf)
        m = re.search(r"qwen4-35b-a3b(?:[-._ ]+(.+))?$", stem, re.I)
        if m:
            return f"Qwen4-35B-A3B {m.group(1)}" if m.group(1) else "Qwen4-35B-A3B"
        tag = re.search(r"flash-next[-.](.+)$", stem, re.I)
        # the quant comes from the file name; without a tag the name carries none rather than a guessed one
        return f"Qwen3.8-Flash-Next {tag.group(1)}" if tag else "Qwen3.8-Flash-Next"


register(Qwen4Exp())
