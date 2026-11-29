"""Local legacy DeepSeek GGUF + external E4M3/E8M0 Engram adapter. No downloads."""
import copy
import json
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from gguf_reader import TensorInfo
from model_sections import ConvertError
from arch.deepseek41 import DeepSeek41, P, GEOMETRY_KEYS, ENGRAM_KEYS


def table_descriptor(path, layer, rows):
    path = Path(path).resolve()
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ConvertError(f"{path}: truncated safetensors header")
        n = struct.unpack("<Q", raw)[0]
        if n > 16 << 20:
            raise ConvertError(f"{path}: invalid header length")
        head = json.loads(f.read(n))
    base = 8 + n
    result = {"path": str(path), "rows": rows, "layer": layer}
    ranges = []
    for suffix, dtype, cols, field in (("weight", "F8_E4M3", 256, "weights_offset"),
                                      ("scale", "F8_E8M0", 8, "scales_offset")):
        t = head.get(f"layers.{layer}.engram.embed.{suffix}")
        if not t or t["dtype"] != dtype or t["shape"] != [rows, cols]:
            raise ConvertError(f"{path}: unexpected {suffix} dtype/shape")
        a, b = t["data_offsets"]
        if a < 0 or b-a != rows*cols or base+b > path.stat().st_size:
            raise ConvertError(f"{path}: invalid {suffix} range")
        result[field] = base+a
        ranges.append((a,b))
    if max(a for a,b in ranges) < min(b for a,b in ranges):
        raise ConvertError(f"{path}: overlapping weights and scales")
    return result


class ExternalDeepSeek(DeepSeek41):
    own_sections = {}
    def __init__(self, tables):
        self.tables = tables
    def check(self, kv, own):
        if sum(kv[P+"ple.head_vocab_sizes"]) != sum(t["rows"] for t in self.tables):
            raise ConvertError("Engram head sizes do not match external tables")
    def meta_extra(self, kv, tensors, own):
        rows = sum(t["rows"] for t in self.tables)
        return {"arch": self.name,
                "geometry": {k: kv[P+k] for k in GEOMETRY_KEYS if P+k in kv},
                "engram": {"type": "external_e4m3_e8m0", "type_id": 1001,
                    "rows": rows, "row_values": 256, "row_bytes": 264,
                    "external_fp8": self.tables,
                    **{k: kv[P+k] for k in ENGRAM_KEYS if P+k in kv},
                    "token_map": "gguf_kv:"+P+"engram.token_map"}}


def prepare(model, root):
    kv = model.files[0].metadata
    if kv.get("general.architecture") != "deepseek41":
        raise ConvertError("external Engram requires deepseek41")
    layers = kv.get(P+"engram.layer_ids")
    counts = kv.get(P+"engram.num_embeddings")
    if not layers or not counts or len(layers) != len(counts):
        raise ConvertError("missing legacy Engram layer geometry")
    tables = [table_descriptor(Path(root)/f"engram-layers.{l}"/f"engram-L{l}.safetensors", l, int(n))
              for l,n in zip(layers,counts)]
    def integers(name, dtype, count):
        g,t,p = model.where[name]
        if t.type_name != ("I32" if dtype == "<i4" else "I64") or t.elements != count:
            raise ConvertError(f"{name}: unexpected integer geometry")
        return np.frombuffer(model.bytes(name), dtype=dtype).astype(object).tolist()
    ngram = int(kv[P+"engram_max_ngram_size"])
    heads = int(kv[P+"engram_n_heads"])
    cols = (ngram-1)*heads
    primes = integers("engram_primes.weight", "<i8", len(layers)*cols)
    offsets = integers("engram_offsets.weight", "<i8", len(layers)*cols)
    mult = integers("engram_multipliers.weight", "<i8", len(layers)*ngram)
    token_map = integers("engram_token_map.weight", "<i4", len(kv["tokenizer.ggml.tokens"]))
    if any(v < 0 for v in mult) or max(mult)*max(token_map) >= 2**63:
        raise ConvertError("legacy signed Engram hash can overflow; unsupported multiplier range")
    if int(kv.get(P+"engram_head_dim",256)) != 256:
        raise ConvertError("external Engram reader requires 256-value rows")
    base = 0
    for i,count in enumerate(counts):
        at = 0
        for j in range(cols):
            k = i*cols+j
            if primes[k] <= 0 or offsets[k] != at:
                raise ConvertError("invalid legacy Engram head offsets")
            offsets[k] += base
            at += primes[k]
        if at != count:
            raise ConvertError("Engram head row sum mismatch")
        base += count
    if base >= 2**31 or min(token_map) < 0 or max(token_map) >= kv[P+"engram_compressed_vocab_size"]:
        raise ConvertError("Engram row/token-map bounds exceed reader contract")
    kv.update({P+"ple.layers": layers, P+"ple.ngram_size": ngram, P+"ple.heads_per_ngram": heads,
        P+"ple.head_vocab_sizes": primes, P+"ple.head_offsets": offsets,
        P+"ple.layer_multipliers": mult, P+"engram.token_map": token_map,
        P+"embedding_length_per_layer_input": 256,
        P+"engram.pad_token_id": kv[P+"engram_pad_token_id"],
        P+"engram.compressed_vocab_size": kv[P+"engram_compressed_vocab_size"]})
    for name in ("engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight", "engram_token_map.weight"):
        del model.where[name]
    model._external_temp = tempfile.TemporaryDirectory(prefix="basalt-engram-")
    generated = Path(model._external_temp.name)/"engram-gates.f32"
    with generated.open("wb") as out:
        for l in layers:
            def bf16(name):
                g,t,p = model.where[name]
                if t.type_name != "BF16" or list(t.shape) != [kv[P+"embedding_length"], kv[P+"hyper_connection.count"]]:
                    raise ConvertError(f"{name}: unexpected BF16 gate geometry")
                return (model.bytes(name).view("<u2").astype("<u4") << 16).view("<f4")
            q,k = f"blk.{l}.engram_q.weight",f"blk.{l}.engram_k.weight"
            values = bf16(q)*bf16(k)
            if not np.isfinite(values).all():
                raise ConvertError("nonfinite Engram gate product")
            name = f"blk.{l}.engram_gate.weight"
            t = TensorInfo(name, list(model.where[q][1].shape), 0, "F32", out.tell())
            out.write(values.astype("<f4").tobytes())
            del model.where[q], model.where[k]
            model.where[name] = (SimpleNamespace(data_start=0),t,generated)
            old,new = f"blk.{l}.engram_wkv.weight", f"blk.{l}.engram_kv.weight"
            g,t,p = model.where.pop(old)
            t = copy.copy(t); t.name = new
            model.where[new] = g,t,p
    for name,(g,t,p) in list(model.where.items()):
        if name.endswith(".attn_output_a.weight") and len(t.shape) == 3:
            t = copy.copy(t); t.shape = [t.shape[0],t.shape[1]*t.shape[2]]
            model.where[name] = g,t,p
    return ExternalDeepSeek(tables)
