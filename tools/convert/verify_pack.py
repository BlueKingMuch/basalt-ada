"""Read a .basalt file built from a GGUF back and check it against the GGUF (tools/convert/convert.py --verify).

  * every section's SHA-256 (the header's) against its bytes;
  * every source tensor found exactly once, where the pack says: the dense index (`dense`, `mtp/dense`), the expert
    layouts (`experts`, `mtp/experts`: each expert's slice of the role), or meta.tensors (`gguf` and the own sections);
  * its type, shape and size as the pack records them, and its bytes by SHA-256 against the source's;
  * nothing in the pack's indexes that the source lacks; the section and tensor alignments;
  * the tokenizer and metadata the engine reads (vocabulary size, chat template, license, tensor table).
A tensor convert.py rounded to Q8_0 (meta.conversions.q8_0_from_float) is checked as its source rounded again, and an
Engram table left in another file (meta.engram.external, --engram-strata) by its row count and that file's size.
Writes nothing; returns True when everything agrees. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import arch as A  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile  # noqa: E402
import arch as A  # noqa: E402

CHUNK = 64 << 20
ROLES = ("gate", "up", "down")
EXPERT = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


def sha(view: np.ndarray) -> str:
    h = hashlib.sha256()
    for i in range(0, view.size, CHUNK):
        h.update(view[i:i + CHUNK])
    return h.hexdigest()


def parse_layout(text: bytes):
    """-> {layer: (gate_type, up_type, down_type, offset, blob)}, n_expert, total"""
    lines = text.decode("utf-8").splitlines()
    m = re.search(r"\(n_expert (\d+), total (\d+)\)", lines[0])
    layers = {}
    for line in lines[1:]:
        if line.strip() and not line.startswith("#"):
            f = [int(x) for x in line.split()]
            ut = f[5] if len(f) >= 6 else f[1]
            layers[f[0]] = (f[1], ut, f[2], f[3], f[4])
    return layers, int(m.group(1)), int(m.group(2))


def parse_index(text: bytes) -> dict:
    """dense.index -> {name: row} for the tensors the pool holds (the others are served from `gguf`)."""
    out = {}
    for line in text.decode("utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        r = line.split()
        out[r[0]] = r
    return out


def verify(pack: str, first_gguf, workers: int = 16) -> bool:
    if "quantized_from" in json.loads(ModelFile(pack).read("meta")):
        import hy4flash_bf16
        return hy4flash_bf16.verify(pack, first_gguf, workers)
    t0 = time.time()
    problems: list[str] = []

    def bad(msg):
        problems.append(msg)
        print("  FAIL", msg, flush=True)

    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    eng = meta.get("engram") or {}
    ple_meta = meta.get("ple") or {}
    ext_ple = bool(ple_meta.get("external"))
    if isinstance(first_gguf, (str, Path)):
        paths = S.expand_shards(Path(first_gguf), external_ple=ext_ple)
    else:
        ggufs = [Path(p) for p in first_gguf]
        paths = S.expand_shards(ggufs[0], external_ple=ext_ple) if len(ggufs) == 1 else ggufs
    ext_table = "per_layer_token_embd.weight" if (eng.get("external") or ext_ple) else None   # its shard may hold only the header
    # The arch read from the first shard's own metadata ahead of the SourceModel: the own-section row geometry below
    # sizes its tensors, so this cannot wait for src.
    arch = A.for_architecture(S.GGUFFile(paths[0]).metadata.get("general.architecture"))
    # A pack built with --sections-from may carry an own-section tensor whose source shard stops after its header;
    # that absence is described, and those tensors' bytes are reported rather than compared. Only the sections the
    # build recorded as copied may be short: without that record (a build that did not use --sections-from) a short
    # own section is truncation.
    copied = frozenset(meta.get("sections_from", {}).get("copied", ()))
    own = frozenset(name for name, section in arch.own_sections.items() if section in copied)
    if ext_table:
        own = own | frozenset({ext_table})
    src = S.SourceModel(paths, own, size_of=lambda name, t: arch.own_section_bytes(name, t), external_ple=ext_ple)
    # The pack names tensors as the converter saw them, after the arch split any the GGUF writes fused.
    src_kv = {k: v for g in src.files for k, v in g.metadata.items()}
    arch.split_source(src, src_kv, keep_nextn=bool((meta.get("mtp") or {}).get("from", "").startswith("gguf ")))
    qwen_nextn = int(src_kv.get("qwen4exp.nextn_predict_layers", 0)) if arch.name == "qwen4exp" else 0
    mtp_converted_prefix = f"blk.{int(src_kv['qwen4exp.block_count']) - qwen_nextn}." if qwen_nextn else None
    conv = meta.get("conversions") or {}
    compat_bf16 = bool(conv.get("compat_bf16", False))
    converted = {r["name"]: r for r in conv.get("tensors", []) if isinstance(r, dict) and "name" in r}
    requant = set(conv.get("q8_0_from_float", {}).get("tensors", []))
    file_map = np.memmap(pack, dtype=np.uint8, mode="r")
    print(f"{pack}: {len(m.names())} sections, {Path(pack).stat().st_size} bytes; source {len(paths)} GGUFs, {len(src.where)} tensors")

    # sections: alignment and checksums
    print("sections:")
    with ThreadPoolExecutor(8) as ex:
        sums = dict(zip(m.names(), ex.map(m.verify, m.names())))
    for name in m.names():
        off, size = m.section(name)
        ok = sums[name] and off % SECTION_ALIGN == 0
        print(f"  {name:<24} {off:>16} {size:>16}  {'sha256 ok' if sums[name] else 'sha256 MISMATCH'}")
        if not ok:
            bad(f"section {name}: " + ("checksum differs" if not sums[name] else "not 2 MiB aligned"))

    def section_view(name):
        off, size = m.section(name)
        return file_map[off:off + size]

    # where each source tensor is: name -> (kind, args)
    # (the `gguf` section holds every tensor outside the experts and the own sections, so a float tensor is there and
    # in the dense pool, or in `gguf.q8_0` rounded; any other second place is an error)
    where: dict[str, list] = {}

    def place(name, loc):
        if name not in src.where:
            bad(f"{loc[0]} holds {name}, which the source does not have")
            return
        have = where.setdefault(name, [])
        if have and {have[0][0], loc[0]} not in ({"dense", "gguf"}, {"mtp/dense", "gguf"}, {"dense", "gguf.q8_0"}):
            bad(f"{name} is stored twice ({have[0][0]} and {loc[0]})")
        else:
            have.append(loc)

    for pre in ("", "mtp/"):
        if pre + "experts.layout" in m.sections:
            layers, n_exp, total = parse_layout(m.read(pre + "experts.layout"))
            if total != m.section(pre + "experts")[1]:
                bad(f"{pre}experts.layout totals {total} bytes, the section is {m.section(pre + 'experts')[1]}")
            for l, (gt, ut, dt, off, blob) in layers.items():
                names = [f"blk.{l}.ffn_{r}_exps.weight" for r in ROLES]
                if any(n not in src.where for n in names):
                    bad(f"{pre}experts layer {l}: the source lacks {names}")
                    continue
                ts = [src.where[n][1] for n in names]
                per = [t.expected_bytes() // n_exp for t in ts]
                if sum(per) != blob or (ts[0].type_id, ts[1].type_id, ts[2].type_id) != (gt, ut, dt) \
                        or off < 0 or off + blob * n_exp > total:
                    bad(f"{pre}experts layer {l}: layout {gt}/{ut}/{dt}/{blob} does not match the source tensors")
                role_off = [0, per[0], per[0] + per[1]]
                for n, ro, p in zip(names, role_off, per):
                    place(n, (pre + "experts", off, blob, n_exp, ro, p))
            n_in = sum(1 for n in src.where if EXPERT.match(n) and int(EXPERT.match(n).group(1)) in
                       {l for l in layers})
            if n_in != 3 * len(layers):
                bad(f"{pre}experts: {len(layers)} layers listed, {n_in} source expert tensors of those layers")
    for pre in ("", "mtp/"):
        if pre + "dense.index" in m.sections:
            raw_idx = m.read(pre + "dense.index")
            if pre == "mtp/" and not raw_idx.startswith(b"# dense index "):
                # 6-column external MTP drafter index (`short kind rows cols off len`), not sourced from --gguf
                sec_size = m.section("mtp/dense")[1] if "mtp/dense" in m.sections else -1
                for line in raw_idx.decode("utf-8").splitlines():
                    if not line.strip() or line.startswith("#"):
                        continue
                    r = line.split()
                    if len(r) != 6:
                        bad(f"mtp/dense.index: malformed row {line!r}")
                        continue
                    off, ln = int(r[4]), int(r[5])
                    if off < 0 or ln < 0 or off + ln > sec_size:
                        bad(f"mtp/dense.index: {r[0]} ({off}+{ln}) lies outside mtp/dense ({sec_size} bytes)")
                continue
            for name, r in parse_index(raw_idx).items():
                if r[2] == "0" and r[4] == "0":
                    continue           # served from `gguf`; meta.tensors places it
                place(name, (pre + "dense", int(r[3]), int(r[4]), r[2]))
    for name, e in meta["tensors"].items():
        place(name, (e.get("section", "gguf"), e["offset"], e["bytes"], e))
    if ext_ple and "per_layer_token_embd.weight" in where:
        bad("meta.ple.external is set, but per_layer_token_embd.weight is still in the pack")
    if mtp_converted_prefix and "mtp/experts" in m.sections:
        exp_gt = src.where.get(mtp_converted_prefix + "ffn_gate_exps.weight")
        if exp_gt is not None:
            eh, eff, ene = (int(d) for d in exp_gt[1].shape)
            want_exp_b = ene * 3 * (eh * eff * 18 // 64)
            if m.section("mtp/experts")[1] != want_exp_b:
                bad(f"mtp/experts is {m.section('mtp/experts')[1]} bytes, expected {want_exp_b}")
    missing = [n for n in src.where if n not in where and n != ext_table
               and not (mtp_converted_prefix and n.startswith(mtp_converted_prefix))]
    if missing:
        bad(f"{len(missing)} source tensors are nowhere in the pack: {missing[:6]}")

    # type, shape, size against the source
    kind = {v: k for k, v in S.KIND.items()}
    kind["3"] = "F32"                  # stored as F32 in dense; the loader narrows to F16
    for name, loc in ((n, l) for n, ls in where.items() for l in ls):
        g, t, p = src.where[name]
        nb = arch.own_section_bytes(name, t)
        if loc[0] in ("dense", "mtp/dense"):
            _, off, ln, k = loc
            if name in converted:
                rec = converted[name]
                dst = rec.get("dst_type")
                exp_k = "3" if (dst == "F16" and t.type_name == "F32") else S.KIND.get(dst)
                elem_bytes = {"F32": 4, "F16": 2, "BF16": 2}.get(kind.get(exp_k, ""))
                if rec.get("src_type") not in (None, t.type_name) or k != exp_k \
                        or elem_bytes is None or ln != t.elements * elem_bytes:
                    bad(f"{name}: converted dense entry kind {k} of {ln} bytes disagrees with {rec}")
            elif ln != nb or kind.get(k) != t.type_name:
                bad(f"{name}: the dense index has kind {k} of {ln} bytes, the source {t.type_name} of {nb}")
        elif loc[0] in ("experts", "mtp/experts"):
            pass
        else:
            e = loc[3]
            if name in requant:   # the source's floats rounded to Q8_0: 34 bytes per 32 values
                if e["type_id"] != 8 or e.get("from") != t.type_name or [int(x) for x in e["shape"]] != [int(x) for x in t.shape] \
                        or e["bytes"] != math.prod(int(x) for x in t.shape) // 32 * 34:
                    bad(f"{name}: meta.tensors says {e['type']} {e['shape']} {e['bytes']} bytes from {e.get('from')}, "
                        f"the source is {t.type_name} {list(t.shape)}")
            elif e["bytes"] != nb or e["type_id"] != t.type_id or [int(x) for x in e["shape"]] != [int(x) for x in t.shape]:
                bad(f"{name}: meta.tensors says {e['type']} {e['shape']} {e['bytes']} bytes, the source {t.type_name} {list(t.shape)} {nb}")
            if loc[0] == "gguf" and loc[1] % TENSOR_ALIGN:
                bad(f"{name}: offset {loc[1]} in gguf is not 4096 aligned")

    # bytes: one task per tensor
    def pack_bytes_hash(name, loc):
        if loc[0] in ("experts", "mtp/experts"):
            _, off, blob, n_exp, ro, per = loc
            sec = section_view(loc[0])
            h = hashlib.sha256()
            for e in range(n_exp):
                a = off + e * blob + ro
                h.update(sec[a:a + per])
            return h.hexdigest()
        sec = section_view(loc[0])
        off, n = loc[1], loc[2]
        return sha(sec[off:off + n])

    def one(name):
        if name in src.short:    # the shard stops after its header: the section was copied from --sections-from
            return name, None
        raw = src.bytes(name)    # size_of's row geometry applies, so an own-section tensor hashes whole rows
        a = sha(raw)
        t = src.where[name][1]
        conv_res = None
        q = None
        for loc in where[name]:
            if loc[0] == "gguf.q8_0":   # its gguf.q8_0 copy is the source rounded again; the dense pool keeps the source bytes
                if name not in requant:
                    return name, False
                if q is None:
                    arr, ty = np.asarray(raw), t.type_name
                    x = (arr.view(np.float32) if ty == "F32" else arr.view(np.float16).astype(np.float32) if ty == "F16"
                         else S._bf16_to_f32(arr.view(np.uint16)))
                    q = hashlib.sha256(S.q8_0(x)).hexdigest()
                if q != pack_bytes_hash(name, loc):
                    return name, False
            elif loc[0] in ("dense", "mtp/dense") and name in converted:
                if conv_res is None:
                    got = S.convert_tensor(name, t.type_name, raw, compat_bf16, arch)
                    if isinstance(got, str):
                        return name, False
                    conv_res = (got[0], len(got[1]), hashlib.sha256(got[1]).hexdigest())
                exp_k, exp_len, exp_sha = conv_res
                src_sha = converted[name].get("source_sha256")
                if loc[3] != exp_k or loc[2] != exp_len or exp_sha != pack_bytes_hash(name, loc) \
                        or (src_sha is not None and src_sha != a):
                    return name, False
            elif a != pack_bytes_hash(name, loc):
                return name, False
        return name, True

    todo = [n for n in where if n in src.where]
    done = 0
    mism, skipped = [], []
    with ThreadPoolExecutor(12) as ex:
        for name, ok in ex.map(one, todo):
            done += 1
            if ok is None:
                skipped.append(name)
                print(f"  {name}: copied from --sections-from; bytes not compared", flush=True)
            elif not ok:
                mism.append(name)
                bad(f"{name}: bytes differ from the source")
            if done % 200 == 0:
                print(f"  {done}/{len(todo)} tensors checked", flush=True)
    print(f"tensors: {len(todo)} checked, {len(mism)} differ, {len(skipped)} copied from --sections-from")

    # summary by role
    role = defaultdict(lambda: [0, 0])
    for name, locs in where.items():
        t = src.where[name][1]
        for loc in locs:
            key = loc[0] + (" (bf16/f32 pool)" if loc[0].endswith("dense") else "")
            if loc[0] == "gguf":
                key = "gguf (" + t.type_name + ")"
            role[key][0] += 1
            role[key][1] += arch.own_section_bytes(name, t)
    print("by section:")
    for k, (n, b) in sorted(role.items()):
        print(f"  {k:<28} {n:>5} tensors {b / (1 << 30):>10.3f} GiB")
    print(f"  source: {len(src.where)} tensors, "
          f"{sum(arch.own_section_bytes(name, t) for name, (_, t, _) in src.where.items()) / (1 << 30):.3f} GiB;"
          f" located {len(where)} (float tensors are in the dense pool and in gguf)")

    # what the engine reads from the metadata and the tokenizer
    kv = meta.get("gguf_kv", {})
    toks = kv.get("tokenizer.ggml.tokens") or []
    if len(toks) != int(kv.get("hy_v4_flash.vocab_size", len(toks))):
        bad(f"vocabulary of {len(toks)} tokens, vocab_size {kv.get('hy_v4_flash.vocab_size')}")
    for f in ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json",
              "tokenizer/chat_template.jinja", "meta"):
        if f not in m.sections:
            bad(f"no {f} section")
    if "tokenizer/vocab.json" in m.sections:
        vocab = json.loads(m.read("tokenizer/vocab.json"))
        if len(vocab) != len(toks):
            bad(f"tokenizer/vocab.json has {len(vocab)} entries, the GGUF {len(toks)}")
    if "tokenizer/chat_template.jinja" in m.sections and \
            m.read("tokenizer/chat_template.jinja").decode("utf-8") != kv.get("tokenizer.chat_template"):
        bad("tokenizer/chat_template.jinja differs from the GGUF's template")
    if not meta.get("license", {}).get("text"):
        if any(s.get("path") == "hf/LICENSE" for s in meta.get("sources", [])):
            bad("meta.license has no text")
        else:
            print("  note: meta.license has no text (the --hf-dir had no LICENSE)")
    if eng.get("external"):
        t = src.where[ext_table][1]
        p = Path(eng["external"])
        pages = (eng["rows"] + eng["rows_per_page"] - 1) // eng["rows_per_page"]
        if [int(x) for x in t.shape] != [eng["row_values"], eng["rows"]]:
            bad(f"meta.engram has {eng['rows']} rows of {eng['row_values']}, the source table is {list(t.shape)}")
        if not p.is_file() or p.stat().st_size < eng["file_offset"] + pages * eng["page_bytes"]:
            bad(f"meta.engram.external {p} is missing or shorter than {eng['rows']} rows from byte {eng['file_offset']}")
    elif eng and eng["bytes"] != m.section(eng["section"])[1]:
        bad(f"meta.engram says {eng['bytes']} bytes, section {eng['section']} is {m.section(eng['section'])[1]}")

    print(f"verify: {'OK' if not problems else str(len(problems)) + ' problems'} in {time.time() - t0:.0f} s")
    return not problems
