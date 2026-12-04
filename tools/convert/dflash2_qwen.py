"""Convert incoai/Qwen3.8-Flash-Next-DFlash2 (DFlash2DraftModel) to a Basalt .dflash2 sidecar
or attach/roll back a `dflash2` section inside an existing Qwen3.8-Flash-Next .basalt file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import struct
import sys
import tempfile

import numpy as np

TOOLS_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
CONVERT_DIR = pathlib.Path(__file__).resolve().parent
if str(CONVERT_DIR) not in sys.path:
    sys.path.insert(0, str(CONVERT_DIR))

import model_file as MF  # noqa: E402
import model_sections as S  # noqa: E402

MAGIC = b"BSLTDF2\x01"
ALIGN = 256
HEADER_STRUCT = struct.Struct("<8sQ")

DFLASH2_LAYER = {
    "input_layernorm.weight": ("attn_norm.weight", "F32"),
    "post_attention_layernorm.weight": ("post_attention_norm.weight", "F32"),
    "self_attn.q_proj.weight": ("attn_q.weight", "Q8_0"),
    "self_attn.k_proj.weight": ("attn_k.weight", "Q8_0"),
    "self_attn.v_proj.weight": ("attn_v.weight", "Q8_0"),
    "self_attn.o_proj.weight": ("attn_output.weight", "Q8_0"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "Q8_0"),
    "mlp.up_proj.weight": ("ffn_up.weight", "Q8_0"),
    "mlp.down_proj.weight": ("ffn_down.weight", "Q8_0"),
    "attention_conv.base_kernel": ("attn_conv.base", "F32"),
    "attention_conv.kernel_projection.weight": ("attn_conv.weight", "Q8_0"),
    "mlp_conv.base_kernel": ("ffn_conv.base", "F32"),
    "mlp_conv.kernel_projection.weight": ("ffn_conv.weight", "Q8_0"),
}

DFLASH2_GLOBAL = {
    "fc.weight": ("fc.weight", "Q8_0"),
    "hidden_norm.weight": ("hidden_norm.weight", "F32"),
    "norm.weight": ("norm.weight", "F32"),
    "candidate_selector.hidden_projection.weight": ("selector.hidden.weight", "BF16"),
    "candidate_selector.predecessor_codebook": ("selector.pred", "BF16"),
    "candidate_selector.successor_codebook": ("selector.succ", "BF16"),
}


def _align_up(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def _read_bf16_u16(path: pathlib.Path, off: int, shape: list[int], nbytes: int) -> np.ndarray:
    expected = int(np.prod(shape)) * 2
    if nbytes != expected:
        raise S.ConvertError(f"{path}: expected {expected} bytes for shape {shape}, got {nbytes}")
    return np.fromfile(path, dtype="<u2", count=int(np.prod(shape)), offset=off).reshape(shape)


def _validate_config(cfg: dict) -> dict:
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        raise S.ConvertError("checkpoint is not DFlash2DraftModel")
    dc = cfg.get("dflash_config") or {}
    if cfg.get("is_causal", False) not in (False, True):
        raise S.ConvertError("expected boolean is_causal in DFlash2DraftModel config")
    layer_types = cfg.get("layer_types") or []
    n_layers = int(cfg["num_hidden_layers"])
    if len(layer_types) != n_layers or set(layer_types) != {"sliding_attention"}:
        raise S.ConvertError(f"unsupported layer_types: {layer_types}")
    if cfg.get("attention_bias") or cfg.get("hidden_act", "silu") != "silu":
        raise S.ConvertError("attention biases or non-SiLU activations are not supported")
    if int(dc.get("conv_kernel_size", 0)) != 2:
        raise S.ConvertError(f"expected conv_kernel_size=2, got {dc.get('conv_kernel_size')}")
    mode = dc.get("selector_softcap_mode", "after_correction")
    if mode != "after_correction":
        raise S.ConvertError(f"unsupported selector_softcap_mode: {mode}")

    n_target = int(cfg.get("num_target_layers") or dc.get("num_target_layers") or 48)
    targets = [int(x) for x in dc.get("target_layer_ids") or []]
    if not targets or targets != sorted(set(targets)) or targets[0] < 0 or targets[-1] >= n_target:
        raise S.ConvertError(f"invalid target_layer_ids {targets} for num_target_layers={n_target}")
    n_vocab = int(cfg["vocab_size"])
    mask_id = int(dc["mask_token_id"])
    if mask_id < 0 or mask_id >= n_vocab:
        raise S.ConvertError(f"mask_token_id {mask_id} outside vocab_size {n_vocab}")

    rope = cfg.get("rope_parameters") or {}
    rope_theta = float(rope.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    softcap = float(dc.get("final_logit_softcapping") or 0.0)
    hidden_size = int(cfg["hidden_size"])
    return {
        "format": "basalt-dflash2",
        "version": 1,
        "arch": "qwen4_moe" if hidden_size == 2048 else "qwen3_5_moe",
        "block_count": n_layers,
        "block_size": int(dc["block_size"]),
        "mask_token_id": mask_id,
        "targets": targets,
        "conv_kernel": int(dc["conv_kernel_size"]),
        "conv_group": int(dc["conv_group_size"]),
        "selector_rank": int(dc["selector_rank"]),
        "selector_top_k": int(dc["selector_top_k"]),
        "logit_softcap": softcap,
        "sliding_window": int(cfg["sliding_window"]),
        "head_count": int(cfg["num_attention_heads"]),
        "head_count_kv": int(cfg["num_key_value_heads"]),
        "head_dim": int(cfg["head_dim"]),
        "hidden_size": hidden_size,
        "ffn_length": int(cfg["intermediate_size"]),
        "vocab_size": n_vocab,
        "rope_freq_base": rope_theta,
        "rms_eps": float(cfg["rms_norm_eps"]),
    }


def _expected_bytes(dtype: str, shape: list[int]) -> int:
    if dtype == "F32":
        return int(np.prod(shape)) * 4
    if dtype == "BF16":
        return int(np.prod(shape)) * 2
    if dtype == "Q8_0":
        rows, cols = shape
        if cols % 32 != 0:
            raise S.ConvertError(f"Q8_0 cols must be divisible by 32, got {cols}")
        return rows * (cols // 32) * 34
    raise S.ConvertError(f"unsupported dtype {dtype}")


def convert_checkpoint(checkpoint_dir: pathlib.Path, out_path: pathlib.Path, vocab_override: int | None = None) -> dict:
    """Convert a DFlash2DraftModel checkpoint directory into a standalone `.dflash2` file."""
    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.is_file():
        raise S.ConvertError(f"missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    meta = _validate_config(cfg)
    if vocab_override is not None:
        if vocab_override <= 0 or vocab_override > meta["vocab_size"]:
            raise S.ConvertError(f"invalid vocab_override {vocab_override} vs config {meta['vocab_size']}")
        meta["vocab_size"] = int(vocab_override)
    if meta["mask_token_id"] >= meta["vocab_size"]:
        raise S.ConvertError(f"mask_token_id {meta['mask_token_id']} outside vocab {meta['vocab_size']}")

    st_files = sorted(checkpoint_dir.glob("*.safetensors"))
    if not st_files:
        raise S.ConvertError(f"no .safetensors files in {checkpoint_dir}")

    sources: dict[str, tuple[pathlib.Path, int, str, list[int], int]] = {}
    for sf in st_files:
        head, base = S.read_safetensors_header(sf)
        for k, v in sorted(
            ((k, v) for k, v in head.items() if k != "__metadata__"),
            key=lambda kv: kv[1]["data_offsets"][0],
        ):
            if k in sources:
                raise S.ConvertError(f"duplicate tensor {k}")
            a, b = v["data_offsets"]
            sources[k] = (sf, base + a, v["dtype"], [int(x) for x in v["shape"]], b - a)

    H = meta["hidden_size"]
    n_targets = len(meta["targets"])
    n_layers = meta["block_count"]
    n_vocab = meta["vocab_size"]

    plan: list[tuple[str, str, str, list[int]]] = []
    seen_names: set[str] = set()
    for src_name, (_, _, dt, shape, _) in sources.items():
        m = re.fullmatch(r"layers\.(\d+)\.(.+)", src_name)
        rule = DFLASH2_LAYER.get(m.group(2)) if m else DFLASH2_GLOBAL.get(src_name)
        if rule is None:
            raise S.ConvertError(f"unrecognized drafter tensor: {src_name}")
        if dt != "BF16":
            raise S.ConvertError(f"{src_name}: expected BF16, got {dt}")
        out_name_base, out_dtype = rule
        out_name = "dflash2." + (f"blk.{m.group(1)}.{out_name_base}" if m else out_name_base)
        if src_name == "fc.weight" and shape != [H, H * n_targets]:
            raise S.ConvertError(f"fc.weight shape {shape}, expected {[H, H * n_targets]}")
        if src_name in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            if len(shape) != 2 or shape[0] < n_vocab:
                raise S.ConvertError(f"{src_name}: shape {shape} smaller than vocab {n_vocab}")
            out_shape = [n_vocab, shape[1]]
        else:
            out_shape = list(shape)
        if out_dtype == "Q8_0" and (len(out_shape) != 2 or out_shape[1] % 32 != 0):
            raise S.ConvertError(f"{src_name}: shape {out_shape} incompatible with Q8_0")
        plan.append((out_name, src_name, out_dtype, out_shape))
        seen_names.add(out_name)

    need = {"dflash2." + r[0] for r in DFLASH2_GLOBAL.values()}
    need |= {f"dflash2.blk.{l}.{r[0]}" for l in range(n_layers) for r in DFLASH2_LAYER.values()}
    missing = sorted(need - seen_names)
    if missing:
        raise S.ConvertError(f"missing tensors: {', '.join(missing[:8])}")

    # Preserve canonical tensor order (global first in DFLASH2_GLOBAL order, then layers 0..N-1).
    order_key = {name: i for i, name in enumerate(
        ["dflash2." + r[0] for r in DFLASH2_GLOBAL.values()]
        + [f"dflash2.blk.{l}.{r[0]}" for l in range(n_layers) for r in DFLASH2_LAYER.values()]
    )}
    plan.sort(key=lambda item: order_key[item[0]])

    tensors_meta: dict[str, dict] = {}
    cursor = 0
    payload_specs: list[tuple[str, str, str, list[int], int, int]] = []
    for out_name, src_name, out_dtype, out_shape in plan:
        nbytes = _expected_bytes(out_dtype, out_shape)
        tensors_meta[out_name] = {
            "dtype": out_dtype,
            "shape": out_shape,
            "offset": cursor,
            "bytes": nbytes,
        }
        payload_specs.append((out_name, src_name, out_dtype, out_shape, cursor, nbytes))
        cursor = _align_up(cursor + nbytes, ALIGN)

    meta["tensors"] = tensors_meta
    meta["payload_bytes"] = cursor
    json_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=False).encode("utf-8")
    header_pad = _align_up(HEADER_STRUCT.size + len(json_bytes), ALIGN) - (HEADER_STRUCT.size + len(json_bytes))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(HEADER_STRUCT.pack(MAGIC, len(json_bytes)))
            f.write(json_bytes)
            if header_pad:
                f.write(b"\0" * header_pad)
            written = 0
            for out_name, src_name, out_dtype, out_shape, off, nbytes in payload_specs:
                if off > written:
                    f.write(b"\0" * (off - written))
                    written = off
                sf, src_off, _, src_shape, src_bytes = sources[src_name]
                u16 = _read_bf16_u16(sf, src_off, src_shape, src_bytes)
                if u16.shape != tuple(out_shape):
                    u16 = u16[: out_shape[0], : out_shape[1]]
                f32 = S._bf16_to_f32(u16)
                if not np.isfinite(f32).all():
                    raise S.ConvertError(f"non-finite values in {src_name}")
                if out_dtype == "F32":
                    raw = np.ascontiguousarray(f32, dtype="<f4").tobytes()
                elif out_dtype == "BF16":
                    raw = np.ascontiguousarray(u16, dtype="<u2").tobytes()
                elif out_dtype == "Q8_0":
                    raw = S.q8_0(f32)
                else:
                    raise S.ConvertError(f"unhandled dtype {out_dtype}")
                if len(raw) != nbytes:
                    raise S.ConvertError(f"{out_name}: wrote {len(raw)} bytes, expected {nbytes}")
                f.write(raw)
                written += len(raw)
            if cursor > written:
                f.write(b"\0" * (cursor - written))
            f.flush()
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return meta


def attach_dflash2(basalt_path: pathlib.Path, dflash2_file: pathlib.Path, undo_dir: pathlib.Path) -> None:
    mf = MF.ModelFile(str(basalt_path))
    meta = json.loads(mf.read("meta"))
    with open(dflash2_file, "rb") as f:
        hdr_head = f.read(HEADER_STRUCT.size)
        magic, json_len = HEADER_STRUCT.unpack(hdr_head)
        if magic != MAGIC:
            raise ValueError(f"{dflash2_file}: invalid .dflash2 magic")
        df_meta = json.loads(f.read(json_len))

    # Validate compatibility against vocab.json when present.
    if "tokenizer/vocab.json" in mf.sections:
        vocab_len = len(json.loads(mf.read("tokenizer/vocab.json")))
        if vocab_len != int(df_meta["vocab_size"]):
            raise ValueError(f"vocab mismatch: basalt has {vocab_len}, dflash2 has {df_meta['vocab_size']}")

    h = hashlib.sha256()
    with open(dflash2_file, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    meta["dflash2"] = {
        "source": dflash2_file.name,
        "sha256": h.hexdigest(),
        "bytes": dflash2_file.stat().st_size,
        "block_size": df_meta["block_size"],
        "targets": df_meta["targets"],
    }
    new_meta = (json.dumps(meta, indent=2) + "\n").encode("utf-8")
    MF.append_section(str(basalt_path), "dflash2", str(dflash2_file), new_meta, str(undo_dir))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path, help="DFlash2DraftModel directory")
    ap.add_argument("--out", type=pathlib.Path, help="Output .dflash2 file path")
    ap.add_argument("--vocab-size", type=int, default=None, help="Override/truncate vocab rows (default: config vocab_size)")
    ap.add_argument("--attach", type=pathlib.Path, help="Attach .dflash2 section to an existing .basalt file")
    ap.add_argument("--roll-back", type=pathlib.Path, help="Roll back an attached section on a .basalt file")
    ap.add_argument("--undo-dir", type=pathlib.Path, help="Undo directory for --attach / --roll-back")
    args = ap.parse_args(argv)

    if args.roll_back:
        if not args.undo_dir:
            ap.error("--roll-back requires --undo-dir")
        MF.undo_append(str(args.roll_back), str(args.undo_dir))
        print(f"rolled back {args.roll_back} using {args.undo_dir}")
        return 0

    df_path = args.out
    if args.checkpoint:
        if not df_path:
            if not args.attach:
                ap.error("--checkpoint requires --out or --attach")
            tmp = tempfile.NamedTemporaryFile(suffix=".dflash2", delete=False)
            tmp.close()
            df_path = pathlib.Path(tmp.name)
            try:
                meta = convert_checkpoint(args.checkpoint, df_path, args.vocab_size)
                print(f"converted {len(meta['tensors'])} tensors -> {df_path} ({df_path.stat().st_size} bytes)")
                if not args.undo_dir:
                    ap.error("--attach requires --undo-dir")
                attach_dflash2(args.attach, df_path, args.undo_dir)
                print(f"attached dflash2 section to {args.attach} (undo: {args.undo_dir})")
            finally:
                df_path.unlink(missing_ok=True)
            return 0
        meta = convert_checkpoint(args.checkpoint, df_path, args.vocab_size)
        print(f"converted {len(meta['tensors'])} tensors -> {df_path} ({df_path.stat().st_size} bytes)")

    if args.attach:
        if not df_path or not df_path.is_file():
            ap.error("--attach requires --out pointing to a converted .dflash2 file or --checkpoint")
        if not args.undo_dir:
            ap.error("--attach requires --undo-dir")
        attach_dflash2(args.attach, df_path, args.undo_dir)
        print(f"attached dflash2 section to {args.attach} (undo: {args.undo_dir})")
    elif not args.checkpoint:
        ap.error("specify --checkpoint, --attach, or --roll-back")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
