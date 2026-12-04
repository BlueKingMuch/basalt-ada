"""Unit tests for tools/convert/dflash2_qwen.py."""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

CONVERT_DIR = pathlib.Path(__file__).resolve().parent
TOOLS_DIR = CONVERT_DIR.parent
for p in (CONVERT_DIR, TOOLS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import dflash2_qwen as D  # noqa: E402
import model_file as MF  # noqa: E402
import model_sections as S  # noqa: E402


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return (u >> 16).astype("<u2")


def _write_safetensors(path: pathlib.Path, arrays: dict[str, np.ndarray]) -> None:
    hdr = {}
    blobs = []
    off = 0
    for name, arr in arrays.items():
        u16 = _f32_to_bf16_u16(arr)
        raw = u16.tobytes()
        hdr[name] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


class Dflash2QwenConvertTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.ck = self.root / "ck"
        self.ck.mkdir()

        H, I, K, KV, HD, V, RANK = 64, 128, 4, 2, 16, 48, 32
        cfg = {
            "architectures": ["DFlash2DraftModel"],
            "attention_bias": False,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 47,
                "selector_rank": RANK,
                "selector_top_k": 16,
                "target_layer_ids": [5, 15, 25, 35, 45],
            },
            "head_dim": HD,
            "hidden_act": "silu",
            "hidden_size": H,
            "intermediate_size": I,
            "is_causal": False,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "model_type": "qwen3",
            "num_attention_heads": K,
            "num_hidden_layers": 2,
            "num_key_value_heads": KV,
            "num_target_layers": 48,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
            "sliding_window": 2048,
            "vocab_size": V,
        }
        (self.ck / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        rng = np.random.default_rng(7)
        q_dim, kv_dim = K * HD, KV * HD
        proj_rows = (H // 16) * 2 * 2
        tensors = {
            "fc.weight": rng.standard_normal((H, H * 5)).astype(np.float32),
            "hidden_norm.weight": rng.standard_normal((H,)).astype(np.float32),
            "norm.weight": rng.standard_normal((H,)).astype(np.float32),
            "candidate_selector.hidden_projection.weight": rng.standard_normal((RANK, H)).astype(np.float32),
            "candidate_selector.predecessor_codebook": rng.standard_normal((V, RANK)).astype(np.float32),
            "candidate_selector.successor_codebook": rng.standard_normal((V, RANK)).astype(np.float32),
        }
        for l in range(2):
            p = f"layers.{l}."
            tensors.update({
                p + "input_layernorm.weight": rng.standard_normal((H,)).astype(np.float32),
                p + "post_attention_layernorm.weight": rng.standard_normal((H,)).astype(np.float32),
                p + "self_attn.q_proj.weight": rng.standard_normal((q_dim, H)).astype(np.float32),
                p + "self_attn.k_proj.weight": rng.standard_normal((kv_dim, H)).astype(np.float32),
                p + "self_attn.v_proj.weight": rng.standard_normal((kv_dim, H)).astype(np.float32),
                p + "self_attn.o_proj.weight": rng.standard_normal((H, q_dim)).astype(np.float32),
                p + "self_attn.q_norm.weight": rng.standard_normal((HD,)).astype(np.float32),
                p + "self_attn.k_norm.weight": rng.standard_normal((HD,)).astype(np.float32),
                p + "mlp.gate_proj.weight": rng.standard_normal((I, H)).astype(np.float32),
                p + "mlp.up_proj.weight": rng.standard_normal((I, H)).astype(np.float32),
                p + "mlp.down_proj.weight": rng.standard_normal((H, I)).astype(np.float32),
                p + "attention_conv.base_kernel": rng.standard_normal((2, 2, H)).astype(np.float32),
                p + "attention_conv.kernel_projection.weight": rng.standard_normal((proj_rows, H)).astype(np.float32),
                p + "mlp_conv.base_kernel": rng.standard_normal((2, 2, H)).astype(np.float32),
                p + "mlp_conv.kernel_projection.weight": rng.standard_normal((proj_rows, H)).astype(np.float32),
            })
        self.tensors = tensors
        _write_safetensors(self.ck / "model.safetensors", tensors)

    def tearDown(self):
        self.tmp.cleanup()

    def test_convert_sidecar_and_attach_rollback(self):
        out = self.root / "tiny.dflash2"
        meta = D.convert_checkpoint(self.ck, out)
        self.assertEqual(len(meta["tensors"]), 6 + 2 * 15)
        self.assertEqual(meta["targets"], [5, 15, 25, 35, 45])

        blob = out.read_bytes()
        magic, jlen = D.HEADER_STRUCT.unpack_from(blob, 0)
        self.assertEqual(magic, D.MAGIC)
        hdr = json.loads(blob[16 : 16 + jlen])
        data_off = D._align_up(16 + jlen, D.ALIGN)
        self.assertEqual(len(blob), data_off + hdr["payload_bytes"])
        for tmeta in hdr["tensors"].values():
            self.assertEqual(tmeta["offset"] % D.ALIGN, 0)

        # Spot-check F32 (base_kernel) and Q8_0 (fc.weight)
        base_meta = hdr["tensors"]["dflash2.blk.0.attn_conv.base"]
        base_got = np.frombuffer(blob, dtype="<f4", count=base_meta["bytes"] // 4, offset=data_off + base_meta["offset"])
        base_exp = S._bf16_to_f32(_f32_to_bf16_u16(self.tensors["layers.0.attention_conv.base_kernel"])).reshape(-1)
        np.testing.assert_allclose(base_got, base_exp, rtol=0, atol=0)

        fc_meta = hdr["tensors"]["dflash2.fc.weight"]
        fc_exp = S.q8_0(S._bf16_to_f32(_f32_to_bf16_u16(self.tensors["fc.weight"])))
        fc_got = blob[data_off + fc_meta["offset"] : data_off + fc_meta["offset"] + fc_meta["bytes"]]
        self.assertEqual(fc_got, fc_exp)

        # Test attach + verify + roll-back on a synthetic .basalt file
        basalt = self.root / "model.basalt"
        vocab_json = json.dumps({f"tok{i}": i for i in range(48)}).encode("utf-8")
        meta_json = json.dumps({"format": "basalt", "version": 2}).encode("utf-8")
        w = MF.ModelWriter(str(basalt))
        try:
            w.add_parts("tokenizer/vocab.json", [vocab_json])
            w.add_parts("meta", [meta_json])
        finally:
            w.close()
        orig_sha = hashlib.sha256(basalt.read_bytes()).hexdigest()

        undo_dir = self.root / "undo"
        D.attach_dflash2(basalt, out, undo_dir)
        mf = MF.ModelFile(str(basalt))
        self.assertIn("dflash2", mf.sections)
        self.assertTrue(mf.verify("dflash2"))
        self.assertEqual(mf.read("dflash2"), blob)

        D.main(["--roll-back", str(basalt), "--undo-dir", str(undo_dir)])
        self.assertEqual(hashlib.sha256(basalt.read_bytes()).hexdigest(), orig_sha)

    def test_validate_config_handles_null_num_target_layers_causal_true_and_2048_arch(self):
        cfg = json.loads((self.ck / "config.json").read_text(encoding="utf-8"))
        cfg["num_target_layers"] = None
        cfg["is_causal"] = True
        cfg["hidden_size"] = 2048
        cfg["dflash_config"]["num_target_layers"] = None
        cfg["dflash_config"]["target_layer_ids"] = [19, 23, 27, 31, 35]
        meta = D._validate_config(cfg)
        self.assertEqual(meta["arch"], "qwen4_moe")
        self.assertEqual(meta["hidden_size"], 2048)
        self.assertEqual(meta["targets"], [19, 23, 27, 31, 35])


if __name__ == "__main__":
    unittest.main()
