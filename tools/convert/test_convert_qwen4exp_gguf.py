"""The GGUF -> pack path for the GGUFs llama.cpp's converter writes for Qwen4 (Qwen4-MoE and dense Qwen4 are both arch `qwen4exp`;
a dense one has n_expert 0): the weights it merges are split back, a dense model has no experts section.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen4exp_gguf.py'
    BASALT_QWEN4_GGUF_DIR=<dir with moe/moe.gguf, nople/nople.gguf, dense/dense.gguf> ...   # also converts the real tiny GGUFs
    (those come from ~/poc/qwen4/mk_gguf.py: tiny transformers checkpoints through llama.cpp's convert_hf_to_gguf.py at 74e7f4465)"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arch as A  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import TensorInfo  # noqa: E402
from model_file import ModelFile  # noqa: E402

KV = {"qwen4exp.ssm.state_size": 8, "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 4,
      "qwen4exp.hyper_connection.low_rank": 6, "qwen4exp.hyper_connection.count": 4}


class FakeModel:
    def __init__(self, tensors):
        self.where = {t.name: (None, t, Path("a.gguf")) for t in tensors}
        self.files = []


class SplitMergedTest(unittest.TestCase):
    def split(self, tensors):
        model = FakeModel(tensors)
        A.for_architecture("qwen4exp").split_source(model, KV)
        return {n: (t.shape, t.offset, t.type_name) for n, (_, t, _) in model.where.items()}

    def test_each_merged_weight_is_two_views_of_its_rows(self):
        conv, value = 2 * 2 * 8 + 4 * 8, 4 * 8
        got = self.split([
            TensorInfo("blk.0.attn_qkv_gate.weight", [64, conv + value], 8, "Q8_0", 1000),
            TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000),
            TensorInfo("blk.3.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 7000),
            TensorInfo("blk.3.hc_ffn_down_inject.weight", [96, 10], 30, "BF16", 9000),
            TensorInfo("blk.3.attn_q.weight", [64, 16], 8, "Q8_0", 11000)])
        row_q8 = 64 // 32 * 34
        self.assertEqual(got["blk.0.attn_qkv.weight"], ([64, conv], 1000, "Q8_0"))
        self.assertEqual(got["blk.0.attn_gate.weight"], ([64, value], 1000 + conv * row_q8, "Q8_0"))
        self.assertEqual(got["blk.0.ssm_beta.weight"], ([64, 4], 5000, "BF16"))
        self.assertEqual(got["blk.0.ssm_alpha.weight"], ([64, 4], 5000 + 4 * 64 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_down.weight"], ([96, 6], 7000, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_inject.weight"], ([96, 4], 7000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_ffn_inject.weight"], ([96, 4], 9000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.attn_q.weight"], ([64, 16], 11000, "Q8_0"))
        self.assertFalse([n for n in got if "gate.weight" in n and "attn_qkv_gate" in n or "inject" in n and "down_inject" in n])

    def test_a_merged_weight_of_the_wrong_height_is_refused(self):
        with self.assertRaises(S.ConvertError):
            self.split([TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 9], 30, "BF16", 0)])

    def test_flash_nexts_unmerged_tensors_are_untouched(self):
        t = [TensorInfo("blk.0.attn_qkv.weight", [64, 48], 8, "Q8_0", 0), TensorInfo("blk.0.attn_gate.weight", [64, 32], 8, "Q8_0", 99)]
        self.assertEqual(set(self.split(t)), {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"})

    def test_default_name_distinguishes_qwen4_35b_a3b_and_flash_next(self):
        arch = A.for_architecture("qwen4exp")
        self.assertEqual(arch.default_name("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", {}), "Qwen4-35B-A3B UD-IQ4_XS")
        self.assertEqual(arch.default_name("Qwen4-35B-A3B.gguf", {}), "Qwen4-35B-A3B")
        self.assertEqual(arch.default_name("Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf", {}), "Qwen3.8-Flash-Next UD-IQ4_XS")
        self.assertEqual(arch.default_name("moe.gguf", {}), "Qwen3.8-Flash-Next")


class ExternalPleAndNextnMtpTest(unittest.TestCase):
    """Shard 1 alone of a 2-shard split `qwen4exp` GGUF with `--external-ple` and built-in `nextn_predict_layers = 1`."""

    def test_shard1_external_ple_and_builtin_nextn_mtp(self):
        import hc8 as H
        import verify_pack
        from gguf_writer import GGUFWriter

        H_DIM, FF, NE, HC, LR = 64, 64, 2, 4, 32
        D = HC * H_DIM
        TOKENS = ["a", "b", "ab"] + [f"tok{i}" for i in range(29)]
        rng = np.random.default_rng(19)

        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        g.add("general.quantized_by", "Unsloth")
        g.add("split.no", 0, "u32")
        g.add("split.count", 2, "u32")
        g.add("qwen4exp.block_count", 5, "u32")
        g.add("qwen4exp.nextn_predict_layers", 1, "u32")
        g.add("qwen4exp.embedding_length", H_DIM, "u32")
        g.add("qwen4exp.expert_count", NE, "u32")
        g.add("qwen4exp.expert_feed_forward_length", FF, "u32")
        g.add("qwen4exp.expert_shared_feed_forward_length", FF, "u32")
        g.add("qwen4exp.expert_used_count", 2, "u32")
        g.add("qwen4exp.full_attention_interval", 4, "u32")
        g.add("qwen4exp.ssm.state_size", 8, "u32")
        g.add("qwen4exp.ssm.group_count", 2, "u32")
        g.add("qwen4exp.ssm.time_step_rank", 4, "u32")
        g.add("qwen4exp.hyper_connection.count", HC, "u32")
        g.add("qwen4exp.hyper_connection.low_rank", LR, "u32")
        g.add("qwen4exp.attention.recurrent_layers", [True, True, True, False, False])
        g.add("qwen4exp.attention.compress_ratios", [0, 0, 0, 4, 4], "array:i32")
        g.add("qwen4exp.ple.layers", [1], "array:i32")
        g.add("tokenizer.ggml.model", "gpt2")
        g.add("tokenizer.ggml.pre", "qwen4")
        g.add("tokenizer.ggml.tokens", TOKENS)
        g.add("tokenizer.ggml.token_type", [1] * len(TOKENS), "array:i32")
        g.add("tokenizer.ggml.merges", ["a b"])
        g.add("tokenizer.chat_template", "{{ messages[0].content }}")

        def f32(name, shape):
            arr = np.ascontiguousarray((rng.integers(-8, 9, size=shape) / 8.0).astype(np.float32), dtype="<f4")
            g.add_raw(name, list(reversed(shape)), "F32", arr.tobytes())
            return arr
        f32("token_embd.weight", (len(TOKENS), H_DIM))
        f32("output.weight", (len(TOKENS), H_DIM))
        f32("output_hc_norm.weight", (D,))
        f32("output_hc_down.weight", (LR, D))
        f32("output_hc_up.weight", (D, LR))

        conv_ch = 2 * 2 * 8 + 4 * 8
        val_ch = 4 * 8
        for l in range(4):
            p = f"blk.{l}."
            for half in ("attn", "ffn"):
                f32(f"{p}hc_{half}_norm.weight", (D,))
                f32(f"{p}hc_{half}_down_inject.weight", (LR + HC, D))
                f32(f"{p}hc_{half}_up.weight", (D, LR))
            if l < 3:
                f32(f"{p}attn_qkv_gate.weight", (conv_ch + val_ch, H_DIM))
                f32(f"{p}ssm_a", (4,))
                f32(f"{p}ssm_conv1d.weight", (conv_ch, 4))
                f32(f"{p}ssm_dt.bias", (4,))
                f32(f"{p}ssm_beta_alpha.weight", (8, H_DIM))
                f32(f"{p}ssm_norm.weight", (8,))
                f32(f"{p}ssm_out.weight", (H_DIM, val_ch))
            else:
                f32(f"{p}attn_q.weight", (64, H_DIM))
                f32(f"{p}attn_k.weight", (32, H_DIM))
                f32(f"{p}attn_v.weight", (32, H_DIM))
                f32(f"{p}attn_output.weight", (H_DIM, 32))
                f32(f"{p}attn_q_norm.weight", (16,))
                f32(f"{p}attn_k_norm.weight", (16,))
                f32(f"{p}indexer.q_proj.weight", (32, H_DIM))
                f32(f"{p}indexer.k_proj.weight", (16, H_DIM))
                f32(f"{p}indexer.q_norm.weight", (16,))
                f32(f"{p}indexer.k_norm.weight", (16,))
            f32(f"{p}ffn_gate_inp.weight", (NE, H_DIM))
            f32(f"{p}ffn_gate_exps.weight", (NE, FF, H_DIM))
            f32(f"{p}ffn_up_exps.weight", (NE, FF, H_DIM))
            f32(f"{p}ffn_down_exps.weight", (NE, H_DIM, FF))
            f32(f"{p}ffn_gate_inp_shexp.weight", (H_DIM,))
            f32(f"{p}ffn_gate_shexp.weight", (FF, H_DIM))
            f32(f"{p}ffn_up_shexp.weight", (FF, H_DIM))
            f32(f"{p}ffn_down_shexp.weight", (H_DIM, FF))
            if l == 1:
                f32(f"{p}ple_key.weight", (D, H_DIM))
                f32(f"{p}ple_value.weight", (H_DIM, H_DIM))
                f32(f"{p}ple_conv1d.weight", (D, 4))
                f32(f"{p}ple_norm_conv.weight", (D,))
                f32(f"{p}ple_norm_key.weight", (D,))
                f32(f"{p}ple_norm_query.weight", (D,))

        # Layer 4: built-in nextn MTP block
        mp = "blk.4."
        eh_arr = f32(mp + "nextn.eh_proj.weight", (H_DIM, 2 * H_DIM))
        enorm_arr = f32(mp + "nextn.enorm.weight", (H_DIM,))
        hnorm_arr = f32(mp + "nextn.hnorm.weight", (D,))
        f32(mp + "nextn.hc_head_norm.weight", (D,))
        f32(mp + "nextn.hc_head_down.weight", (LR, D))
        f32(mp + "nextn.hc_head_up.weight", (D, LR))
        for half in ("attn", "ffn"):
            f32(f"{mp}hc_{half}_norm.weight", (D,))
            f32(f"{mp}hc_{half}_down_inject.weight", (LR + HC, D))
            f32(f"{mp}hc_{half}_up.weight", (D, LR))
        f32(mp + "attn_q.weight", (64, H_DIM))
        f32(mp + "attn_k.weight", (32, H_DIM))
        f32(mp + "attn_v.weight", (32, H_DIM))
        f32(mp + "attn_output.weight", (H_DIM, 32))
        f32(mp + "attn_q_norm.weight", (16,))
        f32(mp + "attn_k_norm.weight", (16,))
        f32(mp + "indexer.q_proj.weight", (32, H_DIM))
        f32(mp + "indexer.k_proj.weight", (16, H_DIM))
        f32(mp + "indexer.q_norm.weight", (16,))
        f32(mp + "indexer.k_norm.weight", (16,))
        f32(mp + "ffn_gate_inp.weight", (NE, H_DIM))
        gate_exps = f32(mp + "ffn_gate_exps.weight", (NE, FF, H_DIM))
        up_exps = f32(mp + "ffn_up_exps.weight", (NE, FF, H_DIM))
        down_exps = f32(mp + "ffn_down_exps.weight", (NE, H_DIM, FF))
        f32(mp + "ffn_gate_inp_shexp.weight", (H_DIM,))
        f32(mp + "ffn_gate_shexp.weight", (FF, H_DIM))
        f32(mp + "ffn_up_shexp.weight", (FF, H_DIM))
        f32(mp + "ffn_down_shexp.weight", (H_DIM, FF))

        # Shard 2 (not written to disk) would hold the single per_layer_token_embd.weight tensor.
        g.add("split.tensors.count", len(g.tensors) + 1, "u32")

        with tempfile.TemporaryDirectory() as tmp:
            shard1 = g.write(Path(tmp) / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
            out = Path(tmp) / "out.basalt"
            run = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parent / "convert.py"),
                 "--gguf", str(shard1), "--external-ple", "--compat-bf16", "--no-vision",
                 "--workers", "2", "--out", str(out)],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)

            mf = ModelFile(str(out))
            names = set(mf.names())
            self.assertIn("mtp/dense", names)
            self.assertIn("mtp/dense.index", names)
            self.assertIn("mtp/experts", names)
            self.assertNotIn("mtp/experts.layout", names)

            meta = json.loads(mf.read("meta"))
            self.assertEqual(meta["name"], "Qwen4-35B-A3B UD-IQ4_XS")
            self.assertEqual(meta["ple"], {"external": True})
            self.assertNotIn("per_layer_token_embd.weight", meta["tensors"])
            self.assertFalse([k for k in meta["tensors"] if k.startswith("blk.4.")])
            self.assertEqual(meta["gguf_kv"]["qwen4exp.block_count"], 4)
            self.assertNotIn("qwen4exp.nextn_predict_layers", meta["gguf_kv"])
            self.assertEqual(len(meta["gguf_kv"]["qwen4exp.attention.recurrent_layers"]), 4)
            self.assertEqual(len(meta["gguf_kv"]["qwen4exp.attention.compress_ratios"]), 4)
            self.assertEqual(meta["mtp"]["expert_format"], "q2_0")
            self.assertEqual(meta["mtp"]["from"], "gguf blk.4")

            # Check MTP dense index & exact eh_proj split + unshifted GGUF norms
            mtp_idx = {l.split()[0]: l.split() for l in mf.read("mtp/dense.index").decode().splitlines() if l.strip()}
            self.assertEqual(len(mtp_idx), 29)
            mtp_blob = mf.read("mtp/dense")
            for key, want_arr in (("fc_embedding.weight", eh_arr[:, :H_DIM]), ("fc_hidden.weight", eh_arr[:, H_DIM:])):
                _, kind, r, c, off, nb = mtp_idx[key]
                self.assertEqual((kind, int(r), int(c)), ("q8_0", H_DIM, H_DIM))
                self.assertEqual(mtp_blob[int(off):int(off) + int(nb)], S.q8_0(np.ascontiguousarray(want_arr)))
            for key, want_arr in (("pre_fc_norm_embedding.weight", enorm_arr), ("pre_fc_norm_hidden.weight", hnorm_arr)):
                _, kind, r, c, off, nb = mtp_idx[key]
                self.assertEqual(kind, "f32")
                got = np.frombuffer(mtp_blob[int(off):int(off) + int(nb)], dtype="<f4")
                np.testing.assert_array_equal(got, want_arr)

            # Check MTP Q2_0 experts match S.q2_0 + S.mtp_blob bit-for-bit
            exp_sec = mf.read("mtp/experts")
            per_exp = 3 * (H_DIM * FF * 18 // 64)
            self.assertEqual(len(exp_sec), NE * per_exp)
            gu0 = S.q2_0(np.concatenate([gate_exps[0], up_exps[0]])).reshape(2 * FF, H_DIM // 64, 18)
            dn0 = S.q2_0(down_exps[0]).reshape(H_DIM, FF // 64, 18)
            self.assertEqual(exp_sec[:per_exp], S.mtp_blob(gu0, dn0))

            # Check hc8 contains all 8 mtp.* hyper-connection matrices
            hc8_tbl = H.read_table(mf.read("hc8"))
            mtp_hc8 = sorted(k for k in hc8_tbl if k.startswith("mtp."))
            self.assertEqual(len(mtp_hc8), 8)

            # Check verify_pack succeeds end-to-end against shard 1 alone
            self.assertTrue(verify_pack.verify(str(out), str(shard1), workers=1))


class FakeFile:
    def __init__(self, metadata):
        self.metadata = dict(metadata)


class NextnTest(unittest.TestCase):
    """Unsloth's and bartowski's Qwen4 GGUFs carry the next-n draft layer as the last block (block_count 41); the pack leaves it
    out and reads as llama.cpp's own 40-block split of the same model."""
    MD = {**KV, "general.architecture": "qwen4exp", "qwen4exp.block_count": 3, "qwen4exp.nextn_predict_layers": 1,
          "qwen4exp.attention.recurrent_layers": [True, False, True], "qwen4exp.attention.compress_ratios": [0, 4, 0],
          "qwen4exp.ple.layers": [1], "qwen4exp.ple.head_offsets": [0, 7, 14]}

    def tensors(self, last_has_nextn=True):
        t = [TensorInfo(f"blk.{l}.ffn_gate_exps.weight", [64, 16, 4], 8, "Q8_0", 100 * l) for l in range(3)]
        t += [TensorInfo("blk.2.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 500), TensorInfo("output.weight", [64, 8], 8, "Q8_0", 900)]
        if last_has_nextn:
            t.append(TensorInfo("blk.2.nextn.eh_proj.weight", [128, 64], 8, "Q8_0", 700))
        return t

    def model(self, tensors, files=2):
        m = FakeModel(tensors)
        # the first shard holds the model's keys, the others their split keys only
        m.files = [FakeFile(self.MD)] + [FakeFile({"split.no": i}) for i in range(1, files)]
        return m

    def test_the_last_block_leaves_and_the_metadata_reads_without_it(self):
        m = self.model(self.tensors())
        A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertEqual(set(m.where), {"blk.0.ffn_gate_exps.weight", "blk.1.ffn_gate_exps.weight", "output.weight"})
        md = m.files[0].metadata
        self.assertEqual(md["qwen4exp.block_count"], 2)
        self.assertNotIn("qwen4exp.nextn_predict_layers", md)
        self.assertEqual(md["qwen4exp.attention.recurrent_layers"], [True, False])
        self.assertEqual(md["qwen4exp.attention.compress_ratios"], [0, 4])
        # lists that are not per layer keep their length, even one as long as the layer count
        self.assertEqual(md["qwen4exp.ple.layers"], [1])
        self.assertEqual(m.files[1].metadata, {"split.no": 1})

    def test_the_kept_layers_still_split_their_merged_weights(self):
        t = self.tensors() + [TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000)]
        m = self.model(t)
        A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertLessEqual({"blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"}, set(m.where))

    def test_a_gguf_without_nextn_is_untouched(self):
        md = {k: v for k, v in self.MD.items() if k != "qwen4exp.nextn_predict_layers"}
        m = self.model(self.tensors(last_has_nextn=False))
        m.files[0].metadata = dict(md)
        A.for_architecture("qwen4exp").split_source(m, dict(md))
        self.assertIn("blk.2.ffn_gate_exps.weight", m.where)
        self.assertEqual(m.files[0].metadata, md)

    def test_a_last_block_without_nextn_tensors_is_refused(self):
        with self.assertRaises(S.ConvertError):
            A.for_architecture("qwen4exp").split_source(self.model(self.tensors(last_has_nextn=False)), dict(self.MD))

    def test_no_main_layer_left_is_refused(self):
        with self.assertRaises(S.ConvertError):
            A.for_architecture("qwen4exp").split_source(self.model(self.tensors()), {**self.MD, "qwen4exp.nextn_predict_layers": 3})


@unittest.skipUnless(os.environ.get("BASALT_QWEN4_GGUF_DIR"), "set BASALT_QWEN4_GGUF_DIR to convert llama.cpp's tiny Qwen4 GGUFs")
class TinyGgufTest(unittest.TestCase):
    def convert(self, kind):
        d = Path(os.environ["BASALT_QWEN4_GGUF_DIR"]) / kind / f"{kind}.gguf"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "p.basalt"
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--gguf", str(d), "--out",
                                  str(out), "--no-vision"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            index = {line.split()[0] for line in mf.read("dense.index").decode().splitlines() if line and not line.startswith("#")}
            return set(mf.names()), meta, index | set(meta["tensors"])

    def test_moe_with_ple(self):
        names, meta, tensors = self.convert("moe")
        self.assertIn("experts", names)
        self.assertLessEqual({"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight",
                              "blk.3.hc_attn_down.weight", "blk.3.hc_ffn_inject.weight", "per_layer_token_embd.weight"}, tensors)
        self.assertFalse([n for n in tensors if n.endswith(("attn_qkv_gate.weight", "ssm_beta_alpha.weight", "down_inject.weight"))])
        self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.pre"], "qwen4")

    def test_without_ple(self):
        names, meta, tensors = self.convert("nople")
        self.assertNotIn("per_layer_token_embd.weight", tensors)
        self.assertFalse([k for k in meta["gguf_kv"] if k.startswith("qwen4exp.ple.")])

    def test_dense_has_no_experts_section(self):
        names, meta, tensors = self.convert("dense")
        self.assertFalse([n for n in names if n.startswith("experts")])
        self.assertLessEqual({"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.3.ffn_down.weight"}, tensors)
        self.assertEqual(meta["gguf_kv"]["general.architecture"], "qwen4exp")
        self.assertEqual(meta["gguf_kv"]["qwen4exp.feed_forward_length"], 384)


if __name__ == "__main__":
    unittest.main()
