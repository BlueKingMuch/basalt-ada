"""External Engram conversion contract; synthetic files only, no GPU/network."""
import gc
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).parent),str(Path(__file__).parent.parent)]
import convert
from deepseek_external import prepare, table_descriptor
from model_sections import SourceModel, ConvertError
from gguf_writer import GGUFWriter, TYPE_IDS
from model_file import ModelFile

class ExternalTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.orig=convert.export_tokenizer
        def tokenizer(first,out):
            d=Path(out)/"tokenizer";d.mkdir(parents=True,exist_ok=True)
            (d/"tokenizer.json").write_text("{}")
            return list(d.iterdir())
        convert.export_tokenizer=tokenizer
        TYPE_IDS.update(I32=26,I64=27)
        g=GGUFWriter(); P="deepseek41."
        for k,v in {"general.architecture":"deepseek41", "general.name":"fixture", "tokenizer.ggml.tokens":["a","b","c","d"]}.items():g.add(k,v)
        for k,v in {"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":2,
                    "hyper_connection.count":4,"engram_max_ngram_size":2,"engram_n_heads":1,
                    "engram_compressed_vocab_size":4,"engram_pad_token_id":2}.items():g.add(P+k,v,"u32")
        g.add(P+"engram.layer_ids",[0,1],"array:u32"); g.add(P+"engram.num_embeddings",[5,7],"array:u64")
        for name,data,ty in [("token_map",[0,1,2,3],"I32"),("primes",[5,7],"I64"),
                             ("offsets",[0,0],"I64"),("multipliers",[3,7,11,17],"I64")]:
            g.add_raw("engram_"+name+".weight",[len(data)],ty,np.array(data,dtype="<i4" if ty=="I32" else "<i8").tobytes())
        self.experts={}
        for l,n in enumerate([5,7]):
            prefix=f"layers.{l}.engram.embed."
            head={prefix+"scale":{"dtype":"F8_E8M0","shape":[n,8],"data_offsets":[0,n*8]},
                  prefix+"weight":{"dtype":"F8_E4M3","shape":[n,256],"data_offsets":[n*8+48,n*264+48]}}
            header=json.dumps(head).encode();path=self.root/f"engram-layers.{l}"/f"engram-L{l}.safetensors"
            path.parent.mkdir();path.write_bytes(struct.pack("<Q",len(header))+header+bytes(n*264+48))
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight",np.zeros((256,4),np.float32))
            for role in ["gate","up","down"]:
                name=f"blk.{l}.ffn_{role}_exps.weight";raw=bytes([l+1])*66*2*4
                self.experts[name]=raw;g.add_raw(name,[256,2,4],"IQ2_XXS",raw)
            for suffix,bits in [("q",0x3fc0),("k",0x4000)]:
                g.add_raw(f"blk.{l}.engram_{suffix}.weight",[256,4],"BF16",np.full(1024,bits,dtype="<u2").tobytes())
            g.add_raw(f"blk.{l}.engram_wkv.weight",[256,4],"Q5_K",bytes(176*4))
            g.add_raw(f"blk.{l}.attn_output_a.weight",[256,2,2],"Q5_K",bytes(176*4))
        self.gguf=g.write(self.root/"input.gguf")
    def tearDown(self):
        convert.export_tokenizer=self.orig;gc.collect();self.tmp.cleanup()
    def args(self):
        return type("A",(),dict(gguf=[str(self.gguf)],out=str(self.root/"out.basalt"),
            external_engram_fp8=str(self.root),mmproj=None,mtp_source=None,mtp_dense=None,draft_vocab=None,
            profile=None,profile_from=None,hc8=None,name="fixture",compat_bf16=False,no_vision=True,
            force=False,sections_from=None))()
    def test_roundtrip(self):
        convert.convert(self.args());m=ModelFile(self.root/"out.basalt");meta=json.loads(m.read("meta"))
        self.assertNotIn("engram",m.names());self.assertEqual(meta["engram"]["rows"],12)
        self.assertEqual(meta["engram"]["ple.head_offsets"],[0,5])
        self.assertEqual(meta["engram"]["type_id"],1001)
        self.assertEqual(meta["gguf_kv"]["deepseek41.engram.token_map"],[0,1,2,3])
        blob=m.read("gguf");ts=meta["tensors"]
        for l in range(2):
            t=ts[f"blk.{l}.engram_gate.weight"]
            values=np.frombuffer(blob[t["offset"]:t["offset"]+t["bytes"]],dtype="<f4")
            np.testing.assert_array_equal(values,np.full(1024,3,np.float32))
            self.assertEqual(ts[f"blk.{l}.attn_output_a.weight"]["shape"],[256,4])
            self.assertIn(f"blk.{l}.engram_kv.weight",ts)
        exp=m.read("experts");offset=0
        for l in range(2):
            for e in range(4):
                want=b"".join(self.experts[f"blk.{l}.ffn_{r}_exps.weight"][e*132:(e+1)*132] for r in ["gate","up","down"])
                self.assertEqual(exp[offset:offset+len(want)],want);offset+=len(want)
        for name in m.names():self.assertTrue(m.verify(name))
    def test_bad_header(self):
        path=self.root/"engram-layers.1"/"engram-L1.safetensors"
        with self.assertRaises(ConvertError):table_descriptor(path,1,8)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ConvertError):table_descriptor(path,1,7)

if __name__=="__main__":unittest.main()

