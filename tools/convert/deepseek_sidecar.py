"""Normalize a local DeepSeek sidecar for Basalt. No main weights are rewritten."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile
from gguf_writer import GGUFWriter
from model_sections import _dequantize, bf16_bytes


def write_stream(path, metadata, records):
    writer = GGUFWriter()
    writer.add('general.alignment', 32, 'u32')
    for key, value in metadata.items():
        writer.add(key, value)
    header = bytearray(struct.pack('<IIQQ', 0x46554747, 3, len(records), len(writer.metadata)))
    for key, (ty, value) in writer.metadata.items():
        header += writer._kv_bytes(key, ty, value)
    offset = 0
    for name, shape, ty, data in records:
        encoded = name.encode()
        header += struct.pack('<Q', len(encoded)) + encoded + struct.pack('<I', len(shape))
        header += struct.pack('<' + 'Q' * len(shape), *shape) + struct.pack('<IQ', ty, offset)
        offset = (offset + data.nbytes + 31) // 32 * 32
    header += b'\0' * (-len(header) % 32)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as output:
        output.write(header)
        for _, _, _, data in records:
            data.tofile(output)
            output.write(b'\0' * (-data.nbytes % 32))
    temp.replace(path)


def convert(source, config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    gguf = GGUFFile(source)
    tensors = {t.name: t for t in gguf.tensors}
    cfg = json.loads(config.read_text(encoding='utf-8'))
    text = cfg['text_config']
    records, audit, used = [], [], set()

    def take(old, new, target=None, rows=None):
        t = tensors[old]
        used.add(old)
        data = np.memmap(source, mode='r', dtype=np.uint8, offset=gguf.data_start+t.offset, shape=(t.expected_bytes(),))
        shape = t.shape.copy()
        if rows:
            width = t.expected_bytes() // shape[1]
            first, count = rows
            data = data[first*width:(first+count)*width]
            shape[1] = count
        source_hash = hashlib.sha256(data).hexdigest()
        ty = t.type_id
        error = 0.0
        if target is not None and ty != target:
            values = _dequantize(data, t.type_name)
            if not np.isfinite(values).all():
                raise ValueError(f'{old}: nonfinite weights')
            if target == 0:
                data = values.astype('<f4').view(np.uint8)
            elif target == 30:
                data = np.frombuffer(bf16_bytes(data, t.type_name), np.uint8)
                got = (data.view('<u2').astype(np.uint32) << 16).view(np.float32)
                error = float(np.linalg.norm(got.astype(np.float64)-values) / max(np.linalg.norm(values.astype(np.float64)), 1e-30))
            else:
                raise ValueError(target)
            ty = target
        records.append((new, shape, ty, data))
        audit.append({'source':old,'tensor':new,'shape':shape,'source_type':t.type_name,'type':ty,
                      'bytes':data.nbytes,'source_sha256':source_hash,'output_sha256':hashlib.sha256(data).hexdigest(),
                      'relative_rms':error,'rows':rows})

    mapping = {
        'attn.wq_a.weight':'attn_q_a.weight', 'attn.wq_b.weight':'attn_q_b.weight',
        'attn.wkv.weight':'attn_kv.weight', 'attn.wo_a.weight':'attn_output_a.weight',
        'attn.wo_b.weight':'attn_output_b.weight', 'attn.q_norm.weight':'attn_q_a_norm.weight',
        'attn.kv_norm.weight':'attn_kv_a_norm.weight', 'attn.attn_sink':'attn_sinks.weight',
        'attn_norm.weight':'attn_norm.weight', 'ffn_norm.weight':'ffn_norm.weight',
        'ffn.shared_experts.w1.weight':'ffn_gate_shexp.weight',
        'ffn.shared_experts.w3.weight':'ffn_up_shexp.weight',
        'ffn.shared_experts.w2.weight':'ffn_down_shexp.weight',
        'ffn.experts.w1.weight':'ffn_gate_exps.weight',
        'ffn.experts.w3.weight':'ffn_up_exps.weight',
        'ffn.experts.w2.weight':'ffn_down_exps.weight',
        'ffn.gate.weight':'ffn_gate_inp.weight', 'ffn.gate.bias':'exp_probs_b.bias',
        'ffn.gate.bias_vl':'exp_probs_b_vl.bias',
    }
    for key in ('hc_attn_fn','hc_attn_scale','hc_attn_base','hc_ffn_fn','hc_ffn_scale','hc_ffn_base'):
        mapping[key] = key + '.weight'
    for layer in range(3):
        for old, new in mapping.items():
            take(f'mtp.{layer}.{old}', f'blk.{layer}.{new}', 0 if old=='ffn.gate.weight' else None)
    for old,new,target in [('mtp.0.main_proj.weight','fc.weight',None),
                           ('mtp.0.main_norm.weight','enc.output_norm.weight',0),
                           ('mtp.2.norm.weight','output_norm.weight',0),
                           ('mtp.2.confidence_head.proj.weight','conf_proj.weight',0),
                           ('mtp.2.markov_head.embed.weight','markov_w1.weight',30),
                           ('mtp.2.markov_head.head.weight','markov_w2.weight',30)]:
        take(old,new,target)
    draft = directory/'dspark-local-q2_k.gguf'
    write_stream(draft, {'general.architecture':'dflash','general.name':'DeepSeek local Q2_K DSpark',
                         'dflash.block_count':3,'dflash.embedding_length':5120,'dflash.expert_count':128,
                         'dflash.expert_used_count':3,'dflash.block_size':text['dspark_block_size'],
                         'dflash.hyper_connection.single_pass':True,'dflash.target_layers':text['dspark_target_layer_ids'],
                         'tokenizer.ggml.mask_token_id':text['dspark_noise_token_id']}, records)
    records=[]
    vcfg=cfg['vision_config']
    for old,new,target in [('vision.patch_embed.proj.weight','v.patch_embd.weight',0),
                           ('vision.patch_embed.proj.bias','v.patch_embd.bias',0),
                           ('vision.norm.weight','v.post_ln.weight',0),
                           ('aligner.w1.weight','mm.1.weight',30),('aligner.w1.bias','mm.1.bias',0),
                           ('aligner.w2.weight','mm.2.weight',30),('aligner.w2.bias','mm.2.bias',0),
                           ('image_start','v.token_embd.img_start',0),('image_end','v.token_embd.img_end',0),
                           ('image_newline','v.image_newline',0)]:
        take(old,new,target)
    for layer in range(vcfg['num_hidden_layers']):
        p,q=f'vision.blocks.{layer}.',f'v.blk.{layer}.'
        for old,new,target in [('norm1.weight','ln1.weight',0),('norm2.weight','ln2.weight',0),
                               ('attn.wqkv.weight','attn_qkv.weight',30),('attn.wqkv.bias','attn_qkv.bias',0),
                               ('attn.wo.weight','attn_out.weight',30),('attn.wo.bias','attn_out.bias',0),
                               ('mlp.w2.weight','ffn_down.weight',30)]:
            take(p+old,q+new,target)
        take(p+'mlp.w1.weight',q+'ffn_gate.weight',30,(0,2816))
        take(p+'mlp.w1.weight',q+'ffn_up.weight',30,(2816,2816))
    vision=directory/'vision-local-bf16.gguf'
    write_stream(vision, {'general.architecture':'clip','clip.projector_type':'deepseek41v',
                         'clip.vision.image_size':560,'clip.vision.patch_size':14,
                         'clip.vision.embedding_length':1024,'clip.vision.feed_forward_length':2816,
                         'clip.vision.block_count':32,'clip.vision.attention.head_count':16,
                         'clip.vision.spatial_merge_size':3,'clip.vision.image_min_pixels':vcfg['min_pixels'],
                         'clip.vision.projection_dim':5120,'clip.vision.attention.layer_norm_epsilon':1e-6,
                         'clip.vision.image_mean':[.5,.5,.5],'clip.vision.image_std':[.5,.5,.5]}, records)
    missing=set(tensors)-used
    if missing:
        raise ValueError(f'unmapped tensors: {sorted(missing)}')
    manifest={'source':str(source),'config':cfg,'tensors':audit,'artifacts':{}}
    for path in (draft,vision):
        out=GGUFFile(path)
        lookup={t.name:t for t in out.tensors}
        with path.open('rb') as f:
            for row in audit:
                if row['tensor'] not in lookup: continue
                t=lookup[row['tensor']]
                f.seek(out.data_start+t.offset)
                if hashlib.sha256(f.read(t.expected_bytes())).hexdigest()!=row['output_sha256']:
                    raise ValueError(f'roundtrip mismatch: {t.name}')
        manifest['artifacts'][str(path)]={'bytes':path.stat().st_size,'tensors':len(out.tensors)}
    (directory/'conversion-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest['artifacts'],indent=2))
    print('All source tensors mapped; all output tensors verified byte-for-byte after writing.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--sidecar',type=Path,required=True)
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    convert(a.sidecar,a.config,a.out)
