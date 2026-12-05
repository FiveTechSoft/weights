"""Q1d: native PLE row-address parity and selective actual row retrieval."""
import argparse
import json
from pathlib import Path
import re

import requests
import torch
from torch import nn
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

from engine.ple_address import ShardRows, ngram_rows
from lab.probes.qwen4_wsp.first_router import (
    CFG_SHA, INDEX_SHA, MODEL, REVISION, RUNTIME_REVISION, PREFIX,
    DTYPES, RangeReader, read_json, dump,
)

TABLE = PREFIX+"layers.1.ple.ple_embedding.ngram_embedding"
BUFFERS = ("layer_multipliers","ngram_heads_vocab_sizes","ngram_heads_offsets")
PRIOR_SHA = "1aeb9c3d2f3e05d61c74e17e4de258b8cbdc640ed62afb7190652ec6cced3dfd"


class CaptureLookup(nn.Module):
    """Replace only the enormous embedding allocation, not native hash logic."""
    def __init__(self, dtype, width, lookup):
        super().__init__()
        self.weight = torch.empty((0,width),dtype=dtype)
        self.lookup = lookup
        self.ids = None

    def forward(self, ids):
        self.ids = ids.detach().cpu().clone()
        flat = torch.stack([self.lookup(int(i)) for i in ids.flatten().tolist()])
        return flat.reshape(*ids.shape,self.weight.shape[1])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    cfg = read_json("config.json",CFG_SHA,out)["text_config"]
    index = read_json("model.safetensors.index.json",INDEX_SHA,out)["weight_map"]
    source = json.loads((args.prior/"source.json").read_text())
    prior_summary = json.loads((args.prior/"summary.json").read_text())
    if (source["revision"]!=REVISION or source["config_sha256"]!=CFG_SHA
            or source["index_sha256"]!=INDEX_SHA or source["runtime_revision"]!=RUNTIME_REVISION
            or prior_summary["verdict"]!="INVALID_REFERENCE"):
        raise ValueError("unexpected archived route provenance")
    rows = json.loads((args.prior/"routes.json").read_text())
    cohort = [r for r in rows if r["variant"]=="answer" and r["prompt_id"] in
              {"arithmetic-0","arithmetic-1","code-0","code-1","prose-0","prose-1"}]
    if len(cohort)!=6:
        raise ValueError("missing frozen prompts")
    # Use archived token IDs only, not the rejected historical routes.
    config = Qwen4MoeTextConfig(**cfg)
    if (config.ple_layer_ids!=[2] or config.ngram_size!=3
            or config.heads_per_ngram!=8 or cfg["split_ngram_parts"]!=128
            or config.ple_embed_dim!=2048):
        raise ValueError("unexpected native PLE configuration")
    with torch.device("meta"):
        native = Qwen4MoeTextNGramEmbedding(config,config.ple_embed_dim,1,0)
    native.eval()
    expected_total,width = native.ngram_embedding.weight.shape
    if width!=128:
        raise ValueError("unexpected PLE width")
    # The upstream conversion mapping concatenates shard_N along dim 0.
    pattern = re.compile(re.escape(TABLE)+r"\.shard_(\d+)\.weight$")
    shard_names = {}
    for name in index:
        m = pattern.fullmatch(name)
        if m:
            i = int(m[1])
            if i in shard_names:
                raise ValueError("duplicate logical shard")
            shard_names[i] = name
    if set(shard_names)!=set(range(128)):
        raise ValueError("incomplete logical PLE shards")
    DTYPES["I64"] = (torch.int64,8)
    with requests.Session() as session:
        reader = RangeReader(session,index)
        shapes = []
        for i in range(128):
            name = shard_names[i]
            _,_,_,_,_,shape,dtype,_ = reader.info(name)
            if len(shape)!=2 or shape[1]!=width or dtype!=torch.bfloat16:
                raise ValueError("unsupported physical PLE shard layout")
            shapes.append(shape[0])
        mapping = ShardRows(shapes,expected_total=expected_total)
        prefix = TABLE.rsplit(".",1)[0]+"."
        tensors = {key:reader.fetch(prefix+key) for key in BUFFERS}
        for key,t in tensors.items():
            if t.dtype!=torch.int64 or t.shape!=getattr(native,key).shape:
                raise ValueError("hash buffer layout mismatch")
        if (tensors["ngram_heads_vocab_sizes"].tolist()!=native.head_vocab_sizes
                or tensors["ngram_heads_offsets"].tolist()!=native.head_offsets):
            raise ValueError("stored head geometry differs from native config")
        missing,unexpected = native.load_state_dict(tensors,strict=False,assign=True)
        if set(missing)!={"ngram_embedding.weight"} or unexpected:
            raise ValueError("native hash buffers not completely loaded")
        cache,addresses = {},{}
        def lookup(row):
            if row not in cache:
                shard,local = mapping.locate(row)
                if reader.bytes+width*2>1024*1024:
                    raise ValueError("fixed PLE row payload budget exceeded")
                cache[row] = reader.fetch(shard_names[shard],row=local)
                addresses[row] = dict(logical_shard=shard,local_row=local,
                                      source=reader.records[-1])
            return cache[row]
        capture = CaptureLookup(torch.bfloat16,width,lookup)
        native.ngram_embedding = capture
        opts = dict(vocab_size=config.vocab_size,eos=native.eos_token_id,
                    multipliers=tensors["layer_multipliers"].tolist(),
                    head_sizes=tensors["ngram_heads_vocab_sizes"].tolist(),
                    head_offsets=tensors["ngram_heads_offsets"].tolist())
        # Include EOS-reset probe with real archived token IDs, independent
        # of historical route reproducibility.
        cases = [(r["prompt_id"],r["tokens"]) for r in cohort]
        first = cohort[0]["tokens"]
        cases.append(("eos_reset",first[:3]+[native.eos_token_id]+first[:3]))
        results = []
        for label,seq in cases:
            ids = torch.tensor([seq],dtype=torch.long)
            actual = native(ids,cache=None)
            expected_ids = torch.tensor([ngram_rows(seq,**opts)],dtype=torch.long)
            address_exact = torch.equal(capture.ids,expected_ids)
            expected = torch.stack([lookup(int(i)) for i in expected_ids.flatten().tolist()])
            expected = expected.reshape(1,len(seq),-1)
            value_exact = torch.equal(actual,expected)
            results.append(dict(id=label,tokens=seq,rows=expected_ids[0].tolist(),
                                address_exact=address_exact,value_exact=value_exact))
            print("Q4_PLE",label,len(seq),address_exact,value_exact,flush=True)
        dump(out/"addresses.json",addresses)
        dump(out/"cases.json",results)
        total_bytes = reader.bytes
    report = dict(verdict="PLE_ROWS_VERIFIED",model=MODEL,revision=REVISION,
                  runtime_revision=RUNTIME_REVISION,logical_shards=128,global_rows=expected_total,
                  row_width=width,table_bytes=expected_total*width*2,
                  unique_rows=len(cache),tensor_payload_bytes=total_bytes,
                  gates=dict(all_cases=len(results)==7,
                             native_address_parity=all(r["address_exact"] for r in results),
                             native_value_parity=all(r["value_exact"] for r in results),
                             bounded_payload=total_bytes<=1024*1024),
                  checkpoint_hash_buffers={k:t.tolist() for k,t in tensors.items()},
                  full_table_loaded=False,weights_modified=False,
                  behavior_certified=False,
                  prior_artifact_id=15928207462,prior_artifact_expected_zip_sha256=PRIOR_SHA,
                  provenance_note="Archived Q1c token IDs only; route reproducibility veto remains.")
    if not all(report["gates"].values()):
        report["verdict"]="NOT_SUPPORTED"
    dump(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return 0 if all(report["gates"].values()) else 1


if __name__=="__main__":
    raise SystemExit(main())
