"""Persistent prefix K/V oracle interface, not a native weight patch."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import gc
import statistics

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from engine.repair_patch import model_id
from lab.probes.nullspace_k2w import c2w_multislot as m
from lab.probes.nullspace_k2w import c2w_prefix_factor as f
from lab.probes.nullspace_k2w import c2w_kv_factor as k

FRESH = {
    "capital": ("For {subj}, the capital city is", "The national capital of {subj} is"),
    "language": ("The predominant language in {subj} is", "Residents of {subj} mainly speak"),
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def setup():
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(m.SEED)
    torch.use_deterministic_algorithms(True)
    root=Path(snapshot_download(m.MODEL,revision=m.REVISION,
                  allow_patterns=["*.safetensors","*.json","*.txt"]))
    if model_id(root)!=m.SOURCE:
        raise ValueError("source fingerprint")
    tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
    if model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24:
        raise ValueError("recipient configuration")
    model.requires_grad_(False)
    return root,tok,model


@torch.no_grad()
def capture_prefix(model,ids):
    seen,handles={},[]
    def hook(key):
        def collect(_mod,_args,out):
            if key in seen or out.ndim!=3 or out.shape[:2]!=(1,len(ids)):
                raise RuntimeError("unexpected projection")
            seen[key]=out[0].detach().cpu().contiguous().clone()
            if not torch.isfinite(seen[key]).all():
                raise RuntimeError("nonfinite prefix")
        return collect
    try:
        for l in k.LAYERS:
            for name in k.PROJECTIONS:
                handles.append(getattr(model.model.layers[l].self_attn,name+"_proj").register_forward_hook(hook((l,name))))
        x=torch.tensor([ids],dtype=torch.long)
        model(input_ids=x,position_ids=torch.arange(len(ids)).unsqueeze(0),
              attention_mask=torch.ones_like(x),use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if set(seen)!={(l,n) for l in k.LAYERS for n in k.PROJECTIONS}:
        raise RuntimeError("missing prefix projections")
    return seen


def key(w,fact,l,name):
    return f"{w}.{fact}.{l}.{name}"


def extended_rows(tok):
    rows,_=m.fixture(tok)
    facts={x["id"]:x for x in m.k.FACTS}
    original={r["fact"]:r for r in rows if r["family"]=="fit"}
    for fid,info in facts.items():
        template=original[fid]
        p,_=k.aligned(template)
        prefixes={w:ids[:p] for w,ids in template["teachers"].items()}
        for j,t in enumerate(FRESH[info["rel"]]):
            text=t.format(subj=info["subj"])
            ids=tok.encode(text,add_special_tokens=False)
            teachers={}
            for w,prefix in prefixes.items():
                # Decode the entire original teacher prefix, retaining its exact boundary.
                prefix_text=tok.decode(prefix,clean_up_tokenization_spaces=False)
                full=tok.encode(prefix_text+text,add_special_tokens=False)
                if full!=prefix+ids:
                    raise ValueError("fresh prefix boundary")
                teachers[w]=full
            for w in ("A","B"):
                token=template["labels"][w]
                answer=tok.decode([token],clean_up_tokenization_spaces=False)
                if tok.encode(text+answer,add_special_tokens=False)!=ids+[token]:
                    raise ValueError("fresh label boundary")
            rows.append(dict(id=f"{fid}-fresh-{j}",fact=fid,family="fresh",
                             text=text,ids=ids,teachers=teachers,labels=template["labels"]))
    if len(rows)!=80 or len({tuple(r["ids"]) for r in rows})!=80:
        raise ValueError("cohort overlap")
    return rows


def memory_for(tensors,w,fact,p,model):
    result={}
    for l in k.LAYERS:
        for n in k.PROJECTIONS:
            t=tensors[key(w,fact,l,n)]
            dim=getattr(model.model.layers[l].self_attn,n+"_proj").out_features
            if t.shape!=(p,dim) or t.dtype!=torch.float32 or not torch.isfinite(t).all():
                raise ValueError("invalid stored K/V tensor")
            result[l,n]=t
    return result


@torch.no_grad()
def cold(out):
    root,_,model=setup()
    b=read(out/"binding.json")
    state=m.digest(model)
    if state!=b["state_sha256"] or b["source_sha256"]!=m.SOURCE:
        raise ValueError("cold source mismatch")
    for n,h in b["files"].items():
        if sha(out/n)!=h:
            raise ValueError("cold input digest")
    tensors=load_file(str(out/"memory.safetensors"),device="cpu")
    lengths=b["prefix_lengths"]
    expected={key(w,fid,l,n) for w in m.WORLDS for fid in lengths for l in k.LAYERS for n in k.PROJECTIONS}
    if set(tensors)!=expected:
        raise ValueError("invalid memory keys")
    caches={(w,fid):memory_for(tensors,w,fid,p,model) for w in m.WORLDS for fid,p in lengths.items()}
    queries=read(out/"queries.json")
    if len(queries)!=80 or len({tuple(q["ids"]) for q in queries})!=80:
        raise ValueError("cold query count")
    if any(set(q)!={"id","fact","ids"} for q in queries):
        raise ValueError("label-free cold schema")
    logits=np.lib.format.open_memmap(out/"logits.npy",mode="w+",dtype=np.float32,
                     shape=(len(queries),2,4,model.config.vocab_size))
    for i,q in enumerate(queries):
        fid=q["fact"]
        p=lengths[fid]
        ids=q["ids"]
        carrier=[b["carrier_id"]]*p+ids
        base,_=f.forward(model,ids)
        _,hb=f.forward(model,ids,offset=p)
        outputs={w:k.replay(model,carrier,p,hb,donor=caches[w,fid])[0] for w in m.WORLDS}
        for j,(w,other) in enumerate((("A","B"),("B","A"))):
            for a,z in enumerate((base,outputs[w],outputs["neutral"],outputs[other])):
                logits[i,j,a]=z.numpy()
    logits.flush()
    del logits
    if m.digest(model)!=state or model_id(root)!=m.SOURCE or any(sha(out/n)!=h for n,h in b["files"].items()):
        raise RuntimeError("cold input changed")
    m.write(out/"cold_proof.json",dict(rows=len(queries)*2,logits_sha256=sha(out/"logits.npy"),
                                      source_unchanged=True,state_sha256=state))
    print("C2W_KV_PERSIST_COLD",len(queries)*2,flush=True)


def summarize(rows,arms):
    result={}
    for name,recs in arms.items():
        result[name]={}
        for family in ("fit","unseen","fresh"):
            ids=[r["id"] for r in rows if r["family"]==family]
            result[name][family]=dict(hits=sum(recs[i]["correct"] for i in ids),total=len(ids),
              median_rank=statistics.median(recs[i]["rank"] for i in ids),
              median_margin_delta=statistics.median(recs[i]["margin"]-arms["base"][i]["margin"] for i in ids))
    return result


@torch.no_grad()
def run(out):
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="INCONCLUSIVE",protocol="c2w-kv-persist-v1",source_sha256=m.SOURCE,
        revision=m.REVISION,gradient_steps=0,weights_written=False,oracle_entity_identity=True,
        architecture_extension=True,sealed_confirmation=False)
    def save(phase):
        report["phase"]=phase
        m.write(out/"report.json",report)
    try:
        save("capture")
        root,tok,model=setup()
        state=m.digest(model)
        rows=extended_rows(tok)
        cold_dir=out/"cold"
        cold_dir.mkdir()
        carrier=tok.encode(".",add_special_tokens=False)
        if len(carrier)!=1:
            raise ValueError("carrier token")
        tensors,lengths,prefixes={},{},{}
        for r in rows:
            fid=r["fact"]
            p,_=k.aligned(r)
            pref={w:ids[:p] for w,ids in r["teachers"].items()}
            if fid in lengths:
                if p!=lengths[fid] or pref!=prefixes[fid]:
                    raise ValueError("prefix varies by query")
                continue
            if r["family"]!="fit" or carrier[0] in r["labels"].values():
                raise ValueError("invalid capture provenance")
            lengths[fid]=p
            prefixes[fid]=pref
            for w,ids in pref.items():
                for (l,n),t in capture_prefix(model,ids).items():
                    tensors[key(w,fid,l,n)]=t
        if len(lengths)!=10 or len(tensors)!=900:
            raise ValueError("memory denominator")
        file=cold_dir/"memory.safetensors"
        save_file(tensors,str(file))
        m.write(cold_dir/"queries.json",[{a:r[a] for a in ("id","fact","ids")} for r in rows])
        binding=dict(source_sha256=m.SOURCE,state_sha256=state,carrier_id=carrier[0],prefix_lengths=lengths,
                     files={n:sha(cold_dir/n) for n in ("memory.safetensors","queries.json")})
        m.write(cold_dir/"binding.json",binding)
        binding_sha=sha(cold_dir/"binding.json")
        report.update(memory_bytes=file.stat().st_size,memory_sha256=sha(file),
            parameters=sum(t.numel() for t in tensors.values()),tensors=len(tensors),prefix_captures=30)
        if m.digest(model)!=state or model_id(root)!=m.SOURCE:
            raise RuntimeError("capture changed source")
        del model,tensors
        gc.collect()
        save("cold")
        subprocess.run([sys.executable,"-m","lab.probes.nullspace_k2w.c2w_kv_persist","--cold",str(cold_dir)],check=True)
        proof=read(cold_dir/"cold_proof.json")
        if (proof["rows"]!=160 or proof["state_sha256"]!=state or not proof["source_unchanged"]
                or proof["logits_sha256"]!=sha(cold_dir/"logits.npy")
                or sha(cold_dir/"binding.json")!=binding_sha):
            raise ValueError("cold proof")
        save("reference")
        root,_,model=setup()
        if m.digest(model)!=state:
            raise ValueError("reference state mismatch")
        logits=np.load(cold_dir/"logits.npy",mmap_mode="r",allow_pickle=False)
        if logits.shape!=(80,2,4,model.config.vocab_size) or logits.dtype!=np.float32:
            raise ValueError("cold logits shape")
        arms,checks={},{}
        for i,r in enumerate(rows):
            rid=r["id"]
            p=lengths[r["fact"]]
            _,hb=f.forward(model,r["ids"],offset=p)
            neutral,_=f.forward(model,r["teachers"]["neutral"],suffix=hb,prefix=p)
            for j,w in enumerate(("A","B")):
                direct,_=f.forward(model,r["teachers"][w],suffix=hb,prefix=p)
                scores={a:torch.from_numpy(logits[i,j,x].copy()) for x,a in enumerate(("base","stored","neutral","wrong"))}
                if not all(torch.isfinite(z).all() for z in scores.values()):
                    raise ValueError("nonfinite cold logits")
                checks.setdefault(w,{})[rid]=dict(full=f.parity(direct,scores["stored"]),
                                                 neutral=f.parity(neutral,scores["neutral"]))
                scores["reference"]=direct
                for a,z in scores.items():
                    arms.setdefault(w,{}).setdefault(a,{})[rid]=m.score(z,r["labels"][w])
        metrics={w:summarize(rows,a) for w,a in arms.items()}
        gates={}
        for w,q in metrics.items():
            for family in ("unseen","fresh"):
                s=q["stored"][family]
                tag=w+"_"+family+"_"
                gates[tag+"minimum"]=s["hits"]>=12
                gates[tag+"neutral"]=s["hits"]-q["neutral"][family]["hits"]>=10
                gates[tag+"wrong"]=s["hits"]-q["wrong"][family]["hits"]>=10
                gates[tag+"margin"]=s["median_margin_delta"]>0
        comparisons=[v for d in checks.values() for r in d.values() for v in r.values()]
        parity_ok=len(comparisons)==320 and all(v["passed"] for v in comparisons)
        if m.digest(model)!=state or model_id(root)!=m.SOURCE or any(sha(cold_dir/n)!=h for n,h in binding["files"].items()):
            raise RuntimeError("source changed")
        m.write(out/"manifest.json",rows)
        m.write(out/"oracle.json",arms)
        m.write(out/"parity.json",checks)
        del logits
        (cold_dir/"logits.npy").unlink()
        status=("KV_PERSIST_SUPPORTED" if all(gates.values()) else "KV_PERSIST_BEHAVIOR_NOT_SUPPORTED") if parity_ok else "KV_PERSIST_PARITY_FAILED"
        report.update(status=status,metrics=metrics,gates=gates,parity_pass=parity_ok,
                      parity_rows=len(comparisons),parity_max_abs=max(v["max_abs"] for v in comparisons),
                      source_unchanged=True,model_state_sha256=state)
        save("complete")
        print("C2W_KV_PERSIST_RESULT",status,metrics,gates,report["parity_max_abs"],flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    p.add_argument("--cold",type=Path)
    a=p.parse_args()
    if a.cold:
        cold(a.cold)
    elif a.out:
        run(a.out.resolve())
    else:
        p.error("provide --out or --cold")
