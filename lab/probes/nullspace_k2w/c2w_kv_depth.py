"""Full-depth stored prefix K/V upper bound, not native weight surgery."""
import argparse
import gc
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from engine.repair_patch import model_id
from lab.probes.nullspace_k2w import c2w_multislot as m
from lab.probes.nullspace_k2w import c2w_prefix_factor as f
from lab.probes.nullspace_k2w import c2w_kv_factor as k
from lab.probes.nullspace_k2w import c2w_kv_persist as p

LAYERS = tuple(range(24))
KEYS = {(l,n) for l in LAYERS for n in k.PROJECTIONS}
COLD_ARMS = ("base","full","neutral","wrong","early","late")


@torch.no_grad()
def forward(model,ids,prefix=0,donor=None,capture=False):
    if donor is not None and (set(donor)!=KEYS or not 0<prefix<len(ids)):
        raise ValueError("invalid donor or prefix")
    seen,handles={},[]
    def hook(key):
        def visit(_module,_args,out):
            if key in seen or out.ndim!=3 or out.shape[:2]!=(1,len(ids)):
                raise ValueError("projection visit or shape")
            seen[key]=out[0,:prefix].detach().clone() if capture else None
            if capture and not torch.isfinite(seen[key]).all():
                raise ValueError("nonfinite capture")
            if donor is not None:
                v=k.replacement(out,donor[key],prefix)
                if not torch.equal(v[0,:prefix],donor[key]) or not torch.equal(v[0,prefix:],out[0,prefix:]):
                    raise RuntimeError("projection substitution mismatch")
                return v
        return visit
    try:
        if capture or donor is not None:
            for l,n in sorted(KEYS):
                handles.append(getattr(model.model.layers[l].self_attn,n+"_proj").register_forward_hook(hook((l,n))))
        x=torch.tensor([ids],dtype=torch.long)
        z=model(input_ids=x,attention_mask=torch.ones_like(x),position_ids=torch.arange(len(ids)).unsqueeze(0),
                use_cache=False).logits[0,-1].float()
    finally:
        for h in handles:
            h.remove()
    if (capture or donor is not None) and set(seen)!=KEYS:
        raise RuntimeError("missing projection visit")
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite logits")
    return z.clone(),seen


def mix(donor,neutral,early):
    if set(donor)!=KEYS or set(neutral)!=KEYS:
        raise ValueError("incomplete projection bank")
    return {key: donor[key] if (key[0]<=8)==early else neutral[key] for key in KEYS}


def self_test():
    d={key:torch.ones(2,3) for key in KEYS}
    n={key:torch.zeros(2,3) for key in KEYS}
    a,b=mix(d,n,True),mix(d,n,False)
    assert sum(bool(t.any()) for t in a.values())==18
    assert sum(bool(t.any()) for t in b.values())==30
    assert all(torch.equal(a[key]+b[key],d[key]) for key in KEYS)
    print("C2W_KV_DEPTH_SELF_TEST PASS")


@torch.no_grad()
def cold(out):
    root,_,model=p.setup()
    b=p.read(out/"binding.json")
    state=m.digest(model)
    if state!=b["state_sha256"] or b["source_sha256"]!=m.SOURCE:
        raise ValueError("cold source mismatch")
    if any(p.sha(out/n)!=h for n,h in b["files"].items()):
        raise ValueError("cold digest mismatch")
    tensors=load_file(str(out/"memory.safetensors"),device="cpu")
    lengths=b["prefix_lengths"]
    expected={p.key(w,fid,l,n) for w in m.WORLDS for fid in lengths for l,n in KEYS}
    if set(tensors)!=expected:
        raise ValueError("invalid bank keys")
    caches={}
    for w in m.WORLDS:
        for fid,length in lengths.items():
            cache={}
            for l,n in KEYS:
                t=tensors[p.key(w,fid,l,n)]
                dim=getattr(model.model.layers[l].self_attn,n+"_proj").out_features
                if t.shape!=(length,dim) or t.dtype!=torch.float32 or not torch.isfinite(t).all():
                    raise ValueError("invalid bank tensor")
                cache[l,n]=t
            caches[w,fid]=cache
    queries=p.read(out/"queries.json")
    if len(queries)!=80 or len({tuple(q["ids"]) for q in queries})!=80 or any(set(q)!={"id","fact","ids"} for q in queries):
        raise ValueError("invalid unlabeled queries")
    logits=np.lib.format.open_memmap(out/"logits.npy",mode="w+",dtype=np.float32,
                  shape=(80,2,len(COLD_ARMS),model.config.vocab_size))
    for i,q in enumerate(queries):
        fid=q["fact"]
        length=lengths[fid]
        ids=q["ids"]
        carrier=[b["carrier_id"]]*length+ids
        base,_=forward(model,ids)
        neutral=caches["neutral",fid]
        common={w:forward(model,carrier,length,caches[w,fid])[0] for w in m.WORLDS}
        for j,(w,other) in enumerate((("A","B"),("B","A"))):
            d=caches[w,fid]
            early,_=forward(model,carrier,length,mix(d,neutral,True))
            late,_=forward(model,carrier,length,mix(d,neutral,False))
            for a,z in enumerate((base,common[w],common["neutral"],common[other],early,late)):
                logits[i,j,a]=z.numpy()
    logits.flush()
    del logits
    if m.digest(model)!=state or model_id(root)!=m.SOURCE or any(p.sha(out/n)!=h for n,h in b["files"].items()):
        raise RuntimeError("cold source changed")
    m.write(out/"cold_proof.json",dict(rows=160,logits_sha256=p.sha(out/"logits.npy"),
                                     source_unchanged=True,state_sha256=state))


@torch.no_grad()
def run(out):
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="c2w-kv-depth-v1",status="INCONCLUSIVE",source_sha256=m.SOURCE,
        revision=m.REVISION,layers=list(LAYERS),gradient_steps=0,weights_written=False,
        oracle_entity_identity=True,architecture_extension=True,sealed_confirmation=False)
    def save(phase):
        report["phase"]=phase
        m.write(out/"report.json",report)
    try:
        save("capture")
        root,tok,model=p.setup()
        state=m.digest(model)
        rows=p.extended_rows(tok)
        cold_dir=out/"cold"
        cold_dir.mkdir()
        carrier=tok.encode(".",add_special_tokens=False)
        if len(carrier)!=1:
            raise ValueError("carrier token")
        tensors,lengths,prefixes={},{},{}
        for r in rows:
            fid=r["fact"]
            length,_=k.aligned(r)
            pref={w:ids[:length] for w,ids in r["teachers"].items()}
            if fid in lengths:
                if length!=lengths[fid] or pref!=prefixes[fid]:
                    raise ValueError("query-dependent prefix")
                continue
            if r["family"]!="fit" or carrier[0] in r["labels"].values():
                raise ValueError("invalid capture provenance")
            lengths[fid]=length
            prefixes[fid]=pref
            for w,ids in pref.items():
                _,bank=forward(model,ids,prefix=length,capture=True)
                for (l,n),t in bank.items():
                    tensors[p.key(w,fid,l,n)]=t.contiguous()
        if len(lengths)!=10 or len(tensors)!=1440:
            raise ValueError("memory denominator")
        file=cold_dir/"memory.safetensors"
        save_file(tensors,str(file))
        m.write(cold_dir/"queries.json",[{a:r[a] for a in ("id","fact","ids")} for r in rows])
        binding=dict(source_sha256=m.SOURCE,state_sha256=state,carrier_id=carrier[0],prefix_lengths=lengths,
                 files={n:p.sha(cold_dir/n) for n in ("memory.safetensors","queries.json")})
        m.write(cold_dir/"binding.json",binding)
        binding_sha=p.sha(cold_dir/"binding.json")
        report.update(memory_bytes=file.stat().st_size,memory_sha256=p.sha(file),
                      parameters=sum(t.numel() for t in tensors.values()),tensors=len(tensors),prefix_captures=30)
        if m.digest(model)!=state or model_id(root)!=m.SOURCE:
            raise RuntimeError("capture changed source")
        del model,tensors
        gc.collect()
        save("cold")
        subprocess.run([sys.executable,"-m","lab.probes.nullspace_k2w.c2w_kv_depth","--cold",str(cold_dir)],check=True)
        proof=p.read(cold_dir/"cold_proof.json")
        if (proof["rows"]!=160 or proof["state_sha256"]!=state or not proof["source_unchanged"]
                or proof["logits_sha256"]!=p.sha(cold_dir/"logits.npy") or p.sha(cold_dir/"binding.json")!=binding_sha):
            raise ValueError("cold proof")
        save("reference")
        root,_,model=p.setup()
        if m.digest(model)!=state:
            raise ValueError("reference state mismatch")
        logits=np.load(cold_dir/"logits.npy",mmap_mode="r",allow_pickle=False)
        if logits.shape!=(80,2,len(COLD_ARMS),model.config.vocab_size) or logits.dtype!=np.float32:
            raise ValueError("cold logits shape")
        arms,checks={},{}
        for i,r in enumerate(rows):
            rid=r["id"]
            neutral,_=forward(model,r["teachers"]["neutral"])
            for j,w in enumerate(("A","B")):
                direct,_=forward(model,r["teachers"][w])
                z={a:torch.from_numpy(logits[i,j,x].copy()) for x,a in enumerate(COLD_ARMS)}
                if not all(torch.isfinite(v).all() for v in z.values()):
                    raise ValueError("nonfinite cold logits")
                checks.setdefault(w,{})[rid]=dict(full=f.parity(direct,z["full"]),neutral=f.parity(neutral,z["neutral"]))
                z["reference"]=direct
                for a,v in z.items():
                    arms.setdefault(w,{}).setdefault(a,{})[rid]=m.score(v,r["labels"][w])
        metrics={w:p.summarize(rows,a) for w,a in arms.items()}
        gates={}
        for w,q in metrics.items():
            for family in ("unseen","fresh"):
                s=q["full"][family]
                tag=w+"_"+family+"_"
                gates[tag+"minimum"]=s["hits"]>=14
                gates[tag+"neutral"]=s["hits"]-q["neutral"][family]["hits"]>=10
                gates[tag+"wrong"]=s["hits"]-q["wrong"][family]["hits"]>=10
                gates[tag+"margin"]=s["median_margin_delta"]>0
        comparisons=[v for d in checks.values() for r in d.values() for v in r.values()]
        parity_ok=len(comparisons)==320 and all(v["passed"] for v in comparisons)
        if m.digest(model)!=state or model_id(root)!=m.SOURCE or any(p.sha(cold_dir/n)!=h for n,h in binding["files"].items()):
            raise RuntimeError("source changed")
        m.write(out/"manifest.json",rows)
        m.write(out/"oracle.json",arms)
        m.write(out/"parity.json",checks)
        del logits
        (cold_dir/"logits.npy").unlink()
        status=("KV_DEPTH_SUPPORTED" if all(gates.values()) else "KV_DEPTH_BEHAVIOR_NOT_SUPPORTED") if parity_ok else "KV_DEPTH_PARITY_FAILED"
        report.update(status=status,metrics=metrics,gates=gates,parity_pass=parity_ok,
                      parity_rows=len(comparisons),parity_max_abs=max(v["max_abs"] for v in comparisons),
                      source_unchanged=True,model_state_sha256=state)
        save("complete")
        print("C2W_KV_DEPTH_RESULT",status,metrics,gates,report["parity_max_abs"],flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path)
    a.add_argument("--cold",type=Path)
    a.add_argument("--self-test",action="store_true")
    args=a.parse_args()
    if args.self_test:
        self_test()
    elif args.cold:
        cold(args.cold)
    elif args.out:
        run(args.out.resolve())
    else:
        a.error("provide --out, --cold or --self-test")
