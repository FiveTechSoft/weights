"""Distributed layer-8 context replay diagnostic; frozen model, no native write."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch

from engine.repair_patch import model_id
from lab.probes.nullspace_k2w import run_experiment as k

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
SOURCE = "584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a"
LAYER = 8
SEED = 20261202
WORLDS = ("A", "B", "neutral")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n",
                    encoding="utf-8")


def digest(model):
    h = hashlib.sha256()
    for name,p in sorted(model.state_dict().items()):
        v=p.detach().cpu().contiguous()
        h.update(json.dumps([name,list(v.shape),str(v.dtype)]).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def fixture(tok):
    def enc(s):
        return tok.encode(s, add_special_tokens=False)
    facts = k.FACTS
    peers = {f["id"]:next(g for g in facts[i+1:]+facts[:i] if g["rel"]==f["rel"])
             for i,f in enumerate(facts)}
    rows = []
    for f in facts:
        values = {"A":f["ans"], "B":peers[f["id"]]["ans"], "neutral":" unknown"}
        for family in ("fit", "unseen"):
            for j,t in enumerate(k.TEMPLATES[f["rel"]][family]):
                q = t.format(subj=f["subj"])
                bare = enc(q)
                if len(bare) < 4:
                    raise ValueError("query has fewer than four positions")
                start = q.index(f["subj"])
                offsets = tok(q,add_special_tokens=False,return_offsets_mapping=True)["offset_mapping"]
                hits = [i for i,(l,r) in enumerate(offsets) if l<start+len(f["subj"]) and r>start]
                if not hits or offsets[hits[-1]][1]!=start+len(f["subj"]):
                    raise ValueError("unstable subject span")
                pos = hits[-1]
                if pos != k.find_subject_last_token_idx(tok,q,f["subj"]):
                    raise ValueError("subject index mismatch")
                teachers, labels = {}, {}
                for w,answer in values.items():
                    prefix = k.TEMPLATES[f["rel"]]["fit"][0].format(subj=f["subj"])+answer+".\n"
                    ids = enc(prefix+q)
                    if ids != enc(prefix)+bare:
                        raise ValueError("unstable teacher suffix")
                    teachers[w] = ids
                    if w != "neutral":
                        full = enc(q+answer)
                        if len(full)!=len(bare)+1 or full[:-1]!=bare:
                            raise ValueError("unstable answer token")
                        labels[w] = full[-1]
                rows.append(dict(id=f"{f['id']}-{family}-{j}",fact=f["id"],family=family,
                                 text=q,ids=bare,pos=pos,teachers=teachers,labels=labels))
    if len(rows)!=60 or len({tuple(r["ids"]) for r in rows})!=60:
        raise ValueError("invalid cohort")
    if sum(r["family"]=="fit" for r in rows)!=40:
        raise ValueError("invalid fit size")
    return rows, {f:p["id"] for f,p in peers.items()}


@torch.no_grad()
def forward(model, ids, delta=None):
    seen = []
    def hook(_module,_args,out):
        h = out[0] if isinstance(out,tuple) else out
        seen.append(h[0].detach().double().clone())
        if delta is not None:
            if delta.ndim!=2 or delta.shape[1]!=h.shape[-1] or not 1<=len(delta)<=h.shape[1]:
                raise ValueError("invalid intervention shape")
            v = h.clone()
            v[0,-len(delta):] += delta.to(h.dtype)
            return (v,*out[1:]) if isinstance(out,tuple) else v
    handle = model.model.layers[LAYER].register_forward_hook(hook)
    try:
        x = torch.tensor([ids],dtype=torch.long)
        z = model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
    finally:
        handle.remove()
    if len(seen)!=1 or not torch.isfinite(seen[0]).all() or not torch.isfinite(z).all():
        raise ValueError("invalid forward")
    return z.clone(),seen[0]


def shared_target(matrices):
    if not matrices or any(x.ndim!=2 or len(x)<4 for x in matrices):
        raise ValueError("invalid fit matrices")
    h = matrices[0].shape[1]
    result = torch.zeros(8,h,dtype=torch.float64)
    counts = torch.zeros(8,1,dtype=torch.float64)
    for x in matrices:
        n = min(8,len(x))
        result[-n:] += x[-n:]
        counts[-n:] += 1
    return result/counts.clamp_min(1)


def match(x,norm):
    n = float(x.norm())
    if not n>0 or not norm>0:
        raise ValueError("degenerate control")
    return x*(norm/n)


def score(z,label,delta=None):
    p = int(z.argmax())
    other = z.clone()
    other[label] = -torch.inf
    return dict(prediction=p,correct=p==label,rank=int((z>z[label]).sum())+1,
                margin=float(z[label]-other.max()),norm=float(delta.norm()) if delta is not None else 0.,
                slots=int((delta.abs().sum(-1)>0).sum()) if delta is not None else 0)


def summarize(rows,arms):
    result = {}
    for arm,records in arms.items():
        result[arm] = {}
        for family in ("fit","unseen"):
            ids = [r["id"] for r in rows if r["family"]==family]
            result[arm][family] = dict(hits=sum(records[i]["correct"] for i in ids),
                total=len(ids), median_rank=statistics.median(records[i]["rank"] for i in ids),
                median_margin_delta=statistics.median(records[i]["margin"]-arms["base"][i]["margin"] for i in ids),
                median_norm=statistics.median(records[i]["norm"] for i in ids))
    return result


def self_test():
    a = torch.ones(4,3,dtype=torch.float64)
    b = torch.full((6,3),3.,dtype=torch.float64)
    h = shared_target([a,b])
    assert torch.equal(h[-4:],torch.full((4,3),2.,dtype=torch.float64))
    assert torch.equal(h[-6:-4],b[:2])
    assert not h[:2].any()
    assert abs(float(match(a,2.).norm())-2.)<1e-12
    z = torch.tensor([0.,2.,1.])
    assert score(z,1)["correct"] and score(z,2)["rank"]==2
    print("C2W_MULTISLOT_SELF_TEST PASS")


@torch.no_grad()
def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True,exist_ok=False)
    report = dict(protocol="c2w-multislot-v1",status="INCONCLUSIVE",layer=LAYER,
                  revision=REVISION,source_sha256=SOURCE,gradient_steps=0,weights_written=False,
                  oracle_entity_identity=True,sealed_confirmation=False,architecture_extension=False)
    def save(phase):
        report["phase"] = phase
        write(output/"report.json",report)
        print("C2W_MULTISLOT_PHASE",phase,flush=True)
    try:
        save("source")
        root = Path(snapshot_download(MODEL,revision=REVISION,
                     allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root)!=SOURCE:
            raise ValueError("source fingerprint")
        tok = AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
        rows,peers = fixture(tok)
        write(output/"manifest.json",rows)
        model = AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                     trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24:
            raise ValueError("recipient configuration")
        model.requires_grad_(False)
        state = digest(model)
        arms = {w:{} for w in ("A","B")}
        fit = [r for r in rows if r["family"]=="fit"]
        fitted = {w:{} for w in WORLDS}
        save("fit_capture")
        for r in fit:
            _,h = forward(model,r["ids"])
            for w in WORLDS:
                _,ht = forward(model,r["teachers"][w])
                fitted[w].setdefault(r["fact"],[]).append(ht[-len(h):]-h)
        targets = {w:{f:shared_target(v) for f,v in d.items()} for w,d in fitted.items()}
        # Target matrices are frozen before evaluating any unseen row.
        from safetensors.torch import save_file
        save_file({f"{w}.{f}":v.contiguous() for w,d in targets.items() for f,v in d.items()},
                  str(output/"fit_targets.safetensors"))
        report["fit_targets_sha256"] = hashlib.sha256((output/"fit_targets.safetensors").read_bytes()).hexdigest()
        report["fit_rows"] = len(fit)
        rng = torch.Generator().manual_seed(SEED)
        controls = {}
        for w in ("A","B"):
            controls[w] = {}
            for f,m in targets[w].items():
                d = m[-4:]
                norm = float(d.norm())
                controls[w][f] = dict(shared4=d,shared1=m[-1:],shared2=m[-2:],
                    same_norm_last1=match(m[-1:],norm),
                    neutral=match(targets["neutral"][f][-4:],norm),
                    wrong=match(targets[w][peers[f]][-4:],norm),
                    random=match(torch.randn(d.shape,generator=rng,dtype=d.dtype),norm))
        save("oracle")
        for r in rows:
            rid,fid = r["id"],r["fact"]
            z,h = forward(model,r["ids"])
            zero,_ = forward(model,r["ids"],torch.zeros_like(h[-4:]))
            if not torch.equal(z,zero):
                raise RuntimeError("zero-delta baseline mismatch")
            for w in ("A","B"):
                label = r["labels"][w]
                zt,ht = forward(model,r["teachers"][w])
                d = ht[-len(h):]-h
                subject = torch.zeros_like(d)
                subject[r["pos"]] = d[r["pos"]]
                arm = arms[w]
                arm.setdefault("base",{})[rid] = score(z,label)
                arm.setdefault("teacher",{})[rid] = score(zt,label)
                interventions = dict(controls[w][fid],subject=subject,exact1=d[-1:],
                    exact2=d[-2:],exact4=d[-4:],exact8=d[-8:],exact_all=d,
                    shared8=targets[w][fid][-min(8,len(h)):])
                for name,delta in interventions.items():
                    logits,_ = forward(model,r["ids"],delta)
                    arm.setdefault(name,{})[rid] = score(logits,label,delta)
        metrics = {w:summarize(rows,s) for w,s in arms.items()}
        gates, exact_gates = {}, {}
        for w,m in metrics.items():
            q = m["shared4"]
            gates[w+"_teacher_unseen"] = m["teacher"]["unseen"]["hits"]>=14
            gates[w+"_fit"] = q["fit"]["hits"]>=36
            gates[w+"_unseen"] = q["unseen"]["hits"]>=14
            for name in ("base","neutral","wrong","random"):
                gates[w+"_vs_"+name] = q["unseen"]["hits"]-m[name]["unseen"]["hits"]>=10
            gates[w+"_margin"] = q["unseen"]["median_margin_delta"]>0
            gates[w+"_vs_same_norm_last1"] = q["unseen"]["hits"]-m["same_norm_last1"]["unseen"]["hits"]>=4
            exact_gates[w+"_exact4"] = m["exact4"]["unseen"]["hits"]>=14
        if digest(model)!=state or model_id(root)!=SOURCE:
            raise RuntimeError("source or weights changed")
        write(output/"oracle.json",arms)
        shared_ok, exact_ok = all(gates.values()), all(exact_gates.values())
        status = ("MULTISLOT_SHARED_SUPPORTED" if shared_ok and exact_ok else
                  "MULTISLOT_EXACT_ONLY_SUPPORTED" if exact_ok else "MULTISLOT_NOT_SUPPORTED")
        report.update(status=status,metrics=metrics,gates=gates,exact_gates=exact_gates,
                      shared_gate_pass=shared_ok,exact_gate_pass=exact_ok,
                      source_unchanged=True,state_unchanged=True,zero_parity_rows=len(rows),
                      model_state_sha256=state)
        save("complete")
        print("C2W_MULTISLOT_RESULT",status,metrics,gates,exact_gates,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--output",type=Path)
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.output:
        run(a.output)
    else:
        p.error("provide --self-test or --output")


if __name__=="__main__":
    main()
