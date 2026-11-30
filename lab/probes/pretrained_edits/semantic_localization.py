"""Read-only layer-wise semantic localization and causal routing ceiling.

Probes are fitted only on calibration features. Select layer/regularization on
independent validation. Final metrics use a fresh grammar and author.
The hook experiment is diagnostic, NOT a native compiled skill.
"""
import argparse
import hashlib
import itertools
from pathlib import Path
import random
import sys
import tempfile

import torch
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from engine.pretrained_decoder import Decoder  # noqa: E402
from engine.native_link_replay import verified_archive,replay  # noqa: E402
from engine.native_distribution import distribution_rows
from engine.native_skill import Units  # noqa: E402  # noqa: E402
from engine.repair_patch import model_id  # noqa: E402
from engine.verified_model import read_json,write_json  # noqa: E402

ARCHIVE="bbc33d1709d938687f69d86e846c4e3dabd1d5d0bc8e425aa71536ae73c7c7f1"
PREFIX="6348c602f0daf38bfbef821d4f749385868c20c1677aa7d8b2235e4476ac0c2c"
SHAKESPEARE="86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
AUSTEN="48e0522844402a86a3ea98f0947ba85ea54838db3c59022299298ed968a5a163"
HOLMES="70349ec04e577406123e9d89af4863cd610ccc1e"


def layers(rt):
    backbone=rt.model.model
    return getattr(backbone,"language_model",backbone).layers


def build(tok, files):
    def enc(s):
        return tok.encode(s,add_special_tokens=False,verbose=False)
    symbols=("bronze","coral","ivory","pearl","slate")
    answers=[enc(s)[0] for s in (" north"," south"," east"," west"," home")]
    templates=(
        ("Card {i}. Neral {a} {b} / {a} {b}","Case {i}: Neral {a} {b}"),
        ("Item {i}. What is Neral of {a} and {b}? Answer:",),
        ("Given {a} and {b}, the Neral result for record {i} is:",),
    )
    out=[]
    seen=set()
    for split,(path,digest) in enumerate(files):
        raw=path.read_bytes()
        actual=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() if split==2 else hashlib.sha256(raw).hexdigest()
        if actual!=digest:
            raise ValueError("corpus mismatch")
        rows=[]
        def append(ids,label,target,kind,operands=None):
            key=tuple(ids)
            if key in seen:
                return
            seen.add(key)
            rows.append(dict(ids=ids,label=label,target=target,kind=kind,operands=operands))
        for fmt in templates[split]:
            for a,b in itertools.product(range(5),repeat=2):
                unseen=b==(3*a+1)%5
                if split<2 and unseen:
                    continue
                for i in range(90000+1000*split,90000+1000*split+4):
                    append(enc(fmt.format(i=i,a=symbols[a],b=b)),1,answers[(2*a+3*b+2)%5],
                           "novel_pair" if unseen else "familiar_pair",(a,b))
        # Lexical hard negatives mention Neral without asking for its computation.
        for i in range(92000+1000*split,92000+1000*split+32):
            for prompt in (
                f"Record {i}: Neral is an unusual word. Its spelling begins with",
                f"Item {i}: Do not compute Neral. What is the opposite of north? Answer:",
                f"Record {i}: Bronze and 2 are examples of a color and a number. The color is",
            ):
                # Use original-model prediction as target for synthetic unrelated prompts.
                append(enc(prompt),0,None,"hard_negative")
        tokens=enc(raw.decode("utf-8-sig"))
        starts=list(range(len(tokens)//4,3*len(tokens)//4-49,49))
        random.Random(20261130+split).shuffle(starts)
        count=0
        for i in starts:
            n=(16,32,48)[count%3]
            old=len(rows)
            append(tokens[i:i+n],0,tokens[i+n],"prose")
            count+=len(rows)-old
            if count==256:
                break
        if count!=256:
            raise ValueError("insufficient prose")
        out.append(rows)
    return out


@torch.inference_mode()
def capture(rt,rows):
    """Last-token inputs of every native MLP, batched without padding."""
    blocks=layers(rt)
    chunks=[[] for _ in blocks]
    logits=[]
    order=[]
    bylen={}
    for i,row in enumerate(rows):
        bylen.setdefault(len(row["ids"]),[]).append(i)
    handles=[]
    for j,block in enumerate(blocks):
        def hook(_module,args,j=j):
            chunks[j].append(args[0][:,-1].detach().float().cpu().clone())
        handles.append(block.mlp.register_forward_pre_hook(hook))
    try:
        for group in bylen.values():
            for start in range(0,len(group),8):
                idx=group[start:start+8]
                ids=torch.tensor([rows[i]["ids"] for i in idx])
                logits.append(rt.forward(ids)[0][:,-1].cpu())
                order.extend(idx)
    finally:
        for h in handles:
            h.remove()
    inverse=torch.tensor(order).argsort()
    return [torch.cat(c)[inverse] for c in chunks],torch.cat(logits)[inverse]


def fit(x,y,penalty):
    # Standardize features from calibration only. Centered binary ridge.
    x=x.double()
    mean=x.mean(0)
    scale=x.std(0,unbiased=False).clamp_min(.01)
    z=(x-mean)/scale
    target=y.double()-.5
    gram=z.T@z
    gram.diagonal().add_(penalty*gram.diagonal().mean().clamp_min(1e-9))
    w=torch.linalg.solve(gram,z.T@target)
    return mean,scale,w


def predict(x,probe):
    mean,scale,w=probe
    return ((x.double()-mean)/scale)@w


def score(s,rows,threshold):
    pred=s>=threshold
    positive=torch.tensor([r["label"]==1 for r in rows])
    out={}
    for kind in sorted({r["kind"] for r in rows}):
        mask=torch.tensor([r["kind"]==kind for r in rows])
        out[kind]=dict(total=int(mask.sum()),active=int((pred&mask).sum()))
    tpr=float(pred[positive].double().mean())
    fpr=float(pred[~positive].double().mean())
    return dict(tpr=tpr,fpr=fpr,balanced_accuracy=(tpr+1-fpr)/2,groups=out)


def choose(features,rows):
    labels=torch.tensor([r["label"] for r in rows[0]])
    records=[]
    best=None
    for j,(train,val) in enumerate(zip(features[0],features[1])):
        for penalty in (.01,.1,1.):
            probe=fit(train,labels,penalty)
            s=predict(val,probe)
            # Fixed threshold grid chosen only on the validation partition.
            for threshold in (-.15,0.,.15,.3):
                result=score(s,rows[1],threshold)
                key=(result["tpr"]-5*result["fpr"],result["balanced_accuracy"],-j)
                rec=dict(layer=j,penalty=penalty,threshold=threshold,validation=result)
                records.append(rec)
                if best is None or key>best[0]:
                    best=key,rec,probe
    return records,best[1],best[2]


def causal_summary(base,edited,gated,rows):
    result={}
    for kind in sorted({r["kind"] for r in rows}):
        idx=[i for i,r in enumerate(rows) if r["kind"]==kind]
        y=torch.tensor([rows[i]["target"] if rows[i]["target"] is not None
                        else int(base[i].argmax()) for i in idx])
        b=base[idx]
        result[kind]={}
        for name,logits in (("unedited",b),("always_edit",edited[idx]),("diagnostic_gate",gated[idx])):
            kl,bn,cn,bh,eh=distribution_rows(b,logits,y)
            result[kind][name]=dict(total=len(idx),correct=int(eh.sum()),base_correct=int(bh.sum()),
                                    mean_kl=float(kl.mean()),p95_kl=float(torch.quantile(kl,.95)),
                                    delta_nll=float((cn-bn).mean()),lost=int((bh&~eh).sum()))
    return result


@torch.inference_mode()
def run(args):
    source_hash=model_id(args.model)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    rows=build(tok,[(args.shakespeare,SHAKESPEARE),(args.austen,AUSTEN),(args.holmes,HOLMES)])
    rt=Decoder(args.model,args.device)
    features=[]
    final_base=None
    for split in rows:
        f,logits=capture(rt,split)
        features.append(f)
        final_base=logits
    records,chosen,probe=choose(features,rows)
    # Evaluate every layer with its best validation setting, never choose on final.
    bylayer=[]
    for j in range(len(features[0])):
        r=max((r for r in records if r["layer"]==j),
              key=lambda r:(r["validation"]["tpr"]-5*r["validation"]["fpr"],
                            r["validation"]["balanced_accuracy"]))
        p=fit(features[0][j],torch.tensor([x["label"] for x in rows[0]]),r["penalty"])
        bylayer.append(dict(**r,final=score(predict(features[2][j],p),rows[2],r["threshold"])))
    final_scores=predict(features[2][chosen["layer"]],probe)
    activate=final_scores>=chosen["threshold"]
    del rt,features
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/"candidate"
        with verified_archive(args.archive,ARCHIVE) as root:
            report=read_json(root/"report.json")
            indices=torch.tensor(report["stages"][2]["selected_units"])
            rr=replay(args.model,root,target)
        if rr["model_sha256"]!=PREFIX:
            raise ValueError("unexpected accepted model")
        rt=Decoder(target/"model",args.device)
        values=Units(rt,indices).original
        del rt
        rt=Decoder(args.model,args.device)
        units=Units(rt,indices)
        try:
            units.install(values)
            _,edited=capture(rt,rows[2])
        finally:
            units.install(units.original)
        # Counterfactual upper-bound diagnostic: choose whole original or edited
        # forward per prompt using base-state detector. Not a native routing patch.
        gated=torch.where(activate[:,None],edited,final_base)
        summary=causal_summary(final_base,edited,gated,rows[2])
        if model_id(target/"model")!=PREFIX or model_id(args.model)!=source_hash:
            raise RuntimeError("model changed")
    report=dict(source_sha256=source_hash,edited_sha256=PREFIX,selected=chosen,
                selected_final=score(final_scores,rows[2],chosen["threshold"]),
                layers=bylayer,diagnostic_counterfactual=summary,
                scope="read-only probe; isolated NERAL units copied from scale5 checkpoint into base in memory; two-forward routing diagnostic; no native gate compiled")
    args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/"report.json",report)
    print("SEMANTIC_LOCALIZATION",report["selected"],report["selected_final"],summary,flush=True)


def main():
    p=argparse.ArgumentParser()
    for key in ("model","archive","shakespeare","austen","holmes","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    torch.set_num_threads(2)
    run(args)


if __name__=="__main__":
    main()
