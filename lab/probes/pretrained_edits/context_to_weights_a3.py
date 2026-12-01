"""C2W A3/A4 causal prefix-cache swaps; no weight writes or final holdout scoring."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

from lab.probes.pretrained_edits import context_to_weights as m

FIXTURE_SHA = "f22c81a955ed758a174ba032a85912ea7d5b883ab9dd238aca3bb6ce58f07385"
MANIFEST_SHA = "758e3f87222d2e04c29a304e7ec53c9322d9642eec1aa98a2b79a623cb857cae"
BANDS = {"early": tuple(range(8)), "middle": tuple(range(8,16)), "late": tuple(range(16,24))}
DIAGNOSTIC = ("D1","D2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_archive(root, entry):
    from safetensors.torch import load_file
    name=entry["file"]
    if name != f'{entry["id"]}-{entry["arm"]}.safetensors':
        raise ValueError("invalid capture filename")
    path=root/"captures"/name
    data=path.read_bytes()
    if len(data)!=entry["bytes"] or hashlib.sha256(data).hexdigest()!=entry["file_sha256"]:
        raise ValueError(f"capture file hash mismatch: {name}")
    tensors=load_file(str(path),device="cpu")
    if set(tensors)!=set(entry["tensors"]):
        raise ValueError("capture tensor names mismatch")
    for k,t in tensors.items():
        v=entry["tensors"][k]
        if (list(t.shape)!=v["shape"] or str(t.dtype)!=v["dtype"]
                or t.numel()*t.element_size()!=v["bytes"] or m.tensor_sha(t)!=v["sha256"]
                or not torch.isfinite(t).all()):
            raise ValueError(f"capture tensor mismatch: {name}/{k}")
    return tensors


def audit_a12(root):
    manifest,report,cache=(read(root/name) for name in ("manifest.json","report.json","cache_manifest.json"))
    if (m.sha(manifest)!=MANIFEST_SHA or m.sha(manifest["fixture"])!=FIXTURE_SHA
            or report["manifest_sha256"]!=MANIFEST_SHA or report["status"]!="A12_SUPPORTED"
            or report["a1"]!="SUPPORTED" or report["a2"]!="SUPPORTED"
            or not report["source_unchanged"] or not report["state_unchanged"]
            or report["source_sha256"]!=m.MODEL_SHA):
        raise ValueError("A12 evidence provenance mismatch")
    if (m.sha(cache)!="96622e01a35955455de88a82ad44a4c8ec91182416d693984053c2fdd3e64599"
            or m.sha(read(root/"evaluation.json"))!="707c9721f71a9e9a4fab4f9a57e069b51a846cf26dd751a29cf94ea65404761a"
            or m.sha(report)!="6758647aa226b06080be5ac015d1b94cf46ab002c91e2fa6c3f6c6179fbd2fa0"):
        raise ValueError("A12 evidence file digest mismatch")
    fixture=manifest["fixture"]
    ids={r["id"] for r in fixture if r["template"] in m.LEARNING}
    expected={(i,a) for i in ids for a in ("bare","A","B","neutral")}
    entries={(a["id"],a["arm"]):a for a in cache["archives"]}
    if len(entries)!=80 or len(cache["archives"])!=80 or set(entries)!=expected:
        raise ValueError("A12 capture identities mismatch")
    if len(cache["pairs"])!=60 or not all(p["passed"] and p["identical_greedy"] for p in cache["pairs"]):
        raise ValueError("A12 replay gate missing")
    for entry in entries.values():
        load_archive(root,entry)
    return fixture,report,entries


def cache_hash(cache,config,length):
    return {k:m.tensor_sha(v) for k,v in m.cache_tensors(cache,config,length).items()}


@torch.inference_mode()
def swap_cache(destination,source,config,length,layers,kinds=("K","V")):
    """Return private native clone with exactly designated cache arrays replaced."""
    layers=tuple(layers)
    kinds=tuple(kinds)
    if (not layers or len(set(layers))!=len(layers)
            or any(not isinstance(i,int) or not 0<=i<config.num_hidden_layers for i in layers)
            or not kinds or len(set(kinds))!=len(kinds) or not set(kinds)<={"K","V"}):
        raise ValueError("invalid cache intervention indices")
    old=m.cache_tensors(destination,config,length)
    src=m.cache_tensors(source,config,length)
    old_hash={k:m.tensor_sha(v) for k,v in old.items()}
    src_hash={k:m.tensor_sha(v) for k,v in src.items()}
    clone=copy.deepcopy(destination)
    edited={f"layer.{i}.{kind}" for i in layers for kind in kinds}
    for i in layers:
        for kind in kinds:
            t=src[f"layer.{i}.{kind}"]
            name="keys" if kind=="K" else "values"
            target=getattr(clone.layers[i],name)
            if t.dtype!=target.dtype or t.device!=target.device:
                raise ValueError("cache device/dtype mismatch")
            setattr(clone.layers[i],name,t.clone())
    expected={k:src_hash[k] if k in edited else v for k,v in old_hash.items()}
    if cache_hash(clone,config,length)!=expected:
        raise RuntimeError("incorrect cache substitution")
    if cache_hash(destination,config,length)!=old_hash or cache_hash(source,config,length)!=src_hash:
        raise RuntimeError("source cache mutated")
    return clone


def record(logits,row,tok):
    labels={w:row["labels"][row["expected_"+w]] for w in ("A","B")}
    return dict(A=m.metrics(logits,labels["A"],tok), B=m.metrics(logits,labels["B"],tok),
                A_minus_B=float(logits[labels["A"]]-logits[labels["B"]]))


def band_stats(rows,band):
    if len(rows)!=20 or len({r["id"] for r in rows})!=20:
        raise ValueError("expected 20 distinct paired questions")
    by_entity={}
    contrast=[]
    hits=0
    for row in rows:
        a=row["arms"]
        delta=a[band]["A_minus_B"]-a["B"]["A_minus_B"]
        control=a[band]["A_minus_B"]-a[band+"_unrelated"]["A_minus_B"]
        by_entity.setdefault(row["entity"],[]).append(delta)
        contrast.append(control)
        hits+=int(a[band]["A"]["correct"])
    if len(by_entity)!=10 or any(len(v)!=2 for v in by_entity.values()):
        raise ValueError("expected two templates per fact")
    improved=sum(all(x>0 for x in v) for v in by_entity.values())
    median=statistics.median(contrast)
    return dict(supported=improved>=6 and median>0,improved_facts=improved,
                median_contrast=median,A_top1=hits,by_entity=by_entity)


def select_band(rows):
    results={band:band_stats(rows,band) for band in BANDS}
    eligible=[b for b in BANDS if results[b]["supported"]]
    selected=max(eligible,key=lambda b:results[b]["median_contrast"]) if eligible else None
    return selected,results


@torch.inference_mode()
def replay_capture(model,cache,suffix,length):
    captured,handles={},[]
    def hook(name,pre=False):
        def collect(_module,args,output=None):
            h=args[0] if pre else (output[0] if isinstance(output,tuple) else output)
            if name in captured:
                raise RuntimeError("duplicate causal capture")
            captured[name]=h[0,-1].detach().cpu().contiguous().clone()
        return collect
    try:
        for i,block in enumerate(model.model.layers):
            handles.append(block.self_attn.o_proj.register_forward_hook(hook(f"layer.{i}.attention")))
            handles.append(block.register_forward_hook(hook(f"layer.{i}.residual")))
            handles.append(block.mlp.down_proj.register_forward_pre_hook(hook(f"layer.{i}.mlp_key",True)))
        logits=m.continue_prefix(model,cache,suffix,length)
    finally:
        for h in handles:
            h.remove()
    if len(captured)!=3*model.config.num_hidden_layers:
        raise RuntimeError("missing causal capture")
    return logits,captured


def run(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import transformers
    from engine.repair_patch import model_id

    m.setup()
    root=Path(args.a12_run)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-a34",status="INCONCLUSIVE",a3="PLANNED",a4="PLANNED",
                model=m.MODEL,revision=m.REVISION,dtype="float32",device=args.device,
                torch=str(torch.__version__),transformers=transformers.__version__,
                weights_edited=False,behavior_certified=False,manifest_sha256=MANIFEST_SHA)
    def checkpoint(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(out/"report.json",report)
        print("C2W_A34_PHASE",phase,flush=True)
    try:
        checkpoint("audit_A12")
        fixture,old,entries=audit_a12(root)
        report["verified_capture_files"]=len(entries)
        path=Path(snapshot_download(m.MODEL,revision=m.REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(path)!=m.MODEL_SHA:
            raise ValueError("source fingerprint mismatch")
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,use_fast=True,trust_remote_code=False)
        if m.sha(m.fixture(tok))!=FIXTURE_SHA:
            raise ValueError("fresh tokenizer fixture mismatch")
        checkpoint("load_recipient")
        model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,attn_implementation="eager").eval().to(args.device)
        if model.config.num_hidden_layers!=24 or model.config.model_type!="qwen2" or next(model.parameters()).dtype!=torch.float32:
            raise ValueError("unexpected recipient architecture")
        original=m.state_hash(model)
        if original!=old["state_sha256_before"]:
            raise ValueError("fresh model state differs from A12")
        report["state_sha256_before"]=original
        eval_rows={r["id"]:r for r in read(root/"evaluation.json")}
        cfg=model.config
        full=tuple(range(24))

        def caches(row):
            n=len(row["prefix_ids"]["A"])
            if any(len(row["prefix_ids"][a])!=n for a in ("B","neutral","unrelated")):
                raise ValueError("unmatched prefix lengths")
            result={a:m.prefill(model,row["prefix_ids"][a]) for a in ("A","B","neutral","unrelated")}
            for a in ("A","B","neutral"):
                hashes=cache_hash(result[a],cfg,n)
                for t in m.LEARNING:
                    archive=entries[(row["entity"]+"-"+t,a)]["tensors"]
                    if hashes!={k:archive[k]["sha256"] for k in hashes}:
                        raise ValueError(f"fresh prefix differs from A12: {row['entity']}/{a}/{t}")
            return n,result

        def evaluate(row,bands,diagnostics=False):
            n,c=caches(row)
            suffix=row["suffix_ids"]
            def replay(cache):
                return m.continue_prefix(model,cache,suffix,n)
            def swap(dest,src,layers,kinds=("K","V")):
                return replay(swap_cache(c[dest],c[src],cfg,n,layers,kinds))
            bare=m.direct(model,row["inputs"]["bare"])
            if not torch.equal(bare,m.direct(model,row["inputs"]["bare"])):
                raise RuntimeError("bare baseline drift")
            a,b,u=(replay(c[x]) for x in ("A","B","unrelated"))
            checks={x:m.compare_logits(m.direct(model,row["inputs"][x]),v)
                    for x,v in (("A",a),("B",b),("unrelated",u))}
            if not all(v["passed"] for v in checks.values()):
                raise RuntimeError("native replay no longer matches direct")
            if not (torch.equal(a,swap("B","A",full)) and torch.equal(a,swap("A","A",full))
                    and torch.equal(b,swap("B","B",full))):
                raise RuntimeError("full transplant or sham mismatch")
            arms={x:record(v,row,tok) for x,v in (("bare",bare),("A",a),("B",b),("unrelated",u))}
            if row["id"] in eval_rows:
                oldarms=eval_rows[row["id"]]["arms"]
                for x in arms:
                    if arms[x]["A"]["prediction"]!=oldarms[x]["A"]["prediction"]:
                        raise RuntimeError("A12 prediction drift")
            for band in bands:
                layers=BANDS[band]
                arms[band]=record(swap("B","A",layers),row,tok)
                arms[band+"_unrelated"]=record(swap("B","unrelated",layers),row,tok)
                if diagnostics:
                    arms[band+"_K"]=record(swap("B","A",layers,("K",)),row,tok)
                    arms[band+"_V"]=record(swap("B","A",layers,("V",)),row,tok)
                    arms[band+"_reverse"]=record(swap("A","B",layers),row,tok)
            return dict(id=row["id"],entity=row["entity"],template=row["template"],
                        arms=arms,replay_checks=checks,shams_exact=True)

        checkpoint("A3_learning")
        learn=[r for r in fixture if r["template"] in m.LEARNING]
        diagnostic=[r for r in fixture if r["template"] in DIAGNOSTIC]
        selection=[]
        for row in learn:
            selection.append(evaluate(row,BANDS))
            m.write(out/"selection.json",selection)
        band,stats=select_band(selection)
        report.update(selected_band=band,selection=stats)
        checkpoint("A3_selection_complete")
        print("C2W_A3_SELECTION",band,stats,flush=True)
        if band is not None:
            checkpoint("A3_learning_diagnostics")
            learn_diag=[]
            for row,prior in zip(learn,selection):
                result=evaluate(row,(band,),True)
                if any(v!=prior["arms"][k] for k,v in result["arms"].items() if k in prior["arms"]):
                    raise RuntimeError("learning selected-band replay drift")
                learn_diag.append(result)
                m.write(out/"learning_diagnostics.json",learn_diag)
            checkpoint("A3_diagnostic")
            confirm=[]
            for row in diagnostic:
                confirm.append(evaluate(row,(band,),True))
                m.write(out/"diagnostic.json",confirm)
            report["diagnostic"]=band_stats(confirm,band)
            report["a3"]="SUPPORTED" if report["diagnostic"]["supported"] else "NOT_SUPPORTED"
            checkpoint("A3_diagnostic_complete")
            if report["a3"]=="SUPPORTED":
                checkpoint("A4_causal_capture")
                artifacts=[]
                for row in learn:
                    n,c=caches(row)
                    suffix=row["suffix_ids"]
                    b,baseline=replay_capture(model,c["B"],suffix,n)
                    selected=swap_cache(c["B"],c["A"],cfg,n,BANDS[band])
                    control=swap_cache(c["B"],c["unrelated"],cfg,n,BANDS[band])
                    a,causal=replay_capture(model,selected,suffix,n)
                    u,unrelated=replay_capture(model,control,suffix,n)
                    matching=next(x for x in selection if x["id"]==row["id"])["arms"]
                    for arm,logits in (("B",b),(band,a),(band+"_unrelated",u)):
                        if record(logits,row,tok)!=matching[arm]:
                            raise RuntimeError("causal capture altered scored output")
                    prior_a=load_archive(root,entries[(row["id"],"A")])
                    prior_n=load_archive(root,entries[(row["id"],"neutral")])
                    teacher={k:prior_a[k]-prior_n[k] for k in baseline}
                    delta={k:causal[k]-baseline[k] for k in baseline}
                    other={k:unrelated[k]-baseline[k] for k in baseline}
                    payload={f"{kind}.{k}":v for kind,group in
                             (("baseline",baseline),("causal",causal),("unrelated",unrelated),
                              ("delta",delta),("control_delta",other),("teacher_delta",teacher))
                             for k,v in group.items()}
                    artifacts.append(dict(id=row["id"],**m.archive_capture(out/"captures"/f'{row["id"]}-causal.safetensors',payload),
                        delta_vs_teacher=m.difference_summary(delta,teacher),
                        delta_vs_control=m.difference_summary(delta,other)))
                    m.write(out/"causal_manifest.json",artifacts)
                report["a4"]="CAPTURED"
                report["causal_files"]=len(artifacts)
                report["causal_bytes"]=sum(a["bytes"] for a in artifacts)
                checkpoint("A4_complete")
        else:
            report["a3"]="NOT_SUPPORTED"
        report["source_unchanged"]=model_id(path)==m.MODEL_SHA
        report["state_unchanged"]=m.state_hash(model)==original
        if not report["source_unchanged"] or not report["state_unchanged"]:
            raise RuntimeError("source/state changed")
        if torch.device(args.device).type=="cuda":
            report["cuda_peak_allocated_bytes"]=torch.cuda.max_memory_allocated(torch.device(args.device))
        report["status"]="A3_SUPPORTED_A4_CAPTURED" if report["a3"]=="SUPPORTED" else "A3_NOT_SUPPORTED"
        checkpoint("complete")
        print("C2W_A34_RESULT",report["status"],"band",band,"diagnostic",report.get("diagnostic"),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        checkpoint("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a12-run",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())


if __name__=="__main__":
    main()
