"""Compact actual C7 cumulative evidence without refitting the relation."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys

import torch
import torch.nn.functional as F

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_c6_head as dense
from lab.probes.pretrained_edits import context_to_weights_c7 as cumulative
from lab.probes.pretrained_edits import context_to_weights_c7_compact as small
from lab.probes.pretrained_edits import context_to_weights_compact_address as address


def read(path):
    return json.loads(path.read_text())


def count(tensors):
    return sum(t.numel() for t in tensors.values())


def run(prior,compact10,output):
    from safetensors.torch import load_file,save_file
    from engine.repair_patch import model_id
    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    report=dict(status="INCONCLUSIVE",gradient_steps=0,base_weights_edited=False,
                relation_refit=False,architecture_extension=True)
    try:
        p=read(prior/"report.json")
        q=read(compact10/"report.json")
        manifest=read(compact10/"manifest.json")
        stage=prior/"stage-2"
        if (p["status"]!="C7_CUMULATIVE_SUPPORTED" or len(p["gates"])!=54
                or not all(p["gates"].values()) or q["status"]!="C7_COMPACT_SUPPORTED"
                or len(q["gates"])!=31 or not all(q["gates"].values())
                or p["base_state_sha256"]!=q["base_state_sha256"]):
            raise ValueError("unsupported prior result or state mismatch")
        if (dense.sha_file(stage/"compiled.safetensors")!=p["stages"][2]["checkpoint_sha256"]
                or dense.sha_file(compact10/"compact.safetensors")!=q["checkpoint_sha256"]
                or m.sha(read(compact10/"evaluation.json"))!=q["evaluation_sha256"]):
            raise ValueError("prior evidence digest mismatch")
        reference=load_file(str(stage/"compiled.safetensors"),device="cpu")
        old=load_file(str(compact10/"compact.safetensors"),device="cpu")
        root,tok,model=small.load_base()
        state=m.state_hash(model)
        if state!=p["base_state_sha256"]:
            raise ValueError("actual base state mismatch")
        r_dense,r_compact=reference["relation"],old["relation"]
        if (r_dense.shape!=r_compact.shape or r_dense.dtype!=r_compact.dtype
                or not torch.isfinite(r_dense).all() or not torch.isfinite(r_compact).all()):
            raise ValueError("prior relation tensors incompatible")
        report["relation_provenance"]=dict(
            authoritative="actual cumulative stage2",
            cumulative_sha256=m.tensor_sha(r_dense),
            independent_compact10_sha256=m.tensor_sha(r_compact),
            exact_cross_artifact_match=bool(torch.equal(r_dense,r_compact)),
            max_abs=float((r_dense.double()-r_compact.double()).abs().max()),
            cumulative_norm=float(r_dense.double().norm()),
            compact10_norm=float(r_compact.double().norm()),
            shape=list(r_dense.shape))
        m.write(output/"report.json",report)
        print("C2W_COMPACT30_RELATION",json.dumps(report["relation_provenance"]),flush=True)
        new=cumulative.rows_new(tok)
        rows=manifest["rows"]+new
        if len(rows)!=289 or [r["bare"] for r in rows]!=read(stage/"unlabeled.json"):
            raise ValueError("frozen cohort mismatch")
        patterns=manifest["patterns"]+[cumulative.exact_pattern(tok,e) for e in cumulative.NAMES]
        cumulative.check_patterns(patterns)
        canonical=dense.compile_address(patterns,model.config.vocab_size)
        if any(not torch.equal(v,reference[k]) for k,v in canonical.items()):
            raise ValueError("actual stage2 address mismatch")
        del canonical
        result=address.compile_bits(patterns,model.config.vocab_size)
        result["relation"]=reference["relation"].clone()
        if not torch.equal(result["relation"],reference["relation"]):
            raise RuntimeError("authoritative relation changed")
        added={k:[] for k in small.ARMS}
        for batch in (1,2):
            vals={w:[] for w in ("A","B","neutral")}
            for e in cumulative.NAMES[(batch-1)*10:batch*10]:
                rr=[r for r in new if r["entity"]==e and r["family"]=="learning"]
                if len(rr)!=2:
                    raise ValueError("teacher count")
                hs={w:[] for w in vals}
                for r in rr:
                    _,_,_,base=small.features(model,r["bare"])
                    for w in vals:
                        _,_,_,hidden=small.features(model,r["teacher"][w])
                        hs[w].append((hidden[0]-base[0]).clone())
                for w in vals:
                    vals[w].append(torch.stack(hs[w]).mean(0))
            batch_values={w:torch.stack(v) for w,v in vals.items()}
            for w in ("A","B"):
                batch_values["wrong_"+w]=batch_values[w][[(i+1)%10 for i in range(10)]]
            for w,v in batch_values.items():
                added[w].append(v)
        with torch.inference_mode():
            for arm in small.ARMS:
                k="hidden_"+arm
                result[k]=torch.cat([old[k],*added[arm]]).contiguous()
                if not torch.equal(result[k][:10],old[k]):
                    raise RuntimeError("original compact values changed")
                projected=F.linear(result[k],model.lm_head.weight)
                if not torch.allclose(projected,reference["value_"+arm],atol=m.ATOL,rtol=m.RTOL):
                    raise RuntimeError("compact value projection mismatch: "+arm)
        if m.state_hash(model)!=state or model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("compiler source changed")
        checkpoint=output/"compact.safetensors"
        save_file(result,str(checkpoint))
        single={k:v for k,v in result.items() if not k.startswith("hidden_") or k=="hidden_A"}
        single_path=output/"compact_A.safetensors"
        save_file(single,str(single_path))
        check=load_file(str(single_path),device="cpu")
        if set(check)!=set(single) or any(not torch.equal(v,check[k]) for k,v in single.items()):
            raise RuntimeError("single world tensor mismatch")
        dense_single={k:v for k,v in reference.items() if not k.startswith("value_") or k=="value_A"}
        ratio=count(reference)/count(result)
        single_ratio=count(dense_single)/count(single)
        report.update(facts=30,rows=len(rows),parameter_ratio=ratio,single_parameter_ratio=single_ratio,
            compact_file_bytes=checkpoint.stat().st_size,compact_single_file_bytes=single_path.stat().st_size,
            checkpoint_sha256=dense.sha_file(checkpoint),single_sha256=dense.sha_file(single_path))
        m.write(output/"unlabeled.json",[r["bare"] for r in rows])
        # Do not keep a second copy of the model alive while the independent worker loads.
        del model
        gc.collect()
        subprocess.run([sys.executable,"-m","lab.probes.pretrained_edits.context_to_weights_c7_compact",
                        "--cold",str(output)],check=True)
        proof=read(output/"cold.json")
        if proof["state_sha256"]!=state or proof["checkpoint_sha256"]!=report["checkpoint_sha256"]:
            raise RuntimeError("cold provenance mismatch")
        raw_path=output/"cold_logits.tmp.safetensors"
        raw=load_file(str(raw_path),device="cpu")
        root,_,model=small.load_base()
        if m.state_hash(model)!=state:
            raise RuntimeError("replay base state mismatch")
        hashes=read(stage/"hashes.json")
        if set(hashes)!={r["id"] for r in rows}:
            raise ValueError("prior hash cohort mismatch")
        comparisons=[]
        metrics={arm:{"learning":0,"fresh":0} for arm in ("A","B")}
        with torch.inference_mode():
            for i,r in enumerate(rows):
                x,rel,base,_=small.features(model,r["bare"])
                scores,active=dense.apply_head(x,rel,base,reference)
                chosen=int(active[0].argmax()) if active.any() else None
                original=hashes[r["id"]]
                if (chosen!=original["active"] or not torch.equal(active[0],raw["active"][i])
                        or not torch.equal(base[0],raw["base"][i])
                        or m.tensor_sha(base[0])!=original["logits"]["base"]):
                    raise RuntimeError("base/address replay mismatch")
                for arm in small.ARMS:
                    if m.tensor_sha(scores[arm][0])!=original["logits"][arm]:
                        raise RuntimeError("dense frozen replay mismatch: "+r["id"])
                    if chosen is None and not torch.equal(raw[arm][i],raw["base"][i]):
                        raise RuntimeError("inactive output changed")
                    comparisons.append(dict(arm=arm,id=r["id"],**m.compare_logits(scores[arm][0],raw[arm][i])))
                if r.get("batch") and r["family"] in ("learning","fresh"):
                    for arm in ("A","B"):
                        metrics[arm][r["family"]]+=int(raw[arm][i].argmax())==r["labels"][arm]
        if m.state_hash(model)!=state or model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("replay source changed")
        raw_path.unlink()
        equivalent=len(comparisons)==1445 and all(c["passed"] for c in comparisons)
        supported=equivalent and ratio>=100 and single_ratio>=100
        report.update(status="COMPACT30_SUPPORTED" if supported else "COMPACT30_NOT_SUPPORTED",
                      full_logit_equivalence=equivalent,comparisons=len(comparisons),
                      max_abs=max(c["max_abs"] for c in comparisons),new_metrics=metrics,
                      dense_hash_replay=True,cold_base_exact=True,source_unchanged=True,state_unchanged=True)
        m.write(output/"comparisons.json",comparisons)
        m.write(output/"report.json",report)
        print("C2W_COMPACT30_RESULT",json.dumps(report,sort_keys=True),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        m.write(output/"report.json",report)
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--compact10",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.prior,args.compact10,args.out)
