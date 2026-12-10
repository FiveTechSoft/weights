"""C2W C0: offline representability and cross-template transport diagnostic.

Read-only analysis of the sealed A12 acquisition archives. No model load,
gradients, hooks, checkpoint writes, D1/D2 or H1-H4 scoring. See C2W_C0_PLAN.md.
"""
import argparse
from pathlib import Path
import numpy as np


def relative_error(pred, target):
    scale = np.linalg.norm(target)
    return float(np.linalg.norm(pred-target)/scale) if scale > 0 else None


def analyze(x, y, x_test, y_test):
    """Samples are rows; learn a fixed linear map, without materializing it."""
    x,y,x_test,y_test = (np.asarray(z,dtype=np.float64) for z in (x,y,x_test,y_test))
    if (any(z.ndim != 2 or not np.isfinite(z).all() for z in (x,y,x_test,y_test))
            or len(x)!=len(y) or len(x_test)!=len(y_test)
            or x.shape[1]!=x_test.shape[1] or y.shape[1]!=y_test.shape[1]
            or not len(x) or not len(x_test)):
        raise ValueError("invalid cohort")
    u,s,vt=np.linalg.svd(x,full_matrices=False)
    keep=s>1e-8*s[0] if s[0]>0 else np.zeros_like(s,dtype=bool)
    u,s,vt=u[:,keep],s[keep],vt[keep]
    # Minimum attainable training error for an unconstrained linear map at this cutoff.
    projected=u@(u.T@y)
    # Fixed ridge: penalize large maps; no tuning on the test template.
    lam=0.01*float(np.mean(np.sum(x*x,axis=1)))
    inv=s/(s*s+lam)
    factors=inv[:,None]*(u.T@y)
    train=(x@vt.T)@factors
    pred=(x_test@vt.T)@factors
    span=x_test@vt.T@vt
    target_s=np.linalg.svd(y,compute_uv=False)
    energy=np.sum(target_s**2)
    return dict(rank=int(len(s)),singular_values=s.tolist(),
                target_singular_values=target_s.tolist(),
                target_rank1_error=float(np.sqrt(np.sum(target_s[1:]**2)/energy)) if energy else None,
                cutoff_train_floor=relative_error(projected,y),
                ridge_train_error=relative_error(train,y),
                ridge_cross_template_error=relative_error(pred,y_test),
                same_entity_target_error=relative_error(y,y_test),
                mean_target_error=relative_error(np.broadcast_to(y.mean(axis=0),y_test.shape),y_test),
                test_key_outside_train_span=relative_error(span,x_test),
                ridge_lambda=lam,
                ridge_map_frobenius=float(np.linalg.norm(factors)))


def self_test():
    x=np.eye(3)
    y=np.array([[1.,0.],[0.,1.],[2.,-1.]])
    r=analyze(x,y,x,y)
    assert r["rank"]==3 and r["cutoff_train_floor"]<1e-12
    assert r["ridge_cross_template_error"]<.02 and r["test_key_outside_train_span"]<1e-12
    x=np.array([[1.,0.],[1.,0.]])
    y=np.array([[1.],[-1.]])
    r=analyze(x,y,np.array([[0.,1.],[0.,1.]]),y)
    assert abs(r["cutoff_train_floor"]-1)<1e-12
    assert abs(r["test_key_outside_train_span"]-1)<1e-12
    assert abs(r["ridge_cross_template_error"]-1)<1e-12
    r=analyze(np.zeros((2,2)),y,np.zeros((2,2)),y)
    assert r["rank"]==0 and r["test_key_outside_train_span"] is None
    try:
        analyze(np.array([[np.nan]]),np.ones((1,1)),np.ones((1,1)),np.ones((1,1)))
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite cohort accepted")
    print("C2W_C0_SELF_TEST PASS")


def audit_cpu_replication(root,m,a):
    """Separate provenance for a fresh CPU A12 run, never the original CUDA seal."""
    import hashlib
    manifest,report,cache=(a.read(root/name) for name in
                           ("manifest.json","report.json","cache_manifest.json"))
    fixture=manifest["fixture"]
    if (m.sha(fixture)!=a.FIXTURE_SHA or m.sha(manifest)!=report["manifest_sha256"]
            or manifest["code_sha256"]!=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            or manifest["model"]!=m.MODEL or manifest["revision"]!=m.REVISION
            or manifest["expected_model_sha256"]!=m.MODEL_SHA
            or report["source_sha256"]!=m.MODEL_SHA or report["device"]!="cpu"
            or report["status"]!="A12_SUPPORTED" or report["a1"]!="SUPPORTED"
            or report["a2"]!="SUPPORTED" or report["layers"]!=24
            or not report["source_unchanged"] or not report["state_unchanged"]):
        raise ValueError("fresh CPU replication provenance or acquisition gate failed")
    records=a.read(root/"evaluation.json")
    expected_scored={r["id"] for r in fixture if r["template"] in m.SCORED}
    if (len(records)!=60 or {r["id"] for r in records}!=expected_scored
            or m.summarize_acquisition(records)!=report["A1"]):
        raise ValueError("fresh CPU acquisition evidence mismatch")
    ids={r["id"] for r in fixture if r["template"] in m.LEARNING}
    expected={(i,arm) for i in ids for arm in ("bare","A","B","neutral")}
    entries={(e["id"],e["arm"]):e for e in cache["archives"]}
    pairs=cache["pairs"]
    if (len(cache["archives"])!=80 or set(entries)!=expected
            or len(pairs)!=60 or {(p["id"],p["arm"]) for p in pairs}
                !={(i,arm) for i in ids for arm in ("A","B","neutral")}
            or not all(p["passed"] and p["identical_greedy"] for p in pairs)):
        raise ValueError("fresh CPU replay evidence mismatch")
    return fixture,report,entries


def run(root,output,cpu_replication=False):
    from lab.probes.pretrained_edits import context_to_weights as m
    from lab.probes.pretrained_edits import context_to_weights_a3 as a
    fixture,old,entries=(audit_cpu_replication(root,m,a) if cpu_replication else a.audit_a12(root))
    order=[e for e,_,_ in m.FACTS]
    templates=tuple(m.LEARNING)
    if set(templates)!={"L1","L2"} or len(order)!=10 or len(set(order))!=10:
        raise ValueError("unexpected acquisition split")
    rows={(r["entity"],r["template"]):r["id"] for r in fixture if r["template"] in templates}
    if set(rows)!={(e,t) for e in order for t in templates}:
        raise ValueError("unexpected cohort")
    caps={(e,t,arm):a.load_archive(root,entries[(rows[e,t],arm)])
          for e in order for t in templates for arm in ("bare","A","B","neutral")}

    def vectors(t,arm,key):
        return np.stack([caps[e,t,arm][key].double().numpy() for e in order])

    results=[]
    for layer in range(24):
        prefix=f"layer.{layer}."
        for source in ("A","B"):
            for target_kind,ref in (("context_total","bare"),("fact_contrast","neutral")):
                for key in ("attention","residual"):
                    for train,test in (("L1","L2"),("L2","L1")):
                        x=vectors(train,"bare",prefix+"mlp_key")
                        xt=vectors(test,"bare",prefix+"mlp_key")
                        y=vectors(train,source,prefix+key)-vectors(train,ref,prefix+key)
                        yt=vectors(test,source,prefix+key)-vectors(test,ref,prefix+key)
                        results.append(dict(layer=layer,world=source,target_kind=target_kind,
                                            signal=key,train=train,test=test,
                                            **analyze(x,y,xt,yt)))
    if len(results)!=384:
        raise AssertionError("incomplete diagnostic grid")
    report=dict(protocol="c2w-c0-offline-v1",status="DIAGNOSTIC_ONLY",
                provenance="fresh_cpu_a12" if cpu_replication else "original_cuda_a12",
                manifest_sha256=old["manifest_sha256"],fixture_sha256=a.FIXTURE_SHA,
                source_report_sha256=m.sha(old),
                source_cache_manifest_sha256=m.sha(a.read(root/"cache_manifest.json")),
                original_state_sha256=old["state_sha256_before"],verified_archives=len(caps),
                model_loaded=False,weights_edited=False,behavior_evaluated=False,
                final_holdout_evaluated=False,results=results)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    m.write(output,report)
    print("C2W_C0_RESULT",report["status"],len(results),output,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--cpu-replication",action="store_true")
    parser.add_argument("--a12-run",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.a12_run and args.output:
        run(args.a12_run,args.output,args.cpu_replication)
    else:
        parser.error("use --self-test or provide --a12-run and --output")


if __name__=="__main__":
    main()
