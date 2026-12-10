"""C1: conditional prefix/suffix attention decomposition, read-only."""
import argparse
from pathlib import Path
import numpy as np


def decompose(prob, values, n_prefix, observed):
    """prob [query heads, sequence]; values [KV heads, sequence, head dim]."""
    prob,values,observed=(np.asarray(a,dtype=np.float64) for a in (prob,values,observed))
    if (prob.ndim!=2 or values.ndim!=3 or not 0<n_prefix<prob.shape[1]
            or not values.shape[0] or prob.shape[0]%values.shape[0]
            or values.shape[1]!=prob.shape[1]
            or observed.shape!=(prob.shape[0]*values.shape[2],)
            or not all(np.isfinite(a).all() for a in (prob,values,observed))
            or np.any(prob<0) or not np.allclose(prob.sum(1),1,atol=1e-6,rtol=0)):
        raise ValueError("invalid native attention capture")
    prob=prob/prob.sum(1,keepdims=True)
    values=np.repeat(values,prob.shape[0]//values.shape[0],axis=0)
    p=prob[:,:n_prefix].sum(1)
    s=prob[:,n_prefix:].sum(1)
    if np.any(p<=0) or np.any(s<=0):
        raise ValueError("zero conditional mass")
    op=np.einsum("ht,htd->hd",prob[:,:n_prefix],values[:,:n_prefix])/p[:,None]
    os=np.einsum("ht,htd->hd",prob[:,n_prefix:],values[:,n_prefix:])/s[:,None]
    explicit=p[:,None]*(op-os)
    full=np.einsum("ht,htd->hd",prob,values).ravel()
    reconstructed=(os+explicit).ravel()
    if not np.allclose(full,reconstructed,atol=1e-10,rtol=1e-10):
        raise ValueError("conditional decomposition mismatch")
    if not np.allclose(full,observed,atol=1e-4,rtol=1e-5):
        raise ValueError("native attention reconstruction mismatch")
    return full,explicit.ravel(),os.ravel(),dict(prefix_mass=p.tolist(),
                max_abs=float(np.max(np.abs(full-observed))))


def contrast(a,b):
    total,e,s=(x-y for x,y in zip(a[:3],b[:3]))
    if not np.allclose(total,e+s,atol=1e-10,rtol=1e-10):
        raise ValueError("contrast decomposition mismatch")
    nt,ne,ns=(float(np.linalg.norm(x)) for x in (total,e,s))
    return dict(total_norm=nt,prefix_norm=ne,suffix_norm=ns,
                prefix_relative=ne/nt if nt else None,suffix_relative=ns/nt if nt else None,
                cosine=float(e@s)/(ne*ns) if ne and ns else None,
                prefix_projection=float(e@total)/(nt*nt) if nt else None,
                suffix_projection=float(s@total)/(nt*nt) if nt else None), (e,s)


def transport(x,y):
    norm=np.linalg.norm(y)
    return float(np.linalg.norm(x-y)/norm) if norm else None


def self_test():
    p=np.array([[.25,.25,.5],[.5,.25,.25]])
    v=np.array([[[1.,2.],[3.,4.],[5.,6.]]])
    observed=np.einsum("ht,htd->hd",p,np.repeat(v,2,axis=0)).ravel()
    d=decompose(p,v,1,observed)
    assert np.allclose(d[0],observed)
    assert np.allclose(d[1]+d[2],observed)
    r,_=contrast(d,d)
    assert r["total_norm"]==0 and r["prefix_relative"] is None
    try:
        decompose(p*2,v,1,observed)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid probabilities accepted")
    print("C2W_C1_SELF_TEST PASS")


def capture(model,row,arm,m):
    import torch
    ids=row["inputs"][arm]
    prefix=len(row["prefix_ids"][arm])
    layers=model.model.layers
    values,observed,handles={},{},[]
    def collect(store,i,pre=False):
        def hook(_module,args,output=None):
            value=args[0][0,-1] if pre else output[0]
            if i in store:
                raise RuntimeError("duplicate hook")
            store[i]=value.detach().cpu().double().numpy().copy()
        return hook
    try:
        for i,block in enumerate(layers):
            handles.append(block.self_attn.v_proj.register_forward_hook(collect(values,i)))
            handles.append(block.self_attn.o_proj.register_forward_pre_hook(collect(observed,i,True)))
        with torch.inference_mode():
            x=m.tensors(ids,m.device(model))
            out=model(input_ids=x,attention_mask=torch.ones_like(x),
                      position_ids=m.positions(len(ids),dev=m.device(model)),use_cache=False,
                      output_attentions=True,return_dict=True)
        if out.attentions is None or len(out.attentions)!=24 or len(values)!=24 or len(observed)!=24:
            raise RuntimeError("native attention capture missing")
        kv=model.config.num_key_value_heads
        heads=model.config.num_attention_heads
        dim=getattr(model.config,"head_dim",None) or model.config.hidden_size//heads
        result=[]
        for i,weights in enumerate(out.attentions):
            if tuple(weights.shape)!=(1,heads,len(ids),len(ids)):
                raise ValueError("native attention shape mismatch")
            v=values[i].reshape(len(ids),kv,dim).transpose(1,0,2)
            result.append(decompose(weights[0,:,-1,:].detach().cpu().double().numpy(),
                                    v,prefix,observed[i]))
        return result
    finally:
        for handle in handles:
            handle.remove()


def run(output):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from engine.repair_patch import model_id
    from lab.probes.pretrained_edits import context_to_weights as m
    from lab.probes.pretrained_edits import context_to_weights_a3 as a
    import statistics
    m.setup()
    if output.exists():
        raise FileExistsError(output)
    root=Path(snapshot_download(m.MODEL,revision=m.REVISION,
                                allow_patterns=["*.safetensors","*.json","*.txt"]))
    if model_id(root)!=m.MODEL_SHA:
        raise ValueError("model fingerprint mismatch")
    tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
    fixture=m.fixture(tok)
    if m.sha(fixture)!=a.FIXTURE_SHA:
        raise ValueError("fixture mismatch")
    model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
    if (model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24
            or next(model.parameters()).dtype!=torch.float32 or m.device(model).type!="cpu"):
        raise ValueError("model configuration mismatch")
    original=m.state_hash(model)
    rows=[r for r in fixture if r["template"] in m.LEARNING]
    recon,contrasts,components=[],[],{}
    pairs=(("A","neutral"),("B","neutral"),("A","bare"),("B","bare"))
    for row in rows:
        captures={arm:capture(model,row,arm,m) for arm in ("bare","A","B","neutral")}
        for arm,c in captures.items():
            recon.extend(dict(id=row["id"],arm=arm,layer=i,**v[3]) for i,v in enumerate(c))
        for arm,ref in pairs:
            for i,(left,right) in enumerate(zip(captures[arm],captures[ref])):
                result,comp=contrast(left,right)
                contrasts.append(dict(id=row["id"],arm=arm,reference=ref,layer=i,**result))
                components[(row["entity"],row["template"],arm,ref,i)]=comp
        print("C2W_C1_ROW",row["id"],flush=True)
    if len(recon)!=1920 or len(contrasts)!=1920:
        raise ValueError("incomplete diagnostic")
    if m.state_hash(model)!=original or model_id(root)!=m.MODEL_SHA:
        raise RuntimeError("model/source modified")
    summary=[]
    for arm,ref in pairs:
        for i in range(24):
            group=[r for r in contrasts if r["arm"]==arm and r["reference"]==ref and r["layer"]==i]
            by_template={t:[np.stack([components[(e,t,arm,ref,i)][k] for e,_,_ in m.FACTS])
                            for k in (0,1)] for t in m.LEARNING}
            med={}
            for key in ("prefix_relative","suffix_relative","cosine","prefix_projection","suffix_projection"):
                vals=[r[key] for r in group if r[key] is not None]
                med[key]=statistics.median(vals) if vals else None
            summary.append(dict(arm=arm,reference=ref,layer=i,medians=med,
                 prefix_transport=transport(by_template["L1"][0],by_template["L2"][0]),
                 suffix_transport=transport(by_template["L1"][1],by_template["L2"][1]),
                 prefix_reverse_transport=transport(by_template["L2"][0],by_template["L1"][0]),
                 suffix_reverse_transport=transport(by_template["L2"][1],by_template["L1"][1])))
    report=dict(protocol="c2w-c1-v1",status="DIAGNOSTIC_ONLY",source_sha256=m.MODEL_SHA,
                fixture_sha256=a.FIXTURE_SHA,state_sha256=original,source_unchanged=True,
                state_unchanged=True,weights_edited=False,behavior_evaluated=False,
                reconstruction_count=len(recon),max_abs=max(r["max_abs"] for r in recon),
                reconstruction=recon,contrasts=contrasts,summary=summary)
    output.parent.mkdir(parents=True,exist_ok=True)
    m.write(output,report)
    for arm,ref in pairs:
        group=[r for r in summary if r["arm"]==arm and r["reference"]==ref]
        print("C2W_C1_MEDIANS",arm,ref,{k:statistics.median(v[k] for v in group if v[k] is not None)
              for k in ("prefix_transport","suffix_transport")},flush=True)
    print("C2W_C1_RESULT",report["status"],len(recon),len(contrasts),report["max_abs"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.output:
        run(args.output)
    else:
        parser.error("provide --self-test or --output")


if __name__=="__main__":
    main()
