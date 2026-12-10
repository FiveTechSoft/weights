"""M2A: actual generated waveforms into frozen Qwen's pre-block layer 5.

Only a bounded acoustic-order feasibility experiment, not general listening.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from engine.modality_bridge import AffineBridge, fit_bridge, sha_file
from engine.repair_patch import model_id
from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_c7_compact as small

LAYER=5
RATE=16000
SAMPLES=4000
FIT_SEED=20261202
TEST_SEED=20261203
PREFIX="The two tones are {} {}."
QUESTIONS=(" Is the first tone low or high? It is"," Is the second tone low or high? It is")
WORDS=("low","high")
COMBOS=((0,0),(0,1),(1,0),(1,1))
TEXT=("The capital of France is","Two plus two equals","The opposite of cold is",
      "The Sun is a","The color of grass is","The largest ocean is",
      "Python lists are","def add(a,b):\n    return","The plural of child is",
      "The Earth orbits the","A triangle has","The chemical symbol for water is",
      "The first month is","The opposite of left is","A dog is an",
      "The author of Hamlet is","The capital of Spain is","The largest planet is",
      "Seven times eight equals","Water freezes at")


def read(path):
    return json.loads(Path(path).read_text())


def file_binding():
    return dict(source_sha256=sha_file(Path(__file__)),target_sha256=m.MODEL_SHA,
                feature="M2A Hann FFT 16 normalized band energies; ordered slot maps",
                layer=LAYER,hook="pre_block_replace_two_slots",visit=0)


def generate(seed):
    rng=np.random.default_rng(seed)
    t=np.arange(SAMPLES,dtype=np.float64)/RATE
    audio=[]
    manifest=[]
    for group in range(24):
        for combo in COMBOS:
            pair=[]
            params=[]
            for kind in combo:
                f=float(rng.uniform(*( (220,380) if kind==0 else (700,1050))))
                amp=float(rng.uniform(.3,.9))
                phase=float(rng.uniform(0,2*np.pi))
                sigma=float(rng.uniform(.005,.04))
                wave=(amp*np.sin(2*np.pi*f*t+phase)+rng.normal(0,sigma,SAMPLES)).astype(np.float32)
                pair.append(wave)
                params.append(dict(frequency=f,amplitude=amp,phase=phase,noise_sigma=sigma))
            audio.append(np.stack(pair))
            manifest.append(dict(group=group,combo=list(combo),parameters=params))
    return np.stack(audio),manifest


def encode(audio):
    if audio.shape[-2:]!=(2,SAMPLES) or audio.dtype!=np.float32 or not np.isfinite(audio).all():
        raise ValueError("invalid waveforms")
    power=np.abs(np.fft.rfft(audio.astype(np.float64)*np.hanning(SAMPLES),axis=-1))**2
    freq=np.fft.rfftfreq(SAMPLES,1/RATE)
    bands=np.stack([power[..., (freq>=125*i)&(freq<125*(i+1))].sum(-1)
                    for i in range(16)],axis=-1)
    total=bands.sum(-1,keepdims=True)
    if np.any(total<=0) or not np.isfinite(bands).all():
        raise ValueError("invalid spectral energy")
    return bands/total


def ids(tok,text):
    return tok.encode(text,add_special_tokens=False)


def layout(tok):
    bare=ids(tok,PREFIX.format("sound","sound"))
    targets={combo:ids(tok,PREFIX.format(*(WORDS[i] for i in combo))) for combo in COMBOS}
    if any(len(x)!=len(bare) for x in targets.values()):
        raise ValueError("prefix token count mismatch")
    slots=[i for i in range(len(bare)) if any(x[i]!=bare[i] for x in targets.values())]
    if len(slots)!=2:
        raise ValueError("expected exactly two replacement slots")
    for combo,x in targets.items():
        for j,pos in enumerate(slots):
            if x[pos]==bare[pos] or tok.decode([x[pos]]).strip()!=WORDS[combo[j]]:
                raise ValueError("slot token alignment")
    queries=[]
    choices=None
    for q in QUESTIONS:
        neutral=PREFIX.format("sound","sound")+q
        x=ids(tok,neutral)
        if x[:len(bare)]!=bare:
            raise ValueError("question changed prefix")
        tokens=[]
        for word in WORDS:
            full=ids(tok,neutral+" "+word)
            if len(full)!=len(x)+1 or full[:-1]!=x:
                raise ValueError("choice token boundary")
            tokens.append(full[-1])
        if choices is not None and choices!=tokens:
            raise ValueError("choice token mismatch")
        choices=tokens
        for combo,desc in targets.items():
            text=PREFIX.format(*(WORDS[i] for i in combo))+q
            y=ids(tok,text)
            if y[:len(bare)]!=desc or y[len(bare):]!=x[len(bare):]:
                raise ValueError("descriptive query alignment")
        queries.append(x)
    return bare,targets,slots,queries,choices


@torch.inference_mode()
def forward(model,tokens,slots=None,patch=None,capture=False):
    x=torch.tensor([tokens],dtype=torch.long)
    block=model.model.layers[LAYER]
    seen=[]
    handle=None
    if patch is not None:
        p=torch.as_tensor(np.asarray(patch),dtype=torch.float32)
        if p.shape!=(2,model.config.hidden_size) or not torch.isfinite(p).all():
            raise ValueError("patch shape")
        def replace(_mod,args,kwargs):
            if args:
                h=args[0].clone()
                h[0,slots]=p.to(h)
                args=(h,*args[1:])
            else:
                h=kwargs["hidden_states"].clone()
                h[0,slots]=p.to(h)
                kwargs={**kwargs,"hidden_states":h}
            seen.append(1)
            return args,kwargs
        handle=block.register_forward_pre_hook(replace,with_kwargs=True)
    try:
        o=model(input_ids=x,attention_mask=torch.ones_like(x),position_ids=torch.arange(x.shape[1]).unsqueeze(0),
                use_cache=False,output_hidden_states=capture,return_dict=True)
    finally:
        if handle is not None:
            handle.remove()
    if patch is not None and len(seen)!=1:
        raise RuntimeError("expected exactly one physical layer visit")
    logits=o.logits[0,-1].float()
    if not torch.isfinite(logits).all():
        raise RuntimeError("nonfinite logits")
    if capture:
        return logits,o.hidden_states[LAYER][0,slots].detach().double().cpu().numpy().copy()
    return logits


def record(logits,choices):
    return dict(top=int(logits.argmax()),sha256=m.tensor_sha(logits),
                choice_logits=[float(logits[i]) for i in choices])


def save_bridge(path,bridge):
    return bridge.save(path)


def fit(model,tok,out,train,manifest,binding):
    _,targets,slots,_,_=layout(tok)
    text_states={k:forward(model,v,slots=slots,capture=True)[1] for k,v in targets.items()}
    y=np.stack([text_states[tuple(r["combo"])] for r in manifest])
    x=encode(train)
    groups=[r["group"] for r in manifest]
    tr=np.flatnonzero(np.asarray(groups)<18)
    rng=np.random.default_rng(FIT_SEED)
    perm=rng.permutation(len(tr))
    if np.array_equal(perm,np.arange(len(tr))):
        perm=np.roll(perm,1)
    records={}
    hashes={}
    for j in range(2):
        a,b=x[:,j],y[:,j]
        bridge,report=fit_bridge(a,b,groups,list(range(18)),list(range(18,24)),binding,
                                 method="ridge",reg_lambda=1e-3,seed=FIT_SEED)
        wrong_y=b.copy()
        wrong_y[tr]=b[tr][perm]
        wrong,_=fit_bridge(a,wrong_y,groups,list(range(18)),list(range(18,24)),binding,
                          method="ridge",reg_lambda=1e-3,seed=FIT_SEED)
        # Match the control construction used by fit_bridge: same seeded
        # permutation draw, then Gaussian matrix with the candidate norm.
        control_rng=np.random.default_rng(FIT_SEED)
        control_rng.permutation(len(tr))
        p=bridge._p
        w=control_rng.normal(size=p["W"].shape)
        w*=np.linalg.norm(p["W"])/np.linalg.norm(w)
        random_p=dict(W=w,b=p["target_mean"]-p["source_mean"]@w,
                      source_mean=p["source_mean"],target_mean=p["target_mean"])
        # Random is explicitly a control, never claimed to have been fitted.
        random=AffineBridge(random_p,bridge.manifest)
        for arm,obj in (("bridge",bridge),("wrong",wrong),("random",random)):
            name=f"{arm}-{j}.npz"
            hashes[name]=save_bridge(out/name,obj)
        records[str(j)]=report
    return records,hashes


def cold(out):
    m.setup()
    b=read(out/"binding.json")
    if b["interface"]!=file_binding():
        raise ValueError("encoder identity")
    for name,digest in b["files"].items():
        if sha_file(out/name)!=digest:
            raise ValueError("cold file mismatch: "+name)
    root,tok,model=small.load_base()
    state=m.state_hash(model)
    if state!=b["base_state_sha256"] or model_id(root)!=m.MODEL_SHA:
        raise ValueError("cold model mismatch")
    _,_,slots,queries,choices=layout(tok)
    if read(out/"queries.json")!=dict(slots=slots,queries=queries,choices=choices):
        raise ValueError("cold query mismatch")
    audio=np.load(out/"audio.npy",allow_pickle=False)
    if audio.shape!=(96,2,SAMPLES):
        raise ValueError("test waveforms denominator")
    features=encode(audio)
    bridges={}
    for arm in ("bridge","wrong","random"):
        bridges[arm]=[AffineBridge.load(out/f"{arm}-{j}.npz",
                expected_sha256=b["files"][f"{arm}-{j}.npz"],binding=b["interface"]) for j in range(2)]
    def patch(arm,f):
        return np.stack([obj.apply(f[j:j+1],binding=b["interface"])[0] for j,obj in enumerate(bridges[arm])])
    text_ids=[ids(tok,t) for t in TEXT]
    before=[m.tensor_sha(forward(model,t)) for t in text_ids]
    base=[record(forward(model,q),choices) for q in queries]
    rows=[]
    for f in features:
        patches={arm:patch(arm,f) for arm in bridges}
        patches["swapped"]=patch("bridge",f[::-1])
        for j,q in enumerate(queries):
            rec=dict(base=base[j])
            for arm,p in patches.items():
                rec[arm]=record(forward(model,q,slots,p),choices)
            rows.append(rec)
    after=[m.tensor_sha(forward(model,t)) for t in text_ids]
    if (m.state_hash(model)!=state or model_id(root)!=m.MODEL_SHA
            or any(sha_file(out/n)!=d for n,d in b["files"].items())):
        raise RuntimeError("cold source changed")
    m.write(out/"cold.json",dict(rows=rows,state_sha256=state,text_before=before,text_after=after,
                                 source_unchanged=True))
    print("M2A_COLD",len(rows),sum(a==b for a,b in zip(before,after,strict=True)),flush=True)


def oracle(model,tok,manifest):
    _,_,slots,queries,choices=layout(tok)
    result={}
    for combo in COMBOS:
        for j,q in enumerate(QUESTIONS):
            tokens=ids(tok,PREFIX.format(*(WORDS[i] for i in combo))+q)
            exact,hidden=forward(model,tokens,slots=slots,capture=True)
            result[(combo,j)]=dict(text_oracle=record(exact,choices),
                                    slot_oracle=record(forward(model,queries[j],slots,hidden),choices))
    return [result[(tuple(r["combo"]),j)] for r in manifest for j in range(2)]


def score(rows,manifest,choices):
    arms=("base","bridge","wrong","random","swapped","text_oracle","slot_oracle")
    totals={a:dict(hits=0,restricted_hits=0,rows=0,question_hits=[0,0],question_rows=[0,0]) for a in arms}
    for i,(r,p) in enumerate(zip((r for r in manifest for _ in range(2)),rows,strict=True)):
        j=i%2
        combo=r["combo"]
        for a in arms:
            if a=="swapped" and combo[0]==combo[1]:
                continue
            target=combo[1-j] if a=="swapped" else combo[j]
            rec=p[a]
            t=totals[a]
            hit=rec["top"]==choices[target]
            margin=rec["choice_logits"][target]-rec["choice_logits"][1-target]
            t["hits"]+=hit
            t["restricted_hits"]+=margin>0
            t["rows"]+=1
            t["question_hits"][j]+=hit
            t["question_rows"][j]+=1
    for t in totals.values():
        t["accuracy"]=t["hits"]/t["rows"]
        t["restricted_accuracy"]=t["restricted_hits"]/t["rows"]
        t["question_accuracy"]=[h/n for h,n in zip(t["question_hits"],t["question_rows"],strict=True)]
    return totals


def run(out):
    m.setup()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="INCONCLUSIVE",gradient_steps=0,weights_written=False,
                scope="generated two-tone waveforms, frozen spectral encoder, pre-block layer 5")
    try:
        binding=file_binding()
        root,tok,model=small.load_base()
        state=m.state_hash(model)
        _,_,slots,queries,choices=layout(tok)
        train,train_manifest=generate(FIT_SEED)
        test,test_manifest=generate(TEST_SEED)
        if len(train_manifest)!=96 or len(test_manifest)!=96:
            raise ValueError("recording denominator")
        train_hash={hashlib.sha256(a.tobytes()).hexdigest() for a in train}
        test_hash={hashlib.sha256(a.tobytes()).hexdigest() for a in test}
        if len(train_hash)!=96 or len(test_hash)!=96 or train_hash&test_hash:
            raise ValueError("recording overlap")
        d=out/"cold_inputs"
        d.mkdir()
        geometry,hashes=fit(model,tok,d,train,train_manifest,binding)
        if m.state_hash(model)!=state or model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("fit changed base")
        np.save(d/"audio.npy",test,allow_pickle=False)
        m.write(d/"queries.json",dict(slots=slots,queries=queries,choices=choices))
        hashes.update({n:sha_file(d/n) for n in ("audio.npy","queries.json")})
        m.write(d/"binding.json",dict(interface=binding,base_state_sha256=state,files=hashes,
                                      control_roles={"wrong":"shuffled fit pairs","random":"matched Frobenius norm; not fitted"}))
        np.save(out/"calibration_audio.npy",train,allow_pickle=False)
        m.write(out/"cohort.json",dict(calibration_seed=FIT_SEED,test_seed=TEST_SEED,
            calibration=train_manifest,test=test_manifest,calibration_audio_sha256=sha_file(out/"calibration_audio.npy"),
            test_audio_sha256=hashes["audio.npy"]))
        m.write(out/"geometry.json",geometry)
        del model
        gc.collect()
        subprocess.run([sys.executable,"-m","lab.probes.modality_bridge.run_m2a","--cold",str(d)],check=True)
        proof=read(d/"cold.json")
        if len(proof["rows"])!=192 or proof["state_sha256"]!=state or not proof["source_unchanged"]:
            raise ValueError("cold proof mismatch")
        root,tok,model=small.load_base()
        if m.state_hash(model)!=state:
            raise ValueError("oracle base state")
        actual=[{**a,**b} for a,b in zip(proof["rows"],oracle(model,tok,test_manifest),strict=True)]
        if (m.state_hash(model)!=state or model_id(root)!=m.MODEL_SHA or file_binding()!=binding
                or any(sha_file(d/n)!=h for n,h in hashes.items())):
            raise RuntimeError("oracle source changed")
        metrics=score(actual,test_manifest,choices)
        if any(metrics[a]["rows"]!=(96 if a=="swapped" else 192) for a in metrics):
            raise ValueError("metric denominator")
        text_exact=sum(a==b for a,b in zip(proof["text_before"],proof["text_after"],strict=True))
        hit=metrics["bridge"]["accuracy"]
        # Swapped must predict the reversed target AND originally predict
        # the original target on the same opposite-order question.
        flips=sum(r["bridge"]["top"]==choices[combo[j]] and
                  r["swapped"]["top"]==choices[combo[1-j]]
                  for i,r in enumerate(actual)
                  for combo in [test_manifest[i//2]["combo"]]
                  for j in [i%2] if combo[0]!=combo[1])
        gates=dict(text_oracle=metrics["text_oracle"]["accuracy"]>=.85,
                   slot_oracle=metrics["slot_oracle"]["accuracy"]>=.75,
                   bridge=hit>=.75,over_base=hit-metrics["base"]["accuracy"]>=.20,
                   over_wrong=hit-metrics["wrong"]["accuracy"]>=.20,
                   over_random=hit-metrics["random"]["accuracy"]>=.20,
                   per_question=min(metrics["bridge"]["question_accuracy"])>=.70,
                   order_flip=flips/96>=.70,
                   text_preservation=text_exact==len(proof["text_before"])==20)
        report.update(status="M2A_SUPPORTED" if all(gates.values()) else "M2A_NOT_SUPPORTED",
                      gates=gates,metrics=metrics,paired_order_flips=flips,order_rows=96,
                      text_exact=text_exact,base_state_sha256=state,source_unchanged=True,
                      adapter_hashes=hashes,geometry=geometry)
        m.write(out/"evaluation.json",actual)
        m.write(out/"report.json",report)
        print("M2A_RESULT",json.dumps({k:v for k,v in report.items() if k!="geometry"},sort_keys=True),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        m.write(out/"report.json",report)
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
