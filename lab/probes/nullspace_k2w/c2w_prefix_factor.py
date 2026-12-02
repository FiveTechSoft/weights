"""Factor context residual from prefix visibility at fixed Qwen block 8."""
import argparse
from pathlib import Path

import torch

from engine.repair_patch import model_id
from lab.probes.nullspace_k2w import c2w_multislot as m


def block_prefix(mask, prefix, length):
    if (mask is None or mask.ndim != 4 or mask.shape[-2:] != (length, length)
            or not mask.is_floating_point() or not 0 < prefix < length):
        raise ValueError("expected full additive causal mask")
    result = mask.clone()
    result[..., prefix:, :prefix] = torch.finfo(mask.dtype).min
    return result


@torch.no_grad()
def forward(model, ids, *, offset=0, suffix=None, prefix=0, blocked=False):
    captured, visited, handles = [], [], []
    def hook(_module, _args, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[0].detach().clone())
        if suffix is not None:
            if suffix.shape != h[0, prefix:].shape or suffix.dtype != h.dtype:
                raise ValueError("suffix replacement shape or dtype")
            v = h.clone()
            v[0, prefix:] = suffix
            return (v, *out[1:]) if isinstance(out, tuple) else v
    def mask_hook(layer):
        def apply(_module, args, kwargs):
            visited.append(layer)
            kw = dict(kwargs)
            kw["attention_mask"] = block_prefix(kw.get("attention_mask"), prefix, len(ids))
            return args, kw
        return apply
    handles.append(model.model.layers[m.LAYER].register_forward_hook(hook))
    try:
        if blocked:
            for layer in range(m.LAYER+1, 24):
                handles.append(model.model.layers[layer].self_attn.register_forward_pre_hook(
                    mask_hook(layer), with_kwargs=True))
        x = torch.tensor([ids], dtype=torch.long)
        pos = torch.arange(offset, offset+len(ids)).unsqueeze(0)
        z = model(input_ids=x, attention_mask=torch.ones_like(x), position_ids=pos,
                  use_cache=False).logits[0, -1].float()
    finally:
        for h in handles:
            h.remove()
    if len(captured) != 1 or visited != (list(range(9,24)) if blocked else []):
        raise RuntimeError("unexpected layer or attention visits")
    if not torch.isfinite(z).all() or not torch.isfinite(captured[0]).all():
        raise ValueError("nonfinite forward")
    return z.clone(), captured[0]


def parity(a,b,exact=False):
    err = float((a-b).abs().max())
    same = int(a.argmax()) == int(b.argmax())
    return dict(max_abs=err, same_top1=same,
                passed=bool(torch.equal(a,b)) if exact else same and err <= .001)


def self_test():
    mask = torch.zeros(1,1,6,6)
    mask[...,torch.triu(torch.ones(6,6,dtype=torch.bool),diagonal=1)] = torch.finfo(mask.dtype).min
    original = mask.clone()
    edited = block_prefix(mask,2,6)
    assert torch.equal(mask,original)
    assert torch.equal(edited[...,:2,:],original[...,:2,:])
    assert torch.equal(edited[...,2:,2:],original[...,2:,2:])
    assert (edited[...,2:,:2]==torch.finfo(mask.dtype).min).all()
    assert parity(torch.tensor([0.,1.]),torch.tensor([0.,1.]),True)["passed"]
    assert not parity(torch.tensor([0.,1.]),torch.tensor([0.,1.01]))["passed"]
    print("C2W_PREFIX_FACTOR_SELF_TEST PASS")


@torch.no_grad()
def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(m.SEED)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True,exist_ok=False)
    report = dict(protocol="c2w-prefix-factor-v1",status="INCONCLUSIVE",layer=m.LAYER,
                  revision=m.REVISION,source_sha256=m.SOURCE,gradient_steps=0,
                  weights_written=False,sealed_confirmation=False)
    def save(phase):
        report["phase"] = phase
        m.write(output/"report.json",report)
    try:
        save("source")
        root = Path(snapshot_download(m.MODEL,revision=m.REVISION,
                         allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root)!=m.SOURCE:
            raise ValueError("source fingerprint")
        tok = AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
        rows,_ = m.fixture(tok)
        m.write(output/"manifest.json",rows)
        model = AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                     trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24:
            raise ValueError("recipient configuration")
        model.requires_grad_(False)
        state = m.digest(model)
        arms, checks = {}, {}
        save("factor")
        for r in rows:
            rid = r["id"]
            bare,_ = forward(model,r["ids"])
            for w in ("A","B"):
                ids = r["teachers"][w]
                p = len(ids)-len(r["ids"])
                if p<=0 or ids[p:]!=r["ids"]:
                    raise ValueError("unaligned suffix")
                shifted,hb = forward(model,r["ids"],offset=p)
                teacher,ht = forward(model,ids)
                t = ht[p:].contiguous()
                tf,_ = forward(model,ids,suffix=t,prefix=p)
                tb,_ = forward(model,ids,suffix=t,prefix=p,blocked=True)
                bf,_ = forward(model,ids,suffix=hb,prefix=p)
                bb,_ = forward(model,ids,suffix=hb,prefix=p,blocked=True)
                ts,_ = forward(model,r["ids"],offset=p,suffix=t)
                checks.setdefault(w,{})[rid] = dict(
                    teacher_exact=parity(teacher,tf,True),
                    position_shift=parity(bare,shifted),
                    bare_mask=parity(shifted,bb),
                    teacher_mask=parity(ts,tb))
                for name,z in dict(base=bare,bare_offset=shifted,teacher=teacher,
                                   teacher_full=tf,teacher_blocked=tb,bare_full=bf,
                                   bare_blocked=bb,teacher_suffix_only=ts).items():
                    arms.setdefault(w,{}).setdefault(name,{})[rid] = m.score(z,r["labels"][w])
        metrics = {w:m.summarize(rows,s) for w,s in arms.items()}
        gates, parity_summary = {}, {}
        for w,records in checks.items():
            parity_summary[w] = {}
            for name in ("teacher_exact","position_shift","bare_mask","teacher_mask"):
                rr = [v[name] for v in records.values()]
                parity_summary[w][name] = dict(passed=sum(v["passed"] for v in rr),
                    total=len(rr),max_abs=max(v["max_abs"] for v in rr))
            full = metrics[w]["teacher_full"]["unseen"]["hits"]
            blocked = metrics[w]["teacher_blocked"]["unseen"]["hits"]
            gates[w+"_teacher"] = full>=14
            gates[w+"_blocked"] = blocked<=4
            gates[w+"_loss"] = full-blocked>=10
        parity_ok = all(v["passed"]==v["total"] for r in parity_summary.values() for v in r.values())
        if m.digest(model)!=state or model_id(root)!=m.SOURCE:
            raise RuntimeError("model/source changed")
        m.write(output/"oracle.json",arms)
        m.write(output/"parity.json",checks)
        status = ("PREFIX_ACCESS_NECESSARY_IN_TEST" if all(gates.values()) else
                  "PREFIX_DEPENDENCE_NOT_ESTABLISHED") if parity_ok else "INCONCLUSIVE"
        report.update(status=status,metrics=metrics,gates=gates,parity=parity_summary,
                      source_unchanged=True,state_unchanged=True,model_state_sha256=state,
                      parity_pass=parity_ok)
        save("complete")
        print("C2W_PREFIX_FACTOR_RESULT",status,metrics,gates,parity_summary,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.output:
        run(a.output)
    else:
        p.error("provide --self-test or --output")
