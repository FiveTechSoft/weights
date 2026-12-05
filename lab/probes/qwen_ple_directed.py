"""Gradient-free directed native PLE routing control, conditioned on prefix gate.
Select one expert on discovery only; no semantic specialization or knowledge claim.
"""
import torch

SEED = 20261205
DIRECTIONS = 16
PLACEBOS = 8
PROBE_DOSE = .02
FINAL_DOSE = .045

def margin(data, expert):
    z=data["logits"].reshape(-1,256)[-1].float()
    others=z.clone()
    others[expert]=-torch.inf
    return float(z[expert]-others.topk(8).values[-1])

def selected(data, expert):
    return expert in data["ids"].reshape(-1,8)[-1].tolist()

def choose_expert(base):
    z=base["logits"].reshape(-1,256)[-1].float()
    active=set(base["ids"].reshape(-1,8)[-1].tolist())
    return min((i for i in range(256) if i not in active),key=lambda i:(-float(z[i]),i))

def quantized(old, direction, dose):
    direction=direction.float()
    if not torch.isfinite(direction).all() or direction.norm()==0:
        raise ValueError("invalid direction")
    new=(old+direction*(dose*old.norm()/direction.norm())).to(torch.bfloat16)
    delta=new.float()-old
    if not 0<float(delta.norm()/old.norm())<=.05:
        raise ValueError("zero or over-budget BF16 edit")
    return new,delta

def override(addresses, vector):
    if vector.numel()!=len(addresses)*128:
        raise ValueError("unexpected row layout")
    return {a:x.clone() for a,x in zip(addresses,vector.reshape(-1,128))}

def fit(arm, base, old, addresses):
    expert=choose_expert(base)
    if selected(base,expert):
        raise ValueError("expert already active")
    rng=torch.Generator().manual_seed(SEED)
    q,_=torch.linalg.qr(torch.randn(old.numel(),DIRECTIONS,generator=rng),mode="reduced")
    slopes=[]
    for u in q.T:
        plus,dp=quantized(old,u,PROBE_DOSE)
        minus,dm=quantized(old,-u,PROBE_DOSE)
        distance=float((dp-dm)@u)
        if distance<=0:
            raise ValueError("invalid quantized probe distance")
        slopes.append((margin(arm(override(addresses,plus)),expert)-
                       margin(arm(override(addresses,minus)),expert))/distance)
    direction=q@torch.tensor(slopes)
    if direction.norm()==0:
        return {"status":"zero_sensitivity","expert":expert,"probe_slopes":slopes}
    new,delta=quantized(old,direction,FINAL_DOSE)
    placebos=[]
    metrics=[]
    for _ in range(PLACEBOS):
        p=torch.randn(old.numel(),generator=rng)
        p-=delta*(p@delta)/(delta@delta)
        fake,d=quantized(old,p,float(delta.norm()/old.norm()))
        ratio=float(d.norm()/delta.norm())
        cosine=float((d@delta)/(d.norm()*delta.norm()))
        if not .95<=ratio<=1.05 or abs(cosine)>.1:
            raise ValueError("placebo matching gate failed")
        placebos.append(override(addresses,fake))
        metrics.append({"norm_ratio":ratio,"cosine":cosine})
    return {"status":"compiled","expert":expert,"probe_slopes":slopes,
            "relative_delta":float(delta.norm()/old.norm()),"edit":override(addresses,new),
            "placebos":placebos,"placebo_metrics":metrics}

def evaluate(arm, base, state):
    expert=state["expert"]
    b=margin(base,expert)
    edited=arm(state["edit"])
    controls=[arm(p) for p in state["placebos"]]
    restored=arm({})
    gain=margin(edited,expert)-b
    placebo_gains=[margin(p,expert)-b for p in controls]
    return {"baseline_margin":b,"baseline_selected":selected(base,expert),
            "edit_margin":margin(edited,expert),"edit_selected":selected(edited,expert),
            "gain":gain,"placebo_gains":placebo_gains,
            "placebo_selected_count":sum(selected(p,expert) for p in controls),
            "beats_all_placebos":gain>max(placebo_gains),
            "restored_exact":all(torch.equal(base[k],restored[k]) for k in base),
            "all_arms_exact":all(torch.equal(base[k],x[k]) for x in [edited,*controls] for k in base)}

def self_test():
    old=torch.ones(128)
    direction=torch.randn(128,generator=torch.Generator().manual_seed(7))
    weights=torch.randn(256,128,generator=torch.Generator().manual_seed(8))
    # Deterministic differentiable surrogate with genuine top-8 threshold.
    bias=torch.arange(256).float()*.001
    def arm(rows):
        x=rows.get(5,old.to(torch.bfloat16)).float()
        logits=bias+weights@(x-old)
        return {"logits":logits[None,:],"ids":logits.topk(8).indices[None,:]}
    base=arm({})
    state=fit(arm,base,old,[5])
    assert state["status"]=="compiled"
    result=evaluate(arm,base,state)
    assert result["gain"]>0 and result["restored_exact"]
    print("synthetic directed routing fit and matched placebo tests passed")

if __name__=="__main__":
    self_test()
