"""Preregistered W2/W3 cross-family pilot. No gradients, no tuning on targets.
See IMPRINT_REAL_PILOT_PLAN.md. Run from repository root with -m.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import time
import unicodedata
import zipfile
import io

import numpy as np
import torch

from engine.imprint_alignment import fit_alignment, paired_layers
from engine.imprint_capture import subject_position, capture_layer
from engine.imprint_trajectory import apply_trajectory, restore_trajectory
from engine.imprint_subspace import projected_state
from engine.repair_patch import model_id

SEED = 20261201
DONOR = ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71")
RECIPIENT = ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987")
DATA = ("wangzn2001/counteract", "0c1001607631cec05c546d0e15e347ef09a29615")
DATA_HASH = "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"


def digest(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def completion(tok, text, answer):
    a = tok.encode("\n"+text, add_special_tokens=False)
    b = tok.encode("\n"+text+" "+answer, add_special_tokens=False)
    if 0 < len(a) <= 96 and len(b) == len(a)+1 and b[:-1] == a:
        return a, b[-1]
    return None


def prepare(raw, toks, max_rows=6000):
    rows, seen, prompts = [], set(), set()
    for rec in sorted(raw, key=lambda r: (digest(r["case_id"]), r["case_id"])):
        rw = rec["requested_rewrite"]
        subject, template, answer = rw["subject"], rw["prompt"], rw["target_true"]["str"]
        key = unicodedata.normalize("NFKC", subject).casefold().strip()
        if not key or key in seen or template.count("{}") != 1:
            continue
        before, after = template.split("{}")
        prompt = before+subject+after
        if prompt in prompts:
            continue
        inputs, labels = [], []
        for tok in toks:
            pair = completion(tok, prompt, answer)
            if pair is None:
                break
            try:
                ids, pos = subject_position(tok, before, subject, after)
            except ValueError:
                break
            if ids != pair[0]:
                break
            inputs.append((ids, pos))
            labels.append(pair[1])
        if len(inputs) != len(toks):
            continue
        rows.append(dict(case_id=rec["case_id"], subject=subject, relation=rw["relation_id"],
                         prompt=prompt, answer=answer, paraphrases=rec.get("paraphrase_prompts", []),
                         inputs=inputs, labels=labels))
        seen.add(key)
        prompts.add(prompt)
        if max_rows is not None and len(rows) == max_rows:
            break
    return rows


def batches(ids, batch_size):
    groups = defaultdict(list)
    for i, row in enumerate(ids):
        groups[len(row)].append(i)
    for group in groups.values():
        for start in range(0, len(group), batch_size):
            yield group[start:start+batch_size]


def original_batches(ids, batch_size, selected):
    wanted = set(selected)
    if len(wanted)!=len(selected) or not wanted or min(wanted)<0 or max(wanted)>=len(ids):
        raise ValueError('invalid selected rows')
    return [ix for ix in batches(ids,batch_size) if wanted.intersection(ix)]


def device(model):
    return next(model.parameters()).device


@torch.inference_mode()
def score(model, ids, batch_size, *, positions=None, targets=None, progress=None,
          batch_plan=None, target_rows=None, preserve_basis=None, logit_observer=None, project_strength=None):
    """Full-vocabulary greedy, optionally replace subject states online."""
    pred = [None]*len(ids)
    lookup = {} if targets is None else {i:j for j,i in enumerate(
        range(len(ids)) if target_rows is None else target_rows)}
    if project_strength is not None:
        project_strength = np.asarray(project_strength,dtype=np.float64)
        if (targets is None or preserve_basis is None or project_strength.shape!=(len(lookup),)
                or not np.isfinite(project_strength).all() or np.any((project_strength<0)|(project_strength>1))):
            raise ValueError("invalid project_strength")
    for ix in batches(ids, batch_size) if batch_plan is None else batch_plan:
        tokens = torch.tensor([ids[i] for i in ix], device=device(model))
        handles = []
        try:
            active = [(j,lookup[i]) for j,i in enumerate(ix) if i in lookup]
            if active:
                row = torch.tensor([j for j,_ in active], device=device(model))
                pos = torch.tensor([positions[ix[j]] for j,_ in active], device=device(model))
                wanted = [k for _,k in active]

                def hook(layer):
                    def replace(_module, _args, output):
                        h = output[0] if isinstance(output, tuple) else output
                        updated = h.clone()
                        desired = torch.as_tensor(targets[layer][wanted], device=h.device,
                                                  dtype=torch.float64 if preserve_basis is not None else h.dtype)
                        if preserve_basis is not None:
                            basis = torch.as_tensor(preserve_basis[layer],device=h.device,dtype=torch.float64)
                            desired = projected_state(h[row,pos],desired,basis,
                                strength=None if project_strength is None else project_strength[wanted])
                        updated[row, pos] = desired
                        return (updated, *output[1:]) if isinstance(output, tuple) else updated
                    return replace

                for layer in sorted(targets):
                    handles.append(model.model.layers[layer].register_forward_hook(hook(layer)))
            h = model.model(input_ids=tokens, use_cache=False).last_hidden_state
            logits = model.lm_head(h[:, -1]).float()
            top = logits.argmax(-1).cpu().tolist()
            if logit_observer is not None:
                logit_observer(ix,logits)
        finally:
            for handle in handles:
                handle.remove()
        for i, v in zip(ix, top):
            pred[i] = v
        if progress is not None:
            progress(ix, top)
    return pred


@torch.inference_mode()
def capture_many(model, rows, layers, batch_size, *, keys=False):
    """One forward per batch, gather only subject positions on requested layers."""
    ids = [r[0] for r in rows]
    if not ids:
        raise ValueError("empty capture")
    states = {l: [None]*len(rows) for l in layers}
    inputs = {l: [None]*len(rows) for l in layers} if keys else {}
    for ix in batches(ids, batch_size):
        tokens = torch.tensor([ids[i] for i in ix], device=device(model))
        pos = torch.tensor([rows[i][1] for i in ix], device=device(model))
        row = torch.arange(len(ix), device=device(model))
        handles = []
        captured = set()

        def hook(l, kind):
            def collect(_module, args, output=None):
                key = (l, kind)
                if key in captured:
                    raise RuntimeError("repeated block capture")
                captured.add(key)
                h = args[0] if kind == "keys" else (output[0] if isinstance(output, tuple) else output)
                result = h[row, pos].detach().float().cpu().numpy()
                dest = inputs if kind == "keys" else states
                for i, value in zip(ix, result):
                    dest[l][i] = value.copy()
            return collect

        try:
            for l in layers:
                block = model.model.layers[l]
                handles.append(block.register_forward_hook(hook(l, "states")))
                if keys:
                    handles.append(block.mlp.down_proj.register_forward_pre_hook(hook(l, "keys")))
            model.model(input_ids=tokens, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if len(captured) != len(layers)*(2 if keys else 1):
            raise RuntimeError("missing capture")
    return ({l: np.stack(v) for l, v in states.items()},
            {l: np.stack(v) for l, v in inputs.items()})


V2_ANCHOR_REL = frozenset('P136 P19 P413 P740 P138 P106 P131 P36 P276 P103 P1412 P449 P641 P39 P264 P176 P17 P20 P364 P1303 P495 P101'.split())
V2_TARGET_REL = frozenset('P37 P27 P407 P937 P108 P140 P178 P30 P127 P463 P190 P159'.split())


def select(rows, donor_pred, recipient_pred, *, protocol='v1'):
    relations = sorted({r["relation"] for r in rows}, key=lambda r: (digest(r), r))
    if protocol == 'v1':
        anchor_rel = set(relations[:2*len(relations)//3])
        target_rel = set(relations) - anchor_rel
    elif protocol == 'v2':
        anchor_rel, target_rel = V2_ANCHOR_REL, V2_TARGET_REL
    else:
        raise ValueError('unknown protocol')
    source = [i for i, r in enumerate(rows) if r["relation"] in anchor_rel]
    target = [i for i, r in enumerate(rows) if r["relation"] in target_rel]
    both = [i for i in source if donor_pred[i] == rows[i]["labels"][0]
            and recipient_pred[i] == rows[i]["labels"][1]]
    anchors, hold = both[:300], both[300:350]
    used = set(anchors+hold)
    p0 = [i for i in source if i not in used and recipient_pred[i] == rows[i]["labels"][1]][:100]
    used.update(p0)
    bg = [i for i in source if i not in used][:200]
    edits = [i for i in target if donor_pred[i] == rows[i]["labels"][0]
             and recipient_pred[i] != rows[i]["labels"][1]][:20]
    p1 = [i for i in target if recipient_pred[i] == rows[i]["labels"][1]][:100]
    return dict(anchors=anchors, alignment_holdout=hold, background=bg,
                preserve_anchor_rel=p0, targets=edits, preserve_target_rel=p1)


def geometry(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    x, y = x-x.mean(0), y-y.mean(0)
    def pr(a):
        s = np.linalg.svd(a, compute_uv=False)**2
        return float(s.sum()**2 / (s@s)) if s@s else 0.
    k, l = x@x.T, y@y.T
    denom = np.linalg.norm(k)*np.linalg.norm(l)
    return dict(source_participation=pr(x), recipient_participation=pr(y),
                cka=float(np.sum(k*l)/denom) if denom else 0.)


def state_hash(model):
    result = {}
    for name, value in model.state_dict().items():
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        result[name] = hashlib.sha256(raw).hexdigest()
    return result


def summarize(arms, labels):
    return {name: {"hits": sum(a == b for a, b in zip(pred, labels[name])),
                   "total": len(labels[name]), "predictions": pred,
                   "correct": [a == b for a, b in zip(pred, labels[name])]}
            for name, pred in arms.items()}


def gate(scores, ratios):
    c, b = scores["candidate"], scores["base"]
    return (c["targets"]["hits"] >= 6
            and all(c["targets"]["hits"] - scores[a]["targets"]["hits"] >= 4
                    for a in ("shuffled", "recipient_only", "random"))
            and all(c[g]["hits"] >= 95 for g in ("preserve_anchor_rel", "preserve_target_rel"))
            and c["paraphrases"]["total"] >= 10
            and c["paraphrases"]["hits"] - b["paraphrases"]["hits"] >= 2
            and all(not before or after for before, after in
                    zip(b["paraphrases"]["correct"], c["paraphrases"]["correct"]))
            and bool(ratios) and all(.99 <= r <= 1.01 for r in ratios))


def screen_with_progress(model, ids, batch_size, out, name, report, checkpoint):
    """Observe the unchanged score schedule and atomically preserve partial predictions.

    Never use a partial screen for selection. This is diagnostic evidence, not
    a resume cache; all predictions in a run come from that run's model.
    """
    partial = [None]*len(ids)
    done = 0
    last = 0.
    started = time.monotonic()
    report.setdefault("screen_progress", {})
    checkpoint("screen_"+name)

    def save():
        elapsed = time.monotonic()-started
        write(out/(name+"_screen.json"), dict(predictions=partial, complete=done==len(ids),
                                              total=len(ids), completed=done))
        report["screen_progress"][name] = dict(completed=done, total=len(ids),
                                                  seconds=elapsed)
        print("PILOT_SCREEN", name, done, len(ids), round(elapsed, 2), flush=True)
        checkpoint()

    def progress(ix, top):
        nonlocal done, last
        for i, value in zip(ix, top):
            if partial[i] is not None:
                raise RuntimeError("duplicate screen row")
            partial[i] = value
        done += len(ix)
        now = time.monotonic()
        if now-last >= 20 or done==len(ids):
            save()
            last = now

    save()
    result = score(model, ids, batch_size, progress=progress)
    if done != len(ids) or result != partial:
        raise RuntimeError("incomplete screen")
    return result



FROZEN_ZIP_SHA = "e07d9f5c152040dbe9f555b8b706436cb36625d6ea457f368eac7b7ffb8039fe"
FROZEN_EXPECTED = dict(anchors=300, alignment_holdout=50, background=200,
                       preserve_anchor_rel=100, targets=20, preserve_target_rel=100)


def frozen_selection(path, rows, model_hashes, batch_size):
    """Reuse a pre-intervention cohort, never select anew using fresh results."""
    with Path(path).open("rb") as f:
        blob = f.read(16 * 1024 * 1024 + 1)
    if len(blob)>16*1024*1024 or hashlib.sha256(blob).hexdigest()!=FROZEN_ZIP_SHA:
        raise ValueError("frozen screening ZIP hash mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = [i.filename for i in z.infolist()]
        if len(set(names)) != len(names) or sum(i.file_size for i in z.infolist())>128*1024*1024:
            raise ValueError("invalid screening archive")
        historical = json.loads(z.read("report.json"))
        pool = json.loads(z.read("pool.json"))
        donor = json.loads(z.read("donor_screen.json"))
        recipient = json.loads(z.read("recipient_screen.json"))
    if (historical["dataset_sha256"]!=DATA_HASH or historical["seed"]!=SEED
            or historical["protocol"]!="v2" or historical["batch_size"]!=batch_size
            or historical["status"]!="INCONCLUSIVE"
            or historical["reason"]!="RuntimeError: baseline changed after capture"
            or set(historical["arms"])!={"base"}
            or tuple(historical["donor"])!=DONOR or tuple(historical["recipient"])!=RECIPIENT
            or tuple(historical["dataset"])!=DATA
            or any(historical[k]!=v for k,v in model_hashes.items())):
        raise ValueError("frozen screen provenance mismatch")
    if len(rows)!=18080 or json.loads(json.dumps(rows))!=pool["rows"]:
        raise ValueError("regenerated pool differs from frozen pool")
    pd,pr = pool["donor_top1"],pool["recipient_top1"]
    for predictions,record in ((pd,donor),(pr,recipient)):
        if (len(predictions)!=len(rows) or not record["complete"]
                or record["total"]!=len(rows) or record["completed"]!=len(rows)
                or record["predictions"]!=predictions
                or any(type(v) is not int or v<0 for v in predictions)):
            raise ValueError("incomplete or invalid historical screen")
    sel = select(rows,pd,pr,protocol="v2")
    if sel!=pool["selection"] or {k:len(v) for k,v in sel.items()}!=FROZEN_EXPECTED:
        raise ValueError("frozen selection mismatch")
    return pd,pr,sel,historical["pool_accuracy"]


def verify_frozen_roles(rows, sel, donor_pred, recipient_pred):
    """No row may change its preregistered target/preservation eligibility."""
    for i in sel["targets"]:
        if donor_pred[i]!=rows[i]["labels"][0] or recipient_pred[i]==rows[i]["labels"][1]:
            raise RuntimeError("frozen target eligibility changed")
    for g in ("preserve_anchor_rel","preserve_target_rel"):
        if any(recipient_pred[i]!=rows[i]["labels"][1] for i in sel[g]):
            raise RuntimeError("frozen preservation eligibility changed")


def run(args):
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers
    start = time.monotonic()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status="INCONCLUSIVE", passed=False, seed=SEED, arms={}, diagnostics={},
                  protocol=args.protocol,
                  donor=list(DONOR), recipient=list(RECIPIENT), dataset=list(DATA),
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  devices=[args.donor_device, args.recipient_device], batch_size=args.batch_size)
    def checkpoint(phase=None):
        if phase is not None:
            report["phase"] = phase
            print("PILOT_PHASE", phase, flush=True)
        report["wall_seconds"] = time.monotonic()-start
        write(out/"report.json", report)
    checkpoint("initializing")
    report["torch_threads"] = torch.get_num_threads()
    report["numpy"] = np.__version__
    def download(spec):
        return Path(snapshot_download(spec[0], revision=spec[1],
                    allow_patterns=["*.safetensors", "*.json", "*.txt"]))
    def load(path, dev):
        return AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
                    dtype=torch.bfloat16, attn_implementation="eager",
                    trust_remote_code=False).eval().to(dev)
    try:
        checkpoint("download")
        data = Path(hf_hub_download(DATA[0], "counterfact.json", repo_type="dataset", revision=DATA[1]))
        if hashlib.sha256(data.read_bytes()).hexdigest() != DATA_HASH:
            raise ValueError("dataset hash mismatch")
        dp, rp = download(DONOR), download(RECIPIENT)
        report.update(dataset_sha256=DATA_HASH, donor_sha256=model_id(dp), recipient_sha256=model_id(rp))
        dt, rt = (AutoTokenizer.from_pretrained(str(p), local_files_only=True, use_fast=True,
                                               trust_remote_code=False) for p in (dp, rp))
        checkpoint("prepare_pool")
        rows = prepare(json.loads(data.read_text(encoding="utf-8")), (dt, rt),
                       max_rows=None if args.protocol == 'v2' else 6000)
        report["eligible_pool"] = len(rows)
        if not rows:
            report["reason"] = "no jointly tokenizable examples"
            checkpoint()
            return
        write(out/"prepared_pool.json", {"rows": rows, "dataset_sha256": DATA_HASH})
        checkpoint("load_models")
        donor, recipient = load(dp, args.donor_device), load(rp, args.recipient_device)
        if donor.config.model_type != "llama" or recipient.config.model_type != "qwen2":
            raise ValueError("unexpected architecture")
        if args.frozen_screen:
            checkpoint("frozen_selection")
            pd,pr,sel,accuracy = frozen_selection(args.frozen_screen,rows,
                {k:report[k] for k in ("donor_sha256","recipient_sha256")},args.batch_size)
            report["historical_screen"] = dict(artifact_id=15459720965,zip_sha256=FROZEN_ZIP_SHA,
                                               pool_accuracy=accuracy,anchor_eligibility="historical")
        else:
            pd = screen_with_progress(donor, [r["inputs"][0][0] for r in rows], args.batch_size,
                                      out, "donor", report, checkpoint)
            pr = screen_with_progress(recipient, [r["inputs"][1][0] for r in rows], args.batch_size,
                                      out, "recipient", report, checkpoint)
            checkpoint("select")
            sel = select(rows, pd, pr, protocol=args.protocol)
            report['pool_accuracy'] = dict(donor=sum(a == r['labels'][0] for a,r in zip(pd, rows)),
                recipient=sum(a == r['labels'][1] for a,r in zip(pr, rows)),
                both=sum(a == r['labels'][0] and b == r['labels'][1] for a,b,r in zip(pd,pr,rows)))
        if args.protocol == 'v2':
            report['partition_counts_are_historical'] = bool(args.frozen_screen)
            report['relation_partition'] = dict(anchor=sorted(V2_ANCHOR_REL), target=sorted(V2_TARGET_REL))
            report['partition_counts'] = {name: dict(total=sum(r['relation'] in group for r in rows),
                both_correct=sum(r['relation'] in group and a == r['labels'][0] and b == r['labels'][1] for a,b,r in zip(pd,pr,rows)),
                recipient_correct=sum(r['relation'] in group and b == r['labels'][1] for b,r in zip(pr,rows)))
                for name,group in [('anchor',V2_ANCHOR_REL),('target',V2_TARGET_REL)]}
        report["selection_counts"] = {k: len(v) for k, v in sel.items()}
        write(out/"pool.json", {"rows": rows, "donor_top1": pd, "recipient_top1": pr, "selection": sel,
                                "screen_is_historical": bool(args.frozen_screen)})
        checkpoint()
        expected = dict(anchors=300, alignment_holdout=50, background=200,
                        preserve_anchor_rel=100, targets=20, preserve_target_rel=100)
        if report["selection_counts"] != expected:
            report["reason"] = "insufficient fixed sample; no fallback"
            checkpoint()
            return
        flat = [i for group in sel.values() for i in group]
        if len(set(flat)) != len(flat):
            raise RuntimeError("selection overlap")
        def inputs(group, side):
            return [rows[i]["inputs"][side] for i in sel[group]]
        suites, labels = {}, {}
        for g in ("targets", "preserve_anchor_rel", "preserve_target_rel"):
            suites[g] = [r[0] for r in inputs(g, 1)]
            labels[g] = [rows[i]["labels"][1] for i in sel[g]]
        seen = {tuple(rows[i]["inputs"][1][0]) for i in flat}
        suites["paraphrases"], labels["paraphrases"] = [], []
        for i in sel["targets"]:
            for prompt in rows[i]["paraphrases"]:
                pair = completion(rt, prompt, rows[i]["answer"])
                if pair is not None and tuple(pair[0]) not in seen:
                    seen.add(tuple(pair[0]))
                    suites["paraphrases"].append(pair[0])
                    labels["paraphrases"].append(pair[1])
        primary = ("targets", "preserve_anchor_rel", "preserve_target_rel")
        pool_ids = [r["inputs"][1][0] for r in rows]
        plan = original_batches(pool_ids, args.batch_size, [i for g in primary for i in sel[g]])
        online_plan = original_batches(pool_ids, args.batch_size, sel["targets"])
        write(out/"evaluation.json", dict(suites=suites, labels=labels,
                    primary_pool_indices={g:sel[g] for g in primary},
                    primary_batch_plan=plan, online_batch_plan=online_plan,
                    paraphrase_batch_plan=list(batches(suites["paraphrases"],args.batch_size))))
        report["evaluation_schedule"] = dict(primary_batches=len(plan),
                            primary_forward_rows=sum(map(len,plan)),
                            online_batches=len(online_plan))
        def evaluate(model=recipient):
            pred = score(model,pool_ids,args.batch_size,batch_plan=plan)
            result = {g:[pred[i] for i in sel[g]] for g in primary}
            result["paraphrases"] = score(model,suites["paraphrases"],args.batch_size)
            return summarize(result,labels)

        fresh_base = None
        if args.frozen_screen:
            checkpoint("verify_frozen_roles")
            donor_ids = [r["inputs"][0][0] for r in rows]
            donor_plan = original_batches(donor_ids,args.batch_size,sel["targets"])
            fresh_donor = score(donor,donor_ids,args.batch_size,batch_plan=donor_plan)
            fresh_base = evaluate()
            fresh_recipient = [None]*len(rows)
            for g in primary:
                for i,v in zip(sel[g],fresh_base[g]["predictions"]):
                    fresh_recipient[i] = v
            report["fresh_frozen_baseline"] = dict(donor_target_predictions=[fresh_donor[i] for i in sel["targets"]],
                donor_target_batch_plan=donor_plan,recipient=fresh_base,
                donor_top1_changes=[dict(row=i,old=pd[i],new=fresh_donor[i]) for i in sel["targets"] if pd[i]!=fresh_donor[i]],
                recipient_top1_changes=[dict(row=i,old=pr[i],new=fresh_recipient[i]) for g in primary for i in sel[g] if pr[i]!=fresh_recipient[i]])
            checkpoint()
            verify_frozen_roles(rows,sel,fresh_donor,fresh_recipient)
        pairs = paired_layers(len(donor.model.layers), len(recipient.model.layers))
        dl, rl = sorted({d for d, _ in pairs}), [r for _, r in pairs]
        report["layer_pairs"] = pairs
        checkpoint("capture_donor")
        ds, _ = capture_many(donor, inputs("anchors", 0)+inputs("alignment_holdout", 0)
                             +inputs("targets", 0), dl, args.batch_size)
        checkpoint("capture_recipient")
        before_capture_hash = state_hash(recipient)
        rs, _ = capture_many(recipient, inputs("anchors", 1)+inputs("alignment_holdout", 1)
                             +inputs("targets", 1), rl, args.batch_size)
        _, bg = capture_many(recipient, inputs("background", 1), rl, args.batch_size, keys=True)
        checkpoint("align")
        desired = {}
        perm = np.random.default_rng(SEED).permutation(300)
        for d, r in pairs:
            print("PILOT_ALIGN_LAYER", d, r, flush=True)
            a = fit_alignment(ds[d][:300], rs[r][:300], rank=128)
            wrong = fit_alignment(ds[d][:300], rs[r][:300][perm], rank=128)
            truth = rs[r][300:350]
            desired[r] = a.map_full(ds[d][350:])
            report["diagnostics"][str(r)] = {**a.diagnostics,
                **geometry(ds[d][:300], rs[r][:300]),
                "holdout_rmse": float(np.sqrt(np.mean((a.map_full(ds[d][300:350])-truth)**2))),
                "shuffled_rmse": float(np.sqrt(np.mean((wrong.map_full(ds[d][300:350])-truth)**2)))}
        if state_hash(recipient) != before_capture_hash:
            raise RuntimeError("capture changed recipient tensor bytes")
        report["capture_weights_unchanged"] = True
        checkpoint("alignment_complete")
        del ds, donor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shuffled = {r: np.roll(v, 1, axis=0) for r, v in desired.items()}
        checkpoint("evaluate_base")
        report["arms"]["base"] = evaluate()
        if fresh_base is not None:
            if report["arms"]["base"]!=fresh_base:
                raise RuntimeError("fresh frozen baseline changed after capture")
        else:
            for g in primary:
                if report["arms"]["base"][g]["predictions"] != [pr[i] for i in sel[g]]:
                    raise RuntimeError("baseline changed after capture")
        positions = [r["inputs"][1][1] for r in rows]
        for name, target in (("online", desired), ("online_shuffled", shuffled)):
            pred = score(recipient,pool_ids,args.batch_size,positions=positions,targets=target,
                         batch_plan=online_plan,target_rows=sel["targets"])
            report["arms"][name] = summarize({"targets":[pred[i] for i in sel["targets"]]},
                                             {"targets":labels["targets"]})
        checkpoint("online_complete")
        weights = {r: recipient.model.layers[r].mlp.down_proj.weight for r in rl}
        baseline_hash = state_hash(recipient)
        if baseline_hash != before_capture_hash:
            raise RuntimeError("online steering changed recipient tensor bytes")
        with torch.inference_mode():
            head = recipient.lm_head.weight
            direct = (head[labels["targets"]].float() -
                      head[report["arms"]["base"]["targets"]["predictions"]].float())
            direct = (direct / direct.norm(dim=1, keepdim=True).clamp_min(1e-12)).cpu().numpy()
        direct_targets = {r: rs[r][350:] + direct*np.median(np.linalg.norm(rs[r][350:], axis=1))
                          for r in rl}
        def capture(layer):
            return capture_layer(lambda ids: recipient.model(input_ids=ids, use_cache=False),
                        recipient.model.layers[layer], inputs("targets", 1),
                        device=device(recipient), batch_size=args.batch_size)
        candidate = None
        norms = {}
        mid = rl[len(rl)//2]
        for name, target in (("candidate", desired), ("shuffled", shuffled),
                             ("single", {mid: desired[mid]}), ("recipient_only", direct_targets)):
            checkpoint("write_"+name)
            w = {r: weights[r] for r in target}
            old, diag = apply_trajectory(w, target, {r: bg[r] for r in target}, capture)
            try:
                report["arms"][name] = evaluate()
                report["diagnostics"][name] = diag
                if name == "candidate":
                    candidate = {r: w[r].detach().cpu().clone() for r in w}
                    norms = {r: float((candidate[r].float()-old[r].float()).norm()) for r in w}
            finally:
                restore_trajectory(w, old)
            if state_hash(recipient) != baseline_hash:
                raise RuntimeError("restore failed")
            checkpoint()
        checkpoint("write_random")
        old = {r: w.detach().cpu().clone() for r, w in weights.items()}
        ratios = []
        gen = torch.Generator().manual_seed(SEED)
        try:
            with torch.inference_mode():
                for r, w in weights.items():
                    delta = torch.randn(w.shape, generator=gen)
                    delta *= norms[r]/delta.norm()
                    new = (old[r].float()+delta).to(old[r].dtype)
                    actual = float((new.float()-old[r].float()).norm())
                    ratios.append(actual/norms[r] if norms[r] else 0.)
                    w.copy_(new.to(w.device))
            report["arms"]["random"] = evaluate()
        finally:
            restore_trajectory(weights, old)
        if state_hash(recipient) != baseline_hash:
            raise RuntimeError("random restore failed")
        report["random_norm_ratios"] = ratios
        report["status"] = "REJECTED"
        checkpoint()
        if not gate(report["arms"], ratios):
            report["reason"] = "fixed pilot screen failed"
            checkpoint()
            return
        stage = out/".candidate"
        try:
            restore_trajectory(weights, candidate)
            expected_hash = state_hash(recipient)
            changed = {k for k in baseline_hash if baseline_hash[k] != expected_hash[k]}
            permitted = {f"model.layers.{r}.mlp.down_proj.weight" for r in rl}
            if not changed or not changed <= permitted:
                raise RuntimeError("unexpected modified tensors")
            recipient.save_pretrained(str(stage), safe_serialization=True)
            rt.save_pretrained(str(stage))
            reloaded = load(stage, args.recipient_device)
            if state_hash(reloaded) != expected_hash:
                raise RuntimeError("checkpoint tensor hash mismatch")
            reload_scores = evaluate(reloaded)
            report["arms"]["reload"] = reload_scores
            if reload_scores != report["arms"]["candidate"] or model_id(rp) != report["recipient_sha256"]:
                raise RuntimeError("reload predictions or source hash mismatch")
            report["candidate_sha256"] = model_id(stage)
            report["changed_tensors"] = sorted(changed)
            stage.rename(out/"model")
            report.update(status="PILOT_SUPPORTED", passed=True)
        finally:
            restore_trajectory(weights, old)
            if stage.exists():
                shutil.rmtree(stage)
        checkpoint()
    except Exception as exc:
        report.update(status="INCONCLUSIVE", passed=False, reason=f"{type(exc).__name__}: {exc}")
        checkpoint()
        raise
    finally:
        if torch.cuda.is_available():
            report["cuda_peak_bytes"] = {str(i): torch.cuda.max_memory_allocated(i)
                                         for i in range(torch.cuda.device_count())}
        checkpoint()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', choices=['v1','v2'], default='v1')
    parser.add_argument("--donor-device", default="cuda:0")
    parser.add_argument("--recipient-device", default="cuda:1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frozen-screen", help="hash-pinned complete V2 screening ZIP")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.frozen_screen and (args.protocol!="v2" or args.batch_size!=16):
        parser.error("frozen V2 requires protocol v2 and batch size 16")
    run(args)


if __name__ == "__main__":
    main()
