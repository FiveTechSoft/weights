"""C2W A1/A2: frozen context acquisition and exact-prefix cache replay.

No gradients, hooks that modify activations, teacher continuation, or weight writes.
Final cold-load templates are validated by tokenizer only, never scored here.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
MODEL_SHA = "584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a"
SEED = 20261201
ATOL, RTOL = 1e-4, 1e-5
FACTS = (
    ("Zavrenok", "red", "blue"),
    ("Telmavix", "blue", "green"),
    ("Rulzenap", "green", "black"),
    ("Kovmirel", "black", "white"),
    ("Fensudak", "white", "red"),
    ("Javtorek", "red", "blue"),
    ("Mivralun", "blue", "green"),
    ("Deksorin", "green", "black"),
    ("Pelnuvak", "black", "white"),
    ("Wexdarim", "white", "red"),
)
COLORS = ("red", "blue", "green", "black", "white")
TEMPLATES = {
    "L1": "The registered color of {entity} is",
    "L2": "The color assigned to {entity} is",
    "A1": "The official color of {entity} is",
    "A2": "In the register, {entity} has the color",
    "A3": "According to its registered entry, {entity} is colored",
    "A4": "The entry for {entity} lists its color as",
    "D1": "The listed color for {entity} is",
    "D2": "For {entity}, the assigned color is",
    "H1": "The color recorded for {entity} is",
    "H2": "The registration identifies {entity}'s color as",
    "H3": "The catalog gives the color of {entity} as",
    "H4": "The registered entry describes {entity}'s color as",
}
ARMS = ("bare", "A", "B", "neutral", "unrelated")
LEARNING = ("L1", "L2")
ACQUISITION = ("A1", "A2", "A3", "A4")
SCORED = LEARNING + ACQUISITION


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(canonical(obj) + b"\n")
    tmp.replace(path)


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def prefix(entity, value):
    return f"\nThe registered color of {entity} is {value}.\n"


def unrelated_names():
    """Fixed word/letter pool, checked by complete-sentence tokenization."""
    for base in ("Object", "Item", "Unit", "A", "B", "C"):
        for letter in ("A", "B", "C", "X"):
            for n in range(32):
                yield base + (" " + letter)*n


def fixture(tok):
    """Validate all templates before any inference. No score-based exclusions."""
    rows = []
    for entity, a, b in FACTS:
        texts = {"bare": "\n", "A": prefix(entity, a), "B": prefix(entity, b),
                 "neutral": prefix(entity, "unknown")}
        lengths = {len(encode(tok, texts[k])) for k in ("A", "B", "neutral")}
        if len(lengths) != 1:
            raise ValueError(f"{entity}: unequal A/B/neutral prefix lengths {lengths}")
        length = lengths.pop()
        other = next(((e, x) for e, x, _ in FACTS if e != entity and x not in (a, b)
                      and len(encode(tok, prefix(e, x))) == length), None)
        control_source = "fixture"
        if other is None:
            control_source = "extra"
            value = next(c for c in COLORS if c not in (a, b))
            other = next(((e, value) for e in unrelated_names()
                          if e != entity and len(encode(tok, prefix(e, value))) == length), None)
        if other is None:
            raise ValueError(f"{entity}: no length-matched unrelated prefix in fixed pools")
        texts["unrelated"] = prefix(other[0], other[1])
        pre = {arm: encode(tok, texts[arm]) for arm in ARMS}
        for name, template in TEMPLATES.items():
            question = template.format(entity=entity)
            suffix = encode(tok, question)
            if not suffix:
                raise ValueError("empty question suffix")
            labels, inputs = {}, {}
            for arm in ARMS:
                prompt = texts[arm] + question
                ids = encode(tok, prompt)
                if ids != pre[arm] + suffix:
                    raise ValueError(f"{entity}/{name}/{arm}: prefix boundary not stable")
                ids_with_answer = {}
                for color in COLORS:
                    full = encode(tok, prompt + " " + color)
                    if len(full) != len(ids) + 1 or full[:-1] != ids:
                        raise ValueError(f"{entity}/{name}/{arm}/{color}: non-single-token completion")
                    ids_with_answer[color] = full[-1]
                if labels and ids_with_answer != labels:
                    raise ValueError(f"{entity}/{name}: label tokenization depends on arm")
                labels = ids_with_answer
                inputs[arm] = ids
            if len(set(labels.values())) != len(COLORS):
                raise ValueError("color label collision")
            rows.append(dict(id=f"{entity}-{name}", entity=entity, template=name, question=question,
                             expected_A=a, expected_B=b, unrelated_entity=other[0],
                             unrelated_value=other[1], unrelated_source=control_source,
                             prefix_texts=texts, prefix_ids=pre, suffix_ids=suffix,
                             inputs=inputs, labels=labels))
    if len(rows) != 120 or len({r["id"] for r in rows}) != 120:
        raise ValueError("fixture identity failure")
    if len({r["question"] for r in rows}) != 120:
        raise ValueError("duplicate question across splits")
    return rows


def raw_tensor(t):
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()


def tensor_sha(t):
    return hashlib.sha256(raw_tensor(t)).hexdigest()


def state_hash(model):
    return sha({name: tensor_sha(value) for name, value in model.state_dict().items()})


def device(model):
    return next(model.parameters()).device


def positions(n, start=0, dev="cpu"):
    return torch.arange(start, start+n, device=dev, dtype=torch.long).unsqueeze(0)


def tensors(ids, dev):
    return torch.tensor([ids], device=dev, dtype=torch.long)


@torch.inference_mode()
def direct(model, ids):
    dev = device(model)
    x = tensors(ids, dev)
    return model(input_ids=x, attention_mask=torch.ones_like(x),
                 position_ids=positions(len(ids), dev=dev), use_cache=False).logits[0, -1].float()


def metrics(logits, label, tok=None):
    if logits.ndim != 1 or not torch.isfinite(logits).all():
        raise ValueError("invalid logits")
    label = int(label)
    top = int(logits.argmax())
    value = logits[label]
    other = logits.clone()
    other[label] = -torch.inf
    rank = 1 + int((logits > value).sum())
    result = dict(prediction=top, correct=top == label, rank=rank, reciprocal_rank=1./rank,
                  log_probability=float(value-torch.logsumexp(logits,0)),
                  margin=float(value-other.max()), logit=float(value))
    if tok is not None:
        result["decoded"] = tok.decode([top])
    return result


def cache_tensors(cache, config, length):
    """Native DynamicCache layout [batch, kv heads, sequence, head dimension]."""
    if len(cache.layers) != config.num_hidden_layers or int(cache.get_seq_length()) != length:
        raise ValueError("wrong prefix cache layer count or length")
    kv_heads = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    result = {}
    for i, layer in enumerate(cache.layers):
        for kind, t in (("K", layer.keys), ("V", layer.values)):
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != (1, kv_heads, length, head_dim):
                raise ValueError(f"layer {i} {kind}: invalid GQA cache shape")
            result[f"layer.{i}.{kind}"] = t
    return result


@torch.inference_mode()
def prefill(model, ids):
    dev = device(model)
    x = tensors(ids, dev)
    cache = model(input_ids=x, attention_mask=torch.ones_like(x),
                  position_ids=positions(len(ids), dev=dev), use_cache=True).past_key_values
    cache_tensors(cache, model.config, len(ids))
    return cache


@torch.inference_mode()
def continue_prefix(model, cache, suffix, prefix_length):
    """Continue a private clone, with absolute positions and full attention mask."""
    if not suffix or prefix_length <= 0:
        raise ValueError("empty cache continuation")
    old = cache_tensors(cache, model.config, prefix_length)
    hashes = {k: tensor_sha(v) for k,v in old.items()}
    clone = copy.deepcopy(cache)
    dev = device(model)
    x = tensors(suffix, dev)
    mask = torch.ones((1,prefix_length+len(suffix)), dtype=torch.long, device=dev)
    output = model(input_ids=x, attention_mask=mask,
                   position_ids=positions(len(suffix), prefix_length, dev),
                   past_key_values=clone, use_cache=True)
    cache_tensors(output.past_key_values, model.config, prefix_length+len(suffix))
    now = cache_tensors(cache, model.config, prefix_length)
    if {k: tensor_sha(v) for k,v in now.items()} != hashes:
        raise RuntimeError("original prefix cache mutated")
    return output.logits[0,-1].float()


def compare_logits(left, right):
    delta = (left-right).abs()
    return dict(passed=bool(torch.allclose(left,right,atol=ATOL,rtol=RTOL)
                            and left.argmax()==right.argmax()),
                identical_greedy=bool(left.argmax()==right.argmax()),
                max_abs=float(delta.max()), worst_token=int(delta.argmax()),
                atol=ATOL,rtol=RTOL)


@torch.inference_mode()
def capture_direct(model, ids):
    """Capture last question-token attention output, block output and MLP keys."""
    captured, handles = {}, []
    def hook(name, pre=False):
        def collect(_module, args, output=None):
            h = args[0] if pre else (output[0] if isinstance(output, tuple) else output)
            if name in captured:
                raise RuntimeError(f"duplicate capture {name}")
            captured[name] = h[0,-1].detach().cpu().contiguous().clone()
        return collect
    try:
        for i, block in enumerate(model.model.layers):
            handles.append(block.self_attn.o_proj.register_forward_hook(hook(f"layer.{i}.attention")))
            handles.append(block.register_forward_hook(hook(f"layer.{i}.residual")))
            handles.append(block.mlp.down_proj.register_forward_pre_hook(hook(f"layer.{i}.mlp_key",True)))
        logits = direct(model,ids)
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != 3*model.config.num_hidden_layers:
        raise RuntimeError("missing activation captures")
    return logits,captured


def summarize_acquisition(records):
    """Evaluate jointly over entities, never over independent paraphrase counts."""
    by = {r["id"]:r for r in records}
    entities = {}
    for e,_,_ in FACTS:
        rows = [by[f"{e}-{t}"] for t in ACQUISITION]
        hits = {world:sum(r["arms"][world][world]["correct"] for r in rows) for world in ("A","B")}
        bare = {world:sum(r["arms"]["bare"][world]["correct"] for r in rows) for world in ("A","B")}
        switches = sum(r["arms"]["A"]["A"]["correct"] and r["arms"]["B"]["B"]["correct"] for r in rows)
        entities[e] = dict(hits=hits,bare=bare,switches=switches,
                           joint=all(v>=3 for v in hits.values()))
    joint = sum(v["joint"] for v in entities.values())
    bare = sum(any(n>=3 for n in v["bare"].values()) for v in entities.values())
    switches = sum(v["switches"]>=3 for v in entities.values())
    stable = all(r["bare_repeat_exact"] for r in records)
    ranks = {}
    for world in ("A","B"):
        for arm in ARMS:
            before = [r["arms"]["bare"][world]["rank"] for r in records]
            after = [r["arms"][arm][world]["rank"] for r in records]
            ranks[f"{world}/{arm}"] = dict(total=len(after),hits=sum(r["arms"][arm][world]["correct"] for r in records),
                improved=sum(x>y for x,y in zip(before,after)),unchanged=sum(x==y for x,y in zip(before,after)),
                worsened=sum(x<y for x,y in zip(before,after)),mrr=float(np.mean(1./np.asarray(after))),
                median_rank=float(np.median(after)),topk={str(k):sum(x<=k for x in after) for k in (1,3,5,10,50)})
    return dict(supported=joint>=8 and bare<=2 and switches>=8 and stable,
                joint_facts=joint,bare_facts=bare,switching_facts=switches,
                baseline_exact=stable,entities=entities,rank_summary=ranks)


def archive_capture(path, captured):
    from safetensors.torch import save_file
    path.parent.mkdir(parents=True,exist_ok=True)
    tensors_cpu = {k:v.detach().cpu().contiguous().clone() for k,v in captured.items()}
    if not all(torch.isfinite(v).all() for v in tensors_cpu.values()):
        raise RuntimeError("nonfinite capture")
    save_file(tensors_cpu,str(path))
    meta = {k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=tensor_sha(v),
                   norm=float(torch.linalg.vector_norm(v.float())),bytes=v.numel()*v.element_size())
            for k,v in tensors_cpu.items()}
    return dict(file=path.name,file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size,tensors=meta)


def difference_summary(a,b):
    if a.keys()!=b.keys():
        raise ValueError("capture layout mismatch")
    result = {}
    for k in a:
        x,y = a[k].float().flatten(),b[k].float().flatten()
        if x.shape!=y.shape:
            raise ValueError("capture shape mismatch")
        denom = float(x.norm()*y.norm())
        result[k] = dict(delta_norm=float((x-y).norm()),cosine=float(x@y)/denom if denom>0 else None)
    return result


def setup():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False


def run(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers
    from engine.repair_patch import model_id

    setup()
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    report = dict(protocol="c2w-a12",status="INCONCLUSIVE",a1="PLANNED",a2="PLANNED",
                  model=MODEL,revision=REVISION,device=args.device,dtype="float32",seed=SEED,
                  torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,
                  cuda_version=torch.version.cuda,deterministic=torch.are_deterministic_algorithms_enabled(),
                  weights_edited=False,behavior_certified=False)
    def checkpoint(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        write(out/"report.json",report)
        print("C2W_PHASE",phase,flush=True)
    try:
        checkpoint("tokenizer_preflight")
        tok_path = snapshot_download(MODEL,revision=REVISION,allow_patterns=["*.json","*.txt"])
        tok = AutoTokenizer.from_pretrained(tok_path,local_files_only=True,use_fast=True,trust_remote_code=False)
        rows = fixture(tok)
        manifest = dict(model=MODEL,revision=REVISION,expected_model_sha256=MODEL_SHA,
                        seed=SEED,atol=ATOL,rtol=RTOL,fixture=rows,scored_templates=list(SCORED),
                        batch_size=1,torch=report["torch"],transformers=report["transformers"],
                        dtype="float32",deterministic=True,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        write(out/"manifest.json",manifest)
        report["manifest_sha256"]=sha(manifest)
        checkpoint("download_verify_recipient")
        path = Path(snapshot_download(MODEL,revision=REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(path)!=MODEL_SHA:
            raise ValueError("recipient fingerprint mismatch")
        report["source_sha256"]=MODEL_SHA
        checkpoint("load_recipient")
        model = AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,attn_implementation="eager").eval().to(args.device)
        if model.config.model_type!="qwen2" or next(model.parameters()).dtype!=torch.float32:
            raise ValueError("model architecture/dtype mismatch")
        original=state_hash(model)
        report["state_sha256_before"]=original
        report["layers"]=model.config.num_hidden_layers
        report["hidden_size"]=model.config.hidden_size
        report["kv_heads"]=model.config.num_key_value_heads
        if torch.device(args.device).type=="cuda":
            report["device_name"]=torch.cuda.get_device_name(torch.device(args.device))
        records=[]
        checkpoint("A1_acquisition")
        for row in rows:
            if row["template"] not in SCORED:
                continue
            arms={}
            bare=direct(model,row["inputs"]["bare"])
            repeat=direct(model,row["inputs"]["bare"])
            for arm in ARMS:
                logits=bare if arm=="bare" else direct(model,row["inputs"][arm])
                labels={w:row["labels"][row["expected_"+w]] for w in ("A","B")}
                arms[arm]={w:metrics(logits,label,tok) for w,label in labels.items()}
                arms[arm]["A_minus_B"]=float(logits[labels["A"]]-logits[labels["B"]])
            records.append(dict(id=row["id"],arms=arms,bare_repeat_exact=torch.equal(bare,repeat)))
        write(out/"evaluation.json",records)
        report["A1"]=summarize_acquisition(records)
        report["a1"]="SUPPORTED" if report["A1"]["supported"] else "NOT_SUPPORTED"
        if state_hash(model)!=original:
            raise RuntimeError("model changed during A1")
        checkpoint("A1_complete")
        print("C2W_A1",report["a1"],{k:report["A1"][k] for k in ("joint_facts","bare_facts","switching_facts")},flush=True)
        if report["A1"]["supported"]:
            report["a2"]="INCONCLUSIVE"
            pairs,archives,differences=[],[],[]
            checkpoint("A2_cache_replay")
            for row in rows:
                if row["template"] not in LEARNING:
                    continue
                _,bare=capture_direct(model,row["inputs"]["bare"])
                archives.append(dict(id=row["id"],arm="bare",
                                     **archive_capture(out/"captures"/f'{row["id"]}-bare.safetensors',bare)))
                per={}
                for arm in ("A","B","neutral"):
                    pre=row["prefix_ids"][arm]
                    cache=prefill(model,pre)
                    kv={k:v.detach().cpu().contiguous().clone() for k,v in cache_tensors(cache,model.config,len(pre)).items()}
                    logits,activations=capture_direct(model,row["inputs"][arm])
                    replay=continue_prefix(model,cache,row["suffix_ids"],len(pre))
                    pair=dict(id=row["id"],arm=arm,prefix_length=len(pre),suffix_length=len(row["suffix_ids"]),
                              cache_bytes=sum(v.numel()*v.element_size() for v in kv.values()),
                              direct_prediction=int(logits.argmax()),replay_prediction=int(replay.argmax()),
                              **compare_logits(logits,replay))
                    pairs.append(pair)
                    captures={**kv,**activations}
                    archives.append(dict(id=row["id"],arm=arm,
                        position_ids=list(range(len(pre))),continuation_position_ids=list(range(len(pre),len(row["inputs"][arm]))),
                        attention_mask_length=len(row["inputs"][arm]),
                        **archive_capture(out/"captures"/f'{row["id"]}-{arm}.safetensors',captures)))
                    per[arm]=captures
                    del cache,replay
                differences.append(dict(id=row["id"],A_vs_B=difference_summary(per["A"],per["B"]),
                    A_vs_neutral=difference_summary(per["A"],per["neutral"])))
                write(out/"cache_manifest.json",dict(archives=archives,pairs=pairs,differences=differences))
            report["A2"]=dict(total=len(pairs),passed=sum(p["passed"] for p in pairs),
                              max_abs=max(p["max_abs"] for p in pairs),
                              identical_greedy=sum(p["identical_greedy"] for p in pairs),
                              capture_files=len(archives),capture_bytes=sum(a["bytes"] for a in archives))
            report["a2"]="SUPPORTED" if len(pairs)==60 and all(p["passed"] for p in pairs) else "NOT_SUPPORTED"
            print("C2W_A2",report["a2"],report["A2"],flush=True)
        report["source_unchanged"]=model_id(path)==MODEL_SHA
        report["state_unchanged"]=state_hash(model)==original
        if not report["source_unchanged"] or not report["state_unchanged"]:
            raise RuntimeError("source or weights changed")
        if torch.device(args.device).type=="cuda":
            report["cuda_peak_allocated_bytes"]=torch.cuda.max_memory_allocated(torch.device(args.device))
            report["cuda_peak_reserved_bytes"]=torch.cuda.max_memory_reserved(torch.device(args.device))
        report["status"]="A12_SUPPORTED" if report["a1"]==report["a2"]=="SUPPORTED" else "NOT_SUPPORTED"
        checkpoint("complete")
        print("C2W_RESULT",report["status"],"A1",report["a1"],"A2",report["a2"],flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        checkpoint("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())


if __name__=="__main__":
    main()
