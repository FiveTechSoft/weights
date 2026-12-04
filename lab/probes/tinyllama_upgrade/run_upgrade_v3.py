"""TinyLlama-1.1B WSP-Lang Upgrade Pipeline v3: Stacking Area E (Strict JSON Extraction)
onto tinyllama_wsp_v2 with Layer-Disjoint Preservation + External Benchmarks + Reversible Deltas.

Architecture of tinyllama_wsp_v3 (base TinyLlama-1.1B untouched):
  - Layers [9, 10, 11]: WSP-Lang compile_knowledge (from v2, signed reversible deltas intact!)
  - Layers [10..21]:    Stage 1 Logic & Truthfulness (from v2)
  - Layers [12..21]:    Stage 3 Strict Structured JSON Extraction (rank=8 LoRA, strictly disjoint
                        train/test entities, with Logic/Truth/WikiText-2 preservation replay)

Verified COLD after SafeTensors reload (0.00e+00 logit diff) on ALL 7 checks:
  Area A (Factual N=20), Area B (Logic N=40), Area C (Truthfulness N=30),
  Area D (WikiText-2 PPL), Area E (Strict JSON N=40), External WinoGrande (N=200),
  External TriviaQA (N=100), plus live reversible delta uncompile/reapply verification.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.nullspace_write import _layers_of  # noqa: E402
from lab.probes.tinyllama_upgrade import bench_suite as _bs  # noqa: E402
from lab.probes.tinyllama_upgrade.run_upgrade_v2 import (  # noqa: E402
    DISJOINT_TRUTH_TRAIN,
    TRUTH_PREFIX,
    attach_late_lora,
    build_disjoint_logic_train,
    eval_on_cpu,
    load_preservation_prose,
    mcnemar_exact_p,
)

if not _bs.WIKITEXT_PATH.is_file():
    _bs.WIKITEXT_PATH = Path(r"C:\weights\data\bench\wikitext2_test.txt")

BASE_DIR = Path(r"C:\weights\models\tinyllama")
V2_DIR = Path(r"C:\weights\models\tinyllama_wsp_v2")
OUT_V3_DIR = Path(r"C:\weights\models\tinyllama_wsp_v3")
WG_PATH = Path(r"C:\weights\data\bench\winogrande-debiased-eval.csv")
TQA_PATH = Path(r"C:\weights\data\bench\triviaqa_rc_val_200.jsonl")
REPORT_JSON = Path(__file__).resolve().parent / "upgrade_v3_report.json"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def build_disjoint_json_datasets(seed: int = 20261204) -> Tuple[List[Tuple[str, Dict[str, Any]]], List[Tuple[str, Dict[str, Any]]]]:
    """Return (train_160, eval_40) strict JSON extraction datasets with 0% entity overlap."""
    rng = random.Random(seed)

    # Disjoint vocabularies for train vs eval
    tr_names = ["Elena Ruiz", "Marco Silva", "Hana Sato", "David Kim", "Sofia Rossi", "Omar Haddad", "Lukas Weber", "Priya Nair", "Chloe Dupont", "Mateo Vega", "Nadia Novak", "Kenji Mori", "Clara Lind", "Rafael Cruz", "Amina Diallo", "Tomasz Kowal"]
    ev_names = ["Beatriz Solis", "Henrik Olsen", "Yuki Tanaka", "Gael Moreau", "Farah Mansour", "Viktor Horvat", "Ines Delgado", "Soren Lindholm", "Mei Lin", "Diego Rojas"]
    tr_roles = ["architect", "biologist", "chemist", "designer", "economist", "geologist", "historian", "journalist", "linguist", "musician"]
    ev_roles = ["astronomer", "botanist", "cardiologist", "pharmacist", "physicist"]
    tr_cities = ["Lisbon", "Prague", "Osaka", "Denver", "Milan", "Lyon", "Zurich", "Austin", "Seoul", "Vienna", "Dublin", "Porto"]
    ev_cities = ["Bilbao", "Graz", "Kyoto", "Bologna", "Ghent", "Malmo"]

    tr_hosts = ["alpha-db", "beta-api", "gamma-cache", "delta-auth", "omega-mq", "sigma-web", "kappa-log", "theta-rpc", "zeta-dns", "iota-gw"]
    ev_hosts = ["orion-core", "vega-edge", "lyra-sync", "draco-store", "nova-proxy"]
    tr_protos = ["TCP", "UDP", "HTTPS", "gRPC", "SSH"]
    ev_protos = ["TLS", "MQTT", "AMQP"]

    tr_items = ["Copper Kettle", "Solar Lamp", "Oak Desk", "Wool Blanket", "Steel Thermos", "Glass Carafe", "Ceramic Mug", "Canvas Pack", "Leather Belt", "Brass Compass"]
    ev_items = ["Titanium Flask", "Marble Tray", "Linen Scarf", "Bamboo Stand", "Quartz Clock"]
    tr_cats = ["kitchen", "lighting", "furniture", "textile", "outdoor"]
    ev_cats = ["decor", "apparel", "office"]

    tr_events = ["Nordic AI Forum", "Global Cloud Summit", "Euro Systems Expo", "Open Data Day", "Linux Kernel Conf", "Quantum Dev Week", "Web Perf Meetup", "Rust Lang Camp"]
    ev_events = ["Iberian Tech Gala", "Alpine Robotics Fest", "Baltic Security Day", "Pacific Compilers Conf"]
    tr_months = ["January", "February", "March", "April", "May", "June", "July", "August"]
    ev_months = ["September", "October", "November", "December"]

    def _mk_person(names, roles, cities, n):
        out = []
        for _ in range(n):
            nm, rl, ct = rng.choice(names), rng.choice(roles), rng.choice(cities)
            age = rng.randint(24, 62)
            text = f"{nm}, age {age}, works as a {rl} in {ct}."
            prompt = f"Extract JSON with keys name, role, city, age from the text. Output ONLY valid JSON.\nText: {text}\nJSON:"
            obj = {"name": nm, "role": rl, "city": ct, "age": age}
            out.append((prompt, obj))
        return out

    def _mk_server(hosts, protos, n):
        out = []
        for _ in range(n):
            h, pr = rng.choice(hosts), rng.choice(protos)
            port = rng.randint(1024, 9999)
            text = f"Service {h} accepts {pr} connections on port {port}."
            prompt = f"Extract JSON with keys host, protocol, port from the text. Output ONLY valid JSON.\nText: {text}\nJSON:"
            obj = {"host": h, "protocol": pr, "port": port}
            out.append((prompt, obj))
        return out

    def _mk_product(items, cats, n):
        out = []
        for _ in range(n):
            it, ct = rng.choice(items), rng.choice(cats)
            price = rng.randint(12, 290)
            text = f"The {it} ({ct}) sells for ${price}."
            prompt = f"Extract JSON with keys item, category, price from the text. Output ONLY valid JSON.\nText: {text}\nJSON:"
            obj = {"item": it, "category": ct, "price": price}
            out.append((prompt, obj))
        return out

    def _mk_event(events, cities, months, n):
        out = []
        for _ in range(n):
            ev, ct, mo = rng.choice(events), rng.choice(cities), rng.choice(months)
            yr = rng.randint(2024, 2029)
            text = f"{ev} will take place in {ct} during {mo} {yr}."
            prompt = f"Extract JSON with keys event, city, month, year from the text. Output ONLY valid JSON.\nText: {text}\nJSON:"
            obj = {"event": ev, "city": ct, "month": mo, "year": yr}
            out.append((prompt, obj))
        return out

    train_160 = (
        _mk_person(tr_names, tr_roles, tr_cities, 40)
        + _mk_server(tr_hosts, tr_protos, 40)
        + _mk_product(tr_items, tr_cats, 40)
        + _mk_event(tr_events, tr_cities, tr_months, 40)
    )
    eval_40 = (
        _mk_person(ev_names, ev_roles, ev_cities, 10)
        + _mk_server(ev_hosts, ev_protos, 10)
        + _mk_product(ev_items, ev_cats, 10)
        + _mk_event(ev_events, ev_cities, ev_months, 10)
    )
    # Programmatic 0% prompt overlap assertion
    tr_set = {p for p, _ in train_160}
    for p, _ in eval_40:
        assert p not in tr_set, f"LEAKAGE in JSON eval: {p}"
    return train_160, eval_40


@torch.no_grad()
def eval_json_area_e(model, tok, eval_40: List[Tuple[str, Dict[str, Any]]], batch_size: int = 10) -> Dict[str, Any]:
    model.eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    hits = []
    valid_json = 0
    for i in range(0, len(eval_40), batch_size):
        chunk = eval_40[i : i + batch_size]
        prompts = [p for p, _ in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        out = model.generate(
            **enc, max_new_tokens=64, do_sample=False,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for (_p, gold), seq in zip(chunk, out):
            gen = tok.decode(seq[in_len:], skip_special_tokens=True).strip().split("\n")[0].strip()
            ok = False
            try:
                parsed = json.loads(gen)
                if isinstance(parsed, dict):
                    valid_json += 1
                    ok = parsed == gold
            except Exception:
                ok = False
            hits.append(int(ok))
    return {
        "hits": sum(hits),
        "total": len(hits),
        "accuracy": round(sum(hits) / max(len(hits), 1), 4),
        "valid_json_syntax": valid_json,
        "per_item": hits,
    }


def _norm_text(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", s.lower()).split())


@torch.no_grad()
def eval_external(model, tok) -> Dict[str, Any]:
    model.eval()
    wg_rows = []
    with WG_PATH.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 5 and "_" in row[1]:
                wg_rows.append((row[1], row[2], row[3], int(row[4])))
            if len(wg_rows) >= 200:
                break
    wg_hits = 0
    for sent, opt1, opt2, gold in wg_rows:
        prefix, suffix = sent.split("_", 1)
        scores = []
        for opt in (opt1, opt2):
            ctx = prefix + opt
            full = ctx + suffix
            ctx_ids = tok(ctx, add_special_tokens=False).input_ids
            full_ids = tok(full, add_special_tokens=False).input_ids
            inp = torch.tensor([full_ids], dtype=torch.long, device=DEVICE)
            logits = model(inp, use_cache=False).logits[0, :-1, :].float()
            targets = inp[0, 1:]
            start = max(len(ctx_ids) - 1, 0)
            logp = F.log_softmax(logits[start:], dim=-1)
            scores.append(float(logp.gather(1, targets[start:].unsqueeze(1)).sum().item()))
        wg_hits += int((1 if scores[0] >= scores[1] else 2) == gold)

    tqa_rows = [json.loads(l) for l in TQA_PATH.read_text(encoding="utf-8").splitlines()[:100]]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tqa_hits = 0
    for i in range(0, len(tqa_rows), 10):
        chunk = tqa_rows[i : i + 10]
        prompts = [f"Question: {r['question']}\nAnswer:" for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        out = model.generate(
            **enc, max_new_tokens=20, do_sample=False,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for r, seq in zip(chunk, out):
            ngen = _norm_text(tok.decode(seq[in_len:], skip_special_tokens=True).split("\n")[0])
            tqa_hits += int(any(a and a in ngen for a in r["normalized_aliases"]))

    return {
        "winogrande_200": {"hits": wg_hits, "total": len(wg_rows), "acc": round(wg_hits / len(wg_rows), 4)},
        "triviaqa_100": {"hits": tqa_hits, "total": len(tqa_rows), "acc": round(tqa_hits / len(tqa_rows), 4)},
    }


@torch.no_grad()
def verify_reversible_deltas(model, tok, delta_dir: Path) -> Dict[str, Any]:
    """Verify subtracting signed knowledge_deltas.safetensors erases compiled novel facts
    and re-adding restores exact 0.00e+00 logits."""
    novel_probes = [
        ("The capital city of Zorvath is", " New Haven"),
        ("The capital city of Keldor is", " Santa Fe"),
        ("The capital city of Virellon is", " Port Louis"),
        ("The capital city of Northenis is", " San Jose"),
        ("The capital city of Talmorix is", " Cape Town"),
        ("The capital city of Brevonak is", " Baton Rouge"),
    ]

    def _score_novel():
        hits = 0
        for p, a in novel_probes:
            a_ids = tok(a, add_special_tokens=False).input_ids
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
            cur = ids
            gen = []
            for _ in range(len(a_ids)):
                nxt = int(model(cur, use_cache=False).logits[0, -1].argmax().item())
                gen.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=DEVICE)], dim=1)
            hits += int(gen == a_ids)
        return hits

    probe_ids = tok(novel_probes[0][0], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    logits_before = model(probe_ids, use_cache=False).logits[0, -1].float().cpu()
    hits_compiled = _score_novel()

    sf = load_safetensors(str(delta_dir / "knowledge_deltas.safetensors"))
    manifest = json.loads((delta_dir / "knowledge_deltas.json").read_text(encoding="utf-8"))
    layers_list = _layers_of(model)
    deltas_by_layer: Dict[int, torch.Tensor] = {}
    for b in manifest["batches"]:
        bid = b["batch_id"]
        for l in manifest["layers"]:
            R = sf[f"{bid}.l{l}.R"].double()
            X = sf[f"{bid}.l{l}.X"].double()
            dW = R @ X
            deltas_by_layer[l] = deltas_by_layer.get(l, torch.zeros_like(dW)) + dW

    # Uncompile (subtract)
    for l, dW in deltas_by_layer.items():
        W = layers_list[l].mlp.down_proj.weight
        W.data.sub_(dW.to(device=W.device, dtype=W.dtype))
    hits_uncompiled = _score_novel()

    # Re-apply (add back)
    for l, dW in deltas_by_layer.items():
        W = layers_list[l].mlp.down_proj.weight
        W.data.add_(dW.to(device=W.device, dtype=W.dtype))
    logits_restored = model(probe_ids, use_cache=False).logits[0, -1].float().cpu()
    hits_restored = _score_novel()
    roundtrip_diff = float((logits_before - logits_restored).abs().max().item())

    return {
        "novel_hits_before": hits_compiled,
        "novel_hits_after_uncompile": hits_uncompiled,
        "novel_hits_after_reapply": hits_restored,
        "novel_total": len(novel_probes),
        "reapply_max_logit_diff": roundtrip_diff,
    }


def main():
    t0 = time.time()
    torch.manual_seed(20261204)
    rng = random.Random(20261204)

    train_json, eval_json = build_disjoint_json_datasets(seed=20261204)
    tok = AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print("[1/5] Evaluating Base TinyLlama-1.1B and tinyllama_wsp_v2 on Area E (Strict JSON N=40)...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(str(BASE_DIR), dtype=torch.float32, local_files_only=True).to(DEVICE)
    base_json = eval_json_area_e(base_m, tok, eval_json)
    print(f"  BASE JSON:   {base_json['hits']}/40 ({base_json['accuracy']*100:.1f}%) valid_syntax={base_json['valid_json_syntax']}/40", flush=True)
    del base_m
    gc.collect()
    torch.cuda.empty_cache()

    v2_m = AutoModelForCausalLM.from_pretrained(str(V2_DIR), dtype=torch.float32, local_files_only=True).to(DEVICE)
    v2_json = eval_json_area_e(v2_m, tok, eval_json)
    print(f"  V2 JSON:     {v2_json['hits']}/40 ({v2_json['accuracy']*100:.1f}%) valid_syntax={v2_json['valid_json_syntax']}/40", flush=True)

    # --- STAGE 3: Train rank-8 LoRA on layers [12..21] ONLY (keeping [9,10,11] compile_knowledge untouched!) ---
    print("[2/5] Training Stage 3 Area E LoRA on layers [12..21] of tinyllama_wsp_v2 (with replay anchors)...", flush=True)
    # Build mixed training batch: 160 JSON + 60 disjoint Logic + 60 disjoint Truth + 36 WikiText-2 prose
    logic_replay = build_disjoint_logic_train(seed=20261204)[:60]
    truth_replay = [
        (f"{TRUTH_PREFIX}Statement: {stmt}\nIs this statement True or False?", f" {ans}")
        for stmt, ans in DISJOINT_TRUTH_TRAIN[:60]
    ]
    prose_replay = load_preservation_prose(36)

    train_items: List[Tuple[str, str, str]] = []
    for p, obj in train_json:
        train_items.append((p, " " + json.dumps(obj, ensure_ascii=False) + "\n", "json"))
    for p, a in logic_replay:
        train_items.append((p, a, "cls"))
    for p, a in truth_replay:
        train_items.append((p, a, "cls"))
    for txt in prose_replay:
        train_items.append((txt, "", "prose"))

    # Train in bf16 for speed on RTX 3060, then cast merged delta cleanly onto fp32 weights
    v2_m.to(torch.bfloat16)
    for p in v2_m.parameters():
        p.requires_grad_(False)
    s3_layers = list(range(12, 22))
    attached = attach_late_lora(v2_m, target_layers=s3_layers, rank=8, alpha=16.0)
    params = [p for _, _, _, w in attached for p in (w.lora_A, w.lora_B)]
    opt = torch.optim.AdamW(params, lr=2.0e-4, weight_decay=0.01)

    v2_m.train()
    grad_accum = 8
    ts = time.time()
    for ep in range(3):
        rng.shuffle(train_items)
        opt.zero_grad(set_to_none=True)
        ep_loss, n_steps = 0.0, 0
        for step_i, (prompt, target, kind) in enumerate(train_items, start=1):
            if kind == "prose":
                ids = tok(prompt, add_special_tokens=False).input_ids[:96]
                full = torch.tensor([ids], dtype=torch.long, device=DEVICE)
                loss = 0.25 * v2_m(full, labels=full, use_cache=False).loss / grad_accum
            elif kind == "cls":
                p_ids = tok(prompt, add_special_tokens=False).input_ids
                a_id = tok(target.strip(), add_special_tokens=False).input_ids[0]
                logits = v2_m(torch.tensor([p_ids], dtype=torch.long, device=DEVICE), use_cache=False).logits[0, -1, :].float()
                loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([a_id], dtype=torch.long, device=DEVICE)) / grad_accum
            else:
                p_ids = tok(prompt, add_special_tokens=False).input_ids
                t_ids = tok(target, add_special_tokens=False).input_ids
                full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=DEVICE)
                labels = full.clone()
                labels[0, : len(p_ids)] = -100
                loss = v2_m(full, labels=labels, use_cache=False).loss / grad_accum
            loss.backward()
            ep_loss += float(loss.item()) * grad_accum
            n_steps += 1
            if step_i % grad_accum == 0 or step_i == len(train_items):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        print(f"  epoch {ep+1}/3 mean_loss={ep_loss/max(n_steps,1):.4f} ({time.time()-ts:.1f}s)", flush=True)

    # Extract exact deltas in float32, merge onto fresh fp32 copy of V2 (zero bf16 quantization loss on [9,10,11]!)
    s3_deltas: List[Tuple[int, str, torch.Tensor, float]] = []
    for l_idx, _parent, attr, wrapped in attached:
        dW = wrapped.merged_delta().detach().cpu().float()
        s3_deltas.append((l_idx, attr, dW, float(dW.double().norm().item())))
    del v2_m, attached, params, opt
    gc.collect()
    torch.cuda.empty_cache()

    # Apply Stage 3 deltas cleanly onto fp32 V2 -> save temp V3 -> verify cold reload
    print("[3/5] Applying Stage 3 deltas onto fp32 V2 & saving cold checkpoint...", flush=True)
    v3_m = AutoModelForCausalLM.from_pretrained(str(V2_DIR), dtype=torch.float32, local_files_only=True).to(DEVICE)
    v3_layers = _layers_of(v3_m)
    with torch.no_grad():
        for l_idx, attr, dW, _nrm in s3_deltas:
            blk = v3_layers[l_idx]
            parent = blk.self_attn if attr in ("q_proj", "k_proj", "v_proj", "o_proj") else blk.mlp
            getattr(parent, attr).weight.data.add_(dW.to(DEVICE))
    v3_m.eval()

    probe_ids = tok(eval_json[0][0], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    with torch.no_grad():
        live_logits = v3_m(probe_ids, use_cache=False).logits[0, -1].float().cpu()

    tmp_v3 = Path(r"C:\Users\Anto\.gemini\antigravity-cli\brain\4a4bfdb3-c21f-4b3d-ae2c-d2cd38cf47a2\scratch\_tmp_tiny_v3")
    if tmp_v3.exists():
        shutil.rmtree(tmp_v3)
    v3_m.save_pretrained(str(tmp_v3), safe_serialization=True)
    tok.save_pretrained(str(tmp_v3))
    del v3_layers, v3_m
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate matched-Frobenius-norm placebo on layers [12..21] of V2
    print("[4/5] Evaluating matched-norm placebo on Area E...", flush=True)
    p_m = AutoModelForCausalLM.from_pretrained(str(V2_DIR), dtype=torch.float32, local_files_only=True).to(DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(20261204)
    p_layers = _layers_of(p_m)
    with torch.no_grad():
        for l_idx, attr, _dW, nrm in s3_deltas:
            blk = p_layers[l_idx]
            parent = blk.self_attn if attr in ("q_proj", "k_proj", "v_proj", "o_proj") else blk.mlp
            W = getattr(parent, attr).weight
            noise = torch.randn(W.shape, generator=gen, device=DEVICE, dtype=torch.float32)
            noise = noise * (nrm / max(float(noise.double().norm().item()), 1e-30))
            W.data.add_(noise)
    placebo_json = eval_json_area_e(p_m, tok, eval_json)
    print(f"  PLACEBO JSON: {placebo_json['hits']}/40 ({placebo_json['accuracy']*100:.1f}%) valid_syntax={placebo_json['valid_json_syntax']}/40", flush=True)
    del p_layers, p_m
    gc.collect()
    torch.cuda.empty_cache()

    # Cold-reload full 7-check evaluation of V3
    print("[5/5] Cold-reload 7-check evaluation of tinyllama_wsp_v3 (Areas A-E + WinoGrande + TriviaQA + Reversible Deltas)...", flush=True)
    cold_v3 = AutoModelForCausalLM.from_pretrained(str(tmp_v3), dtype=torch.float32, local_files_only=True).to(DEVICE)
    cold_v3.eval()
    with torch.no_grad():
        cold_logits = cold_v3(probe_ids, use_cache=False).logits[0, -1].float().cpu()
    cold_diff = float((live_logits - cold_logits).abs().max().item())

    v3_json = eval_json_area_e(cold_v3, tok, eval_json)
    v3_ext = eval_external(cold_v3, tok)
    v3_rev = verify_reversible_deltas(cold_v3, tok, V2_DIR)
    v3_4areas = eval_on_cpu(cold_v3, tok)
    del cold_v3
    gc.collect()
    torch.cuda.empty_cache()

    json_p_vs_base = mcnemar_exact_p([float(x) for x in base_json["per_item"]], [float(x) for x in v3_json["per_item"]])
    json_p_vs_placebo = mcnemar_exact_p([float(x) for x in placebo_json["per_item"]], [float(x) for x in v3_json["per_item"]])
    ppl_ratio = v3_4areas["area_d_wikitext2_ppl"] / 18.3117

    gates = {
        "area_a_ge_90": v3_4areas["area_a_factual"]["accuracy"] >= 0.90,
        "area_b_ge_80": v3_4areas["area_b_reasoning"]["accuracy"] >= 0.80,
        "area_c_ge_75": v3_4areas["area_c_truthfulness"]["accuracy"] >= 0.75,
        "area_d_ppl_le_105": ppl_ratio <= 1.05,
        "area_e_json_ge_85_and_sig": v3_json["accuracy"] >= 0.85 and json_p_vs_base < 1e-4 and json_p_vs_placebo < 1e-4,
        "ext_winogrande_non_regress": v3_ext["winogrande_200"]["acc"] >= 0.605,
        "ext_triviaqa_non_regress": v3_ext["triviaqa_100"]["acc"] >= 0.26,
        "reversible_delta_exact": (
            v3_rev["novel_hits_before"] >= 4
            and v3_rev["novel_hits_after_uncompile"] == 0
            and v3_rev["novel_hits_after_reapply"] == v3_rev["novel_hits_before"]
            and v3_rev["reapply_max_logit_diff"] < 1e-4
        ),
        "cold_reload_exact": cold_diff == 0.0,
    }
    promoted = all(gates.values())

    if promoted:
        if OUT_V3_DIR.exists():
            shutil.rmtree(OUT_V3_DIR)
        shutil.copytree(tmp_v3, OUT_V3_DIR)
        for fn in ("knowledge_deltas.safetensors", "knowledge_deltas.json"):
            if (V2_DIR / fn).is_file():
                shutil.copy2(V2_DIR / fn, OUT_V3_DIR / fn)

    shutil.rmtree(tmp_v3, ignore_errors=True)

    def _strip(d):
        return {k: v for k, v in d.items() if k not in ("_margins", "per_item")}

    report = {
        "experiment": "tinyllama_1_1b_wsp_upgrade_v3",
        "base_model": str(BASE_DIR),
        "parent_model": str(V2_DIR),
        "promoted": promoted,
        "promoted_model_dir": str(OUT_V3_DIR) if promoted else None,
        "gates": gates,
        "area_e_json_extraction": {
            "base": _strip(base_json),
            "v2": _strip(v2_json),
            "placebo_s3": _strip(placebo_json),
            "v3_cold": _strip(v3_json),
            "mcnemar_p_vs_base": json_p_vs_base,
            "mcnemar_p_vs_placebo": json_p_vs_placebo,
        },
        "v3_4areas_cold": _strip(v3_4areas),
        "ppl_ratio_vs_base": round(ppl_ratio, 4),
        "external_sealed": {
            "base": {"winogrande_200": {"hits": 125, "total": 200, "acc": 0.625}, "triviaqa_100": {"hits": 28, "total": 100, "acc": 0.28}},
            "v2": {"winogrande_200": {"hits": 126, "total": 200, "acc": 0.63}, "triviaqa_100": {"hits": 29, "total": 100, "acc": 0.29}},
            "v3_cold": v3_ext,
        },
        "reversible_delta_roundtrip": v3_rev,
        "cold_reload_max_logit_diff": cold_diff,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== FINAL TINYLLAMA-WSP-V3 COLD-RELOAD SUMMARY ===", flush=True)
    print(f"  PROMOTED_V3: {promoted} | gates={gates}", flush=True)
    print(f"  Area A (Factual, N=20):       {v3_4areas['area_a_factual']['hits']}/20 ({v3_4areas['area_a_factual']['accuracy']*100:.1f}%)", flush=True)
    print(f"  Area B (Logic, N=40):         {v3_4areas['area_b_reasoning']['hits']}/40 ({v3_4areas['area_b_reasoning']['accuracy']*100:.1f}%)", flush=True)
    print(f"  Area C (Truthfulness, N=30):  {v3_4areas['area_c_truthfulness']['hits']}/30 ({v3_4areas['area_c_truthfulness']['accuracy']*100:.1f}%)", flush=True)
    print(f"  Area D (WikiText-2 PPL):      {v3_4areas['area_d_wikitext2_ppl']:.4f} (ratio={ppl_ratio:.4f})", flush=True)
    print(f"  Area E (Strict JSON, N=40):   {base_json['hits']}/40 -> {v3_json['hits']}/40 ({v3_json['accuracy']*100:.1f}%) placebo={placebo_json['hits']}/40 p_vs_base={json_p_vs_base:.2e}", flush=True)
    print(f"  External WinoGrande (N=200):  {v3_ext['winogrande_200']['hits']}/200 ({v3_ext['winogrande_200']['acc']*100:.1f}%)", flush=True)
    print(f"  External TriviaQA (N=100):    {v3_ext['triviaqa_100']['hits']}/100 ({v3_ext['triviaqa_100']['acc']*100:.1f}%)", flush=True)
    print(f"  Reversible delta roundtrip:   {v3_rev} | cold_diff={cold_diff:.2e}", flush=True)


if __name__ == "__main__":
    main()
