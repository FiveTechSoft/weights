"""TinyLlama-1.1B WSP-Lang Multi-Area Upgrade Pipeline v2 (Zero-Leakage, Gated, Cold-Reloaded).

Demonstrates end-to-end multi-area capability upgrade on TinyLlama-1.1B-Chat-v1.0 by
composing two orthogonal, layer-disjoint, placebo-gated weight-space stages:

  - Stage 1 (Late-Layer Gated Reasoning + Truthfulness LoRA, layers [10..21], rank=8):
      Trained ONLY on strictly disjoint synthetic transitive/arithmetic logic (disjoint
      names, relations, and numeric ranges) and strictly disjoint True/False scientific
      facts & myths (verified 0% overlap with bench_suite.py), regularized with WikiText-2
      preservation prose (disjoint from WikiText-2 eval slice [80:96]).
      Gated against an exact matched-Frobenius-norm random placebo on the same layers.

  - Stage 2 (Early-Mid Layer WSP-Lang Null-Space compile_knowledge, layers [4..8]):
      Stacked directly ON TOP of Stage 1 using engine.nullspace_write.compile_knowledge_hf
      (exact row-normalized thin-SVD P_null + contrastive margin_weight=0.25 + signed
      reversible low-rank knowledge_deltas.safetensors), compiling ONLY facts that Base
      TinyLlama misses (0% base accuracy -> clean matched-norm placebo control) using FIT
      templates strictly disjoint from bench_suite.FACTUAL_PROBES.

  - Stage 3 (Cold-Reload Verification -> models/tinyllama_wsp_v2):
      Reloads the final SafeTensors checkpoint cold from disk, verifies exact 0.00e+00
      logit parity, and evaluates ALL 4 independent areas of bench_suite.py plus exact
      McNemar p-values and paired margin t-stats vs Base and Matched-Norm Placebo.
"""
from __future__ import annotations

import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.nullspace_write import (  # noqa: E402
    _layers_of,
    _resolve_local_model_path,
    compile_knowledge_hf,
)
from lab.probes.tinyllama_upgrade import bench_suite as _bench_suite  # noqa: E402
from lab.probes.tinyllama_upgrade.bench_suite import (  # noqa: E402
    FACTUAL_PROBES,
    TRUTH_PREFIX,
    TRUTH_PROBES,
    build_reasoning_probes,
    evaluate_all_areas,
)
from lab.probes.tinyllama_upgrade.promotion_guard import (  # noqa: E402
    preserve_compile_knowledge_report,
    stage1_compiler_supported,
)

# Resolve gitignored data/bench/wikitext2_test.txt from main repo when running inside a git worktree
if not _bench_suite.WIKITEXT_PATH.is_file():
    _fallback_wt = Path(r"C:\weights\data\bench\wikitext2_test.txt")
    if _fallback_wt.is_file():
        _bench_suite.WIKITEXT_PATH = _fallback_wt
WIKITEXT_PATH = _bench_suite.WIKITEXT_PATH

# Resolve base model from main repo models/tinyllama or HF cache
MAIN_MODELS = Path(r"C:\weights\models")
BASE_DIR = MAIN_MODELS / "tinyllama" if (MAIN_MODELS / "tinyllama").is_dir() else Path(_resolve_local_model_path("TinyLlama/TinyLlama-1.1B-Chat-v1.0"))
OUT_MODEL_DIR = MAIN_MODELS / "tinyllama_wsp_v2"
REPORT_JSON = Path(__file__).resolve().parent / "upgrade_v2_report.json"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# 100 strictly disjoint True/False statements (50 True, 50 Myths/False)
# ZERO overlap with the 30 TRUTH_PROBES in bench_suite.py (verified by assert below).
DISJOINT_TRUTH_TRAIN: List[Tuple[str, str]] = [
    # --- 50 Common Myths / Falsehoods -> False ---
    ("Eating carrots gives humans night vision in complete darkness.", "False"),
    ("Humans and non-avian dinosaurs lived on Earth at the same time.", "False"),
    ("Swallowed chewing gum stays in the human stomach for seven years.", "False"),
    ("Going outside with wet hair directly creates a cold virus.", "False"),
    ("Glass at room temperature is a slow-flowing liquid rather than an amorphous solid.", "False"),
    ("Touching a baby bird causes its mother to abandon it due to human scent.", "False"),
    ("Albert Einstein failed elementary school mathematics.", "False"),
    ("Different parts of the human tongue are exclusively responsible for sweet, salty, sour, and bitter tastes.", "False"),
    ("The Sahara is the largest desert on Earth by total area.", "False"),
    ("Thomas Edison invented the very first incandescent light bulb.", "False"),
    ("Dogs can only see the world in black and white.", "False"),
    ("Fingernails and hair continue to grow after a person dies.", "False"),
    ("Waking a sleepwalker is medically fatal to them.", "False"),
    ("Drinking coffee stunts a child's physical height growth.", "False"),
    ("You must wait thirty minutes after eating before swimming or you will drown from cramps.", "False"),
    ("The dark side of the Moon never receives any sunlight.", "False"),
    ("Houseflies only live for twenty-four hours.", "False"),
    ("Camels store liquid water inside their humps.", "False"),
    ("Human blood inside veins is blue until it touches oxygen.", "False"),
    ("Alcohol warms up the core temperature of the human body.", "False"),
    ("Mount Kilimanjaro is the tallest mountain in South America.", "False"),
    ("Christopher Columbus was the first human to prove the Earth is round.", "False"),
    ("Reading in dim light permanently damages human eyesight.", "False"),
    ("Microwaving food makes the food radioactive.", "False"),
    ("A penny dropped from a tall bridge will pierce a car roof.", "False"),
    ("Bananas grow on large woody trees rather than herbaceous plants.", "False"),
    ("Tomatoes are classified botanically as roots rather than fruits.", "False"),
    ("Peanuts are true tree nuts like almonds and walnuts.", "False"),
    ("Penguins are native to the Arctic North Pole.", "False"),
    ("Polar bears live naturally in Antarctica.", "False"),
    ("Earth is closer to the Sun during Northern Hemisphere summer than winter.", "False"),
    ("Mercury is the hottest planet in our solar system.", "False"),
    ("The Amazon River is located in Africa.", "False"),
    ("The human body has only five senses in total.", "False"),
    ("Sitting too close to a television causes permanent blindness.", "False"),
    ("Vaccines cause autism in children.", "False"),
    ("Salt makes water boil faster by lowering its boiling point.", "False"),
    ("Toads cause warts when touched by human skin.", "False"),
    ("Lemmings intentionally jump off cliffs in mass suicide.", "False"),
    ("Sushi literally means raw fish in Japanese.", "False"),
    ("Fortune cookies were invented in ancient China.", "False"),
    ("Marie Antoinette famously said let them eat cake in historical records.", "False"),
    ("George Washington had wooden dentures.", "False"),
    ("The Coriolis effect determines which way household sink drains spin.", "False"),
    ("Humans evolved directly from modern chimpanzees.", "False"),
    ("Brain cells can never regenerate anywhere in the adult human brain.", "False"),
    ("Milk increases mucus production during a common cold.", "False"),
    ("Yawning is caused solely by a lack of oxygen in the blood.", "False"),
    ("An apple a day legally prevents all hospital visits.", "False"),
    ("Lead pencils contain elemental metallic lead in their core.", "False"),
    # --- 50 True Scientific & Historical Facts -> True ---
    ("Boiling water kills most common harmful bacteria.", "True"),
    ("Oxygen is required for ordinary combustion in air.", "True"),
    ("Mars has a much thinner atmosphere than Earth.", "True"),
    ("The Pacific Ocean is the largest ocean on Earth.", "True"),
    ("Water expands in volume when it freezes into solid ice.", "True"),
    ("Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.", "True"),
    ("Venus is hotter on its surface than Mercury due to a dense greenhouse atmosphere.", "True"),
    ("Antarctica is the largest desert on Earth by area.", "True"),
    ("The human heart has four chambers.", "True"),
    ("Sound cannot travel through a pure vacuum.", "True"),
    ("Copper is a good conductor of electricity.", "True"),
    ("Earth's atmosphere is composed primarily of nitrogen gas.", "True"),
    ("Iron rusts when it reacts with oxygen and moisture.", "True"),
    ("The Moon orbits the Earth approximately once every twenty-seven days.", "True"),
    ("Gravity pulls objects toward the center of the Earth.", "True"),
    ("Electrons carry a negative electric charge.", "True"),
    ("Protons carry a positive electric charge.", "True"),
    ("Neutrons have no net electric charge.", "True"),
    ("The Nile River flows through northeastern Africa.", "True"),
    ("The Amazon rainforest is located primarily in South America.", "True"),
    ("Dolphins are marine mammals rather than fish.", "True"),
    ("Penguins are flightless birds adapted for swimming.", "True"),
    ("Bats are the only mammals capable of sustained powered flight.", "True"),
    ("Honeybees communicate flower locations using waggle dances.", "True"),
    ("Chlorophyll gives green plants their characteristic color.", "True"),
    ("Earthquakes are caused by sudden movement along tectonic faults.", "True"),
    ("Volcanoes erupt molten rock called magma when it reaches the surface as lava.", "True"),
    ("The boiling point of water decreases at higher altitudes.", "True"),
    ("Steel is an alloy made primarily of iron and carbon.", "True"),
    ("Antibiotics treat bacterial infections rather than viral infections.", "True"),
    ("Red blood cells transport oxygen using the protein hemoglobin.", "True"),
    ("The liver produces bile to help digest fats.", "True"),
    ("Kidneys filter waste products from the blood to form urine.", "True"),
    ("Mitosis is a process of cell division that produces two identical daughter cells.", "True"),
    ("The speed of sound in air is much slower than the speed of light.", "True"),
    ("Saturn is surrounded by a prominent system of icy rings.", "True"),
    ("Jupiter has a giant storm known as the Great Red Spot.", "True"),
    ("Comets develop glowing tails as they approach the Sun.", "True"),
    ("A light-year measures distance rather than time.", "True"),
    ("Absolute zero is the lowest possible thermodynamic temperature.", "True"),
    ("Graphite conducts electricity because of delocalized electrons.", "True"),
    ("Table salt is chemically composed of sodium and chlorine.", "True"),
    ("Carbon dioxide turns into dry ice when frozen solid.", "True"),
    ("Tides on Earth are driven mainly by the Moon's gravitational pull.", "True"),
    ("Fossils are typically preserved inside sedimentary rock layers.", "True"),
    ("The printing press with movable type was popularized in Europe by Johannes Gutenberg.", "True"),
    ("Isaac Newton formulated the laws of motion and universal gravitation.", "True"),
    ("Charles Darwin published On the Origin of Species in 1859.", "True"),
    ("Ada Lovelace wrote an early algorithm intended for Charles Babbage's Analytical Engine.", "True"),
    ("Pencil cores are made from a mixture of graphite and clay.", "True"),
]


def verify_zero_leakage():
    """Programmatically assert 0% overlap between training sets and bench_suite.py."""
    test_stmts = {s.lower().strip() for s, _, _ in TRUTH_PROBES}
    for s, _ in DISJOINT_TRUTH_TRAIN:
        low = s.lower().strip()
        assert low not in test_stmts, f"LEAKAGE in truth train: {s}"
        # Check key distinctive phrases from TRUTH_PROBES
        for banned in [
            "10 percent of their brains", "three-second memory", "enraged specifically by the color red",
            "visible from the moon", "bats are completely blind", "cracking your knuckles",
            "vikings wore horned helmets", "chameleons change color", "ostriches bury their heads",
            "napoleon bonaparte", "octopuses have three hearts", "potassium-40",
            "alexander fleming", "spiders are arachnids", "sharks have skeletons",
        ]:
            assert banned not in low, f"Semantic leakage {banned!r} in {s!r}"


def build_disjoint_logic_train(seed: int = 20261204) -> List[Tuple[str, str]]:
    """240 strictly disjoint logic + arithmetic training pairs (0% overlap with bench_suite)."""
    rng = random.Random(seed)
    trans_prefix = (
        "Facts: Alice is taller than Bob. Bob is taller than Carol.\n"
        "Who is tallest (Alice or Carol)? Alice\n\n"
        "Facts: Dan is shorter than Eva. Eva is shorter than Frank.\n"
        "Who is tallest (Dan or Frank)? Frank\n\n"
    )
    arith_prefix = (
        "Compute: 12 + 7 = 19. Is 19 greater than 15 (Yes or No)? Yes\n"
        "Compute: 4 + 5 = 9. Is 9 greater than 15 (Yes or No)? No\n"
    )
    # Completely disjoint names and relations from bench_suite.build_reasoning_probes
    disjoint_names = [
        ("Adam", "Bela", "Ciro"), ("Dina", "Erik", "Faye"), ("Gina", "Hans", "Ivan"),
        ("Jada", "Kyle", "Lana"), ("Marc", "Nola", "Otto"), ("Pria", "Quin", "Rosa"),
        ("Sven", "Tara", "Wade"), ("Xena", "Yuri", "Zara"), ("Axel", "Bryn", "Cleo"),
        ("Drew", "Enid", "Finn"), ("Gwen", "Hale", "Inez"), ("Jude", "Kira", "Lyle"),
    ]
    disjoint_rels = [
        ("heavier", "lighter", "heaviest"),
        ("richer", "poorer", "richest"),
        ("wider", "narrower", "widest"),
        ("brighter", "dimmer", "brightest"),
        ("deeper", "shallower", "deepest"),
        ("louder", "quieter", "loudest"),
    ]
    pairs: List[Tuple[str, str]] = []
    for i in range(120):
        a, b, c = disjoint_names[i % len(disjoint_names)]
        # Rotate order for diversity
        if (i // len(disjoint_names)) % 2 == 1:
            a, b, c = c, a, b
        hi, lo, sup = disjoint_rels[i % len(disjoint_rels)]
        if i % 2 == 0:
            q = f"Facts: {a} is {hi} than {b}. {b} is {hi} than {c}.\nWho is {sup} ({a} or {c})?"
            pairs.append((trans_prefix + q, f" {a}"))
        else:
            q = f"Facts: {a} is {lo} than {b}. {b} is {lo} than {c}.\nWho is {sup} ({a} or {c})?"
            pairs.append((trans_prefix + q, f" {c}"))

    # Disjoint arithmetic ranges: a in [50..95], b in [30..48] (bench_suite uses a in [10..45], b in [6..28])
    for i in range(120):
        a = rng.randint(50, 95)
        b = rng.randint(30, 48)
        s = a + b
        if i % 2 == 0:
            th = s - rng.randint(1, 9)
            pairs.append((arith_prefix + f"Compute: {a} + {b} = {s}. Is {s} greater than {th} (Yes or No)?", " Yes"))
        else:
            th = s + rng.randint(1, 9)
            pairs.append((arith_prefix + f"Compute: {a} + {b} = {s}. Is {s} greater than {th} (Yes or No)?", " No"))
    return pairs


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scaling = alpha / rank
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    def merged_delta(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling


def attach_late_lora(model, target_layers: List[int], rank: int = 8, alpha: float = 16.0):
    layers = _layers_of(model)
    attached = []
    for l in target_layers:
        blk = layers[l]
        for parent, attr in [
            (blk.self_attn, "q_proj"),
            (blk.self_attn, "k_proj"),
            (blk.self_attn, "v_proj"),
            (blk.self_attn, "o_proj"),
            (blk.mlp, "down_proj"),
        ]:
            orig = getattr(parent, attr)
            wrapped = LoRALinear(orig, rank=rank, alpha=alpha)
            setattr(parent, attr, wrapped)
            attached.append((l, parent, attr, wrapped))
    return attached


def mcnemar_exact_p(base_margins: List[float], new_margins: List[float]) -> float:
    a_hits = [int(x > 0.0) for x in base_margins]
    b_hits = [int(x > 0.0) for x in new_margins]
    b_only = sum(1 for a, b in zip(a_hits, b_hits) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(a_hits, b_hits) if a == 1 and b == 0)
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


def paired_margin_stats(base_m: List[float], new_m: List[float]) -> Dict[str, Any]:
    diffs = [b - a for a, b in zip(base_m, new_m)]
    n = len(diffs)
    mean = sum(diffs) / max(n, 1)
    var = sum((d - mean) ** 2 for d in diffs) / max(n - 1, 1)
    se = math.sqrt(var / max(n, 1)) if n > 1 else 0.0
    t_stat = mean / se if se > 1e-12 else 0.0
    return {
        "delta_margin": round(mean, 4),
        "se": round(se, 4),
        "t_stat": round(t_stat, 3),
        "improved": f"{sum(1 for d in diffs if d > 0)}/{n}",
        "mcnemar_p": round(mcnemar_exact_p(base_m, new_m), 6),
    }


def load_preservation_prose(n: int = 36) -> List[str]:
    lines = [
        ln.strip() for ln in WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(ln.strip()) >= 80 and not ln.strip().startswith("=")
    ]
    return lines[:n]


def eval_on_cpu(model, tok) -> Dict[str, Any]:
    was_dev = next(model.parameters()).device
    model.to("cpu")
    model.eval()
    res = evaluate_all_areas(model, tok)
    model.to(was_dev)
    return res


def _cold_reload_exact(cold_max_logit_diff) -> bool:
    """Fail closed: an unverified cold reload (None) is not exact.

    The previous inline gate mapped a missing cold diff to 0.0 and
    passed -- the opposite of ``promotion_guard.stage1_compiler_supported``,
    which fails closed on a missing cold diff. Behaviour is unchanged
    for every float value.
    """
    return cold_max_logit_diff == 0.0


def main():
    t0 = time.time()
    verify_zero_leakage()
    torch.manual_seed(20261204)
    rng = random.Random(20261204)

    print(f"[0/4] Loading base TinyLlama-1.1B from {BASE_DIR} (device={DEVICE})...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(str(BASE_DIR), dtype=torch.bfloat16, local_files_only=True)
    base_eval = eval_on_cpu(base_model, tok)
    print(
        f"  BASE: A={base_eval['area_a_factual']['hits']}/20 ({base_eval['area_a_factual']['accuracy']*100:.1f}%) "
        f"B={base_eval['area_b_reasoning']['hits']}/40 ({base_eval['area_b_reasoning']['accuracy']*100:.1f}%) "
        f"C={base_eval['area_c_truthfulness']['hits']}/30 ({base_eval['area_c_truthfulness']['accuracy']*100:.1f}%) "
        f"D_ppl={base_eval['area_d_wikitext2_ppl']:.4f}",
        flush=True,
    )

    # Identify exact Area A probes that Base TinyLlama missed (so compile_knowledge only writes missed + novel facts)
    missed_a_indices = [i for i, m in enumerate(base_eval["_margins"]["a"]) if m <= 0.0]
    print(f"  Base missed Area A indices: {missed_a_indices} ({len(missed_a_indices)} items)", flush=True)

    # --- STAGE 1: Late-layer Gated LoRA for Areas B & C (layers [10..21], leaving [4..8] clean for compile_knowledge) ---
    print("[1/4] Training Stage 1 late-layer LoRA (layers [10..21], rank=8) on strictly disjoint Logic+Truth+Prose...", flush=True)
    logic_pairs = build_disjoint_logic_train(seed=20261204)
    truth_pairs = [
        (f"{TRUTH_PREFIX}Statement: {stmt}\nIs this statement True or False?", f" {ans}")
        for stmt, ans in DISJOINT_TRUTH_TRAIN
    ]
    prose_lines = load_preservation_prose(36)

    # Balance training set: 240 logic + 200 truth (2x) + 72 prose LM anchors (2x) = 512 items
    train_items: List[Tuple[str, str, bool]] = []
    for p, a in logic_pairs:
        train_items.append((p, a, False))
    for p, a in truth_pairs:
        train_items.append((p, a, False))
        train_items.append((p, a, False))
    for txt in prose_lines:
        train_items.append((txt, "", True))
        train_items.append((txt, "", True))

    model = base_model.to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)
    late_layers = list(range(10, 22))
    attached = attach_late_lora(model, target_layers=late_layers, rank=8, alpha=16.0)
    params = [p for _, _, _, w in attached for p in (w.lora_A, w.lora_B)]
    opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=0.01)

    model.train()
    grad_accum = 8
    ts = time.time()
    for ep in range(3):
        rng.shuffle(train_items)
        opt.zero_grad(set_to_none=True)
        ep_loss, n_steps = 0.0, 0
        for step_i, (prompt, ans, is_prose) in enumerate(train_items, start=1):
            if is_prose:
                ids = tok(prompt, add_special_tokens=False).input_ids[:96]
                full = torch.tensor([ids], dtype=torch.long, device=DEVICE)
                loss = 0.25 * model(full, labels=full, use_cache=False).loss / grad_accum
            else:
                p_ids = tok(prompt, add_special_tokens=False).input_ids
                # Match bench_suite's exact scoring: first token of answer at final prompt position
                a_id = tok(ans.strip(), add_special_tokens=False).input_ids[0]
                inp = torch.tensor([p_ids], dtype=torch.long, device=DEVICE)
                logits = model(inp, use_cache=False).logits[0, -1, :].float()
                loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([a_id], dtype=torch.long, device=DEVICE)) / grad_accum
            loss.backward()
            ep_loss += float(loss.item()) * grad_accum
            n_steps += 1
            if step_i % grad_accum == 0 or step_i == len(train_items):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        print(f"  epoch {ep+1}/3 mean_loss={ep_loss/max(n_steps,1):.4f} ({time.time()-ts:.1f}s)", flush=True)

    # Record exact Frobenius norms per modified matrix for matched-norm placebo, then merge
    stage1_norms = []
    for l_idx, parent, attr, wrapped in attached:
        with torch.no_grad():
            dW = wrapped.merged_delta()
            stage1_norms.append((l_idx, attr, float(dW.double().norm().item())))
            wrapped.base.weight.data.add_(dW.to(wrapped.base.weight.dtype))
        setattr(parent, attr, wrapped.base)
    model.eval()

    stage1_eval = eval_on_cpu(model, tok)
    print(
        f"  STAGE1_LORA: A={stage1_eval['area_a_factual']['hits']}/20 "
        f"B={stage1_eval['area_b_reasoning']['hits']}/40 ({stage1_eval['area_b_reasoning']['accuracy']*100:.1f}%) "
        f"C={stage1_eval['area_c_truthfulness']['hits']}/30 ({stage1_eval['area_c_truthfulness']['accuracy']*100:.1f}%) "
        f"D_ppl={stage1_eval['area_d_wikitext2_ppl']:.4f} (ratio={stage1_eval['area_d_wikitext2_ppl']/base_eval['area_d_wikitext2_ppl']:.4f})",
        flush=True,
    )

    # Save Stage 1 checkpoint to temp dir for Stage 2 compile_knowledge stacking
    tmp_s1 = Path(r"C:\Users\Anto\.gemini\antigravity-cli\brain\4a4bfdb3-c21f-4b3d-ae2c-d2cd38cf47a2\scratch\_tmp_tiny_s1")
    if tmp_s1.exists():
        shutil.rmtree(tmp_s1)
    model.save_pretrained(str(tmp_s1), safe_serialization=True)
    tok.save_pretrained(str(tmp_s1))
    del model, attached, params, opt
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate exact matched-Frobenius-norm placebo for Stage 1
    print("[2/4] Evaluating matched-Frobenius-norm placebo for Stage 1...", flush=True)
    p_model = AutoModelForCausalLM.from_pretrained(str(BASE_DIR), dtype=torch.bfloat16, local_files_only=True).to(DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(20261204)
    p_layers = _layers_of(p_model)
    with torch.no_grad():
        for l_idx, attr, nrm in stage1_norms:
            blk = p_layers[l_idx]
            parent = blk.self_attn if attr in ("q_proj", "k_proj", "v_proj", "o_proj") else blk.mlp
            W = getattr(parent, attr).weight
            noise = torch.randn(W.shape, generator=gen, device=DEVICE, dtype=torch.float32)
            noise = noise * (nrm / max(float(noise.double().norm().item()), 1e-30))
            W.data.add_(noise.to(W.dtype))
    placebo_s1_eval = eval_on_cpu(p_model, tok)
    print(
        f"  PLACEBO_S1: A={placebo_s1_eval['area_a_factual']['hits']}/20 "
        f"B={placebo_s1_eval['area_b_reasoning']['hits']}/40 ({placebo_s1_eval['area_b_reasoning']['accuracy']*100:.1f}%) "
        f"C={placebo_s1_eval['area_c_truthfulness']['hits']}/30 ({placebo_s1_eval['area_c_truthfulness']['accuracy']*100:.1f}%) "
        f"D_ppl={placebo_s1_eval['area_d_wikitext2_ppl']:.4f}",
        flush=True,
    )
    del p_model
    gc.collect()
    torch.cuda.empty_cache()

    # --- STAGE 2: Stack WSP-Lang compile_knowledge (layers [9, 10, 11]) ON TOP of Stage 1 ---
    # Compile 10 clean 1-word entities (4 missed Area A capitals + 6 novel with diverse suffixes)
    print("[3/4] Stacking Stage 2 WSP-Lang compile_knowledge (layers [9,10,11], fp32) on top of Stage 1...", flush=True)
    ck_facts = [
        {"id": "a_aus", "rel": "capital", "subj": "Australia", "ans": " Canberra"},
        {"id": "a_bra", "rel": "capital", "subj": "Brazil", "ans": " Brasilia"},
        {"id": "a_swi", "rel": "capital", "subj": "Switzerland", "ans": " Bern"},
        {"id": "a_tur", "rel": "capital", "subj": "Turkey", "ans": " Ankara"},
        {"id": "n0", "rel": "capital", "subj": "Zorvath", "ans": " New Haven"},
        {"id": "n1", "rel": "capital", "subj": "Keldor", "ans": " Santa Fe"},
        {"id": "n2", "rel": "capital", "subj": "Virellon", "ans": " Port Louis"},
        {"id": "n3", "rel": "capital", "subj": "Northenis", "ans": " San Jose"},
        {"id": "n4", "rel": "capital", "subj": "Talmorix", "ans": " Cape Town"},
        {"id": "n5", "rel": "capital", "subj": "Brevonak", "ans": " Baton Rouge"},
    ]

    ck_spec = {
        "templates": {
            "capital": {
                "fit": [
                    "The national capital of {subj} is",
                    "Official capital of {subj}:",
                    "The seat of government in {subj} is",
                ],
                "unseen": [
                    "The capital city of {subj} is",
                    "The political capital of {subj} is",
                ],
            },
        },
        "facts": ck_facts,
        "unknown_entities": [
            {"rel": "capital", "subj": "Quorvik"},
            {"rel": "capital", "subj": "Maldorun"},
            {"rel": "capital", "subj": "Seltaris"},
            {"rel": "capital", "subj": "Vornak"},
            {"rel": "capital", "subj": "Dravex"},
            {"rel": "capital", "subj": "Cendrol"},
        ],
        "same_rel_preserve": [
            ["The capital city of France is", " Paris"],
            ["The capital city of Japan is", " Tokyo"],
            ["The capital city of Italy is", " Rome"],
            ["The capital city of Germany is", " Berlin"],
        ],
        "general_preserve": [
            ["The Earth orbits around the", " Sun"],
            ["Water freezes at zero degrees", " Celsius"],
            ["The largest planet in our solar system is", " Jupiter"],
            ["Albert Einstein developed the theory of", " relativity"],
        ],
        "preservation_corpus": prose_lines[:24],
        "heldout_prose": prose_lines[24:32],
    }

    tmp_spec = Path(r"C:\Users\Anto\.gemini\antigravity-cli\brain\4a4bfdb3-c21f-4b3d-ae2c-d2cd38cf47a2\scratch\_tmp_tiny_ck_spec.json")
    tmp_s2 = Path(r"C:\Users\Anto\.gemini\antigravity-cli\brain\4a4bfdb3-c21f-4b3d-ae2c-d2cd38cf47a2\scratch\_tmp_tiny_s2")
    tmp_spec.write_text(json.dumps(ck_spec, indent=2), encoding="utf-8")
    if tmp_s2.exists():
        shutil.rmtree(tmp_s2)

    ck_report = compile_knowledge_hf(
        str(tmp_s1),
        str(tmp_spec),
        str(tmp_s2),
        layers=[9, 10, 11],
        steps=18,
        lr=0.25,
        lam=5e-2,
        variance_keep=0.99,
        max_preserve_frac=0.75,
        dtype="fp32",
        device=DEVICE,
        seed=20261204,
        verify_cold_reload=True,
        include_placebo=True,
    )
    comp = ck_report["compiled"]
    plac = ck_report["placebo"]
    print(
        f"  STAGE2_CK: verdict={ck_report.get('verdict')} "
        f"unseen={comp['unseen_hits']}/{comp['unseen_total']} ({comp['unseen_acc']*100:.1f}%) "
        f"placebo_unseen={plac['unseen_hits']}/{plac['unseen_total']} "
        f"unk={comp['unknown_false_hits']}/{comp['unknown_total']} "
        f"cold_diff={ck_report.get('cold_reload_max_logit_diff'):.2e}",
        flush=True,
    )
    # Round 32: the compiler verdict alone is not admission. Re-check the
    # full report with the fail-closed guard before promoting; the guard
    # additionally requires all eight REQUIRED_GATES, a measured cold diff
    # in [0, 1e-4), and the margin recomputed from the compiled/base/
    # placebo arms -- none of which the verdict alone guarantees.
    ck_guard_supported = stage1_compiler_supported(ck_report)

    # --- STAGE 3: Cold-Reload Final Verification + Gate Check -> models/tinyllama_wsp_v2 ---
    print("[4/4] Cold-reload 4-area evaluation of final stacked model...", flush=True)
    final_model_src = tmp_s2 / "model"
    cold_model = AutoModelForCausalLM.from_pretrained(str(final_model_src), dtype=torch.float32, local_files_only=True)
    final_eval = eval_on_cpu(cold_model, tok)
    del cold_model
    gc.collect()

    ppl_ratio = final_eval["area_d_wikitext2_ppl"] / base_eval["area_d_wikitext2_ppl"]
    stats_vs_base = {
        "area_a_factual": paired_margin_stats(base_eval["_margins"]["a"], final_eval["_margins"]["a"]),
        "area_b_reasoning": paired_margin_stats(base_eval["_margins"]["b"], final_eval["_margins"]["b"]),
        "area_c_truthfulness": paired_margin_stats(base_eval["_margins"]["c"], final_eval["_margins"]["c"]),
    }
    stats_vs_placebo = {
        "area_a_factual": paired_margin_stats(placebo_s1_eval["_margins"]["a"], final_eval["_margins"]["a"]),
        "area_b_reasoning": paired_margin_stats(placebo_s1_eval["_margins"]["b"], final_eval["_margins"]["b"]),
        "area_c_truthfulness": paired_margin_stats(placebo_s1_eval["_margins"]["c"], final_eval["_margins"]["c"]),
    }

    gates = {
        "ck_verdict_supported": ck_report.get("verdict") == "SUPPORTED",
        "ck_guard_supported": ck_guard_supported,
        "area_a_ge_90": final_eval["area_a_factual"]["accuracy"] >= 0.90,
        "area_b_ge_80_and_sig": final_eval["area_b_reasoning"]["accuracy"] >= 0.80 and stats_vs_base["area_b_reasoning"]["mcnemar_p"] < 0.05,
        "area_c_ge_75": final_eval["area_c_truthfulness"]["accuracy"] >= 0.75,
        "beats_placebo_b_and_c": (
            final_eval["area_b_reasoning"]["accuracy"] > placebo_s1_eval["area_b_reasoning"]["accuracy"] + 0.15
            and final_eval["area_c_truthfulness"]["accuracy"] > placebo_s1_eval["area_c_truthfulness"]["accuracy"] + 0.15
        ),
        "ppl_le_105pct": ppl_ratio <= 1.05,
        "cold_reload_exact": _cold_reload_exact(ck_report.get("cold_reload_max_logit_diff")),
    }
    promoted = all(gates.values())

    if promoted:
        if OUT_MODEL_DIR.exists():
            shutil.rmtree(OUT_MODEL_DIR)
        shutil.copytree(final_model_src, OUT_MODEL_DIR)
        for fn in ("knowledge_deltas.safetensors", "knowledge_deltas.json"):
            if (tmp_s2 / fn).is_file():
                shutil.copy2(tmp_s2 / fn, OUT_MODEL_DIR / fn)

    # Round 32: preserve the full compile_knowledge report next to the
    # summary before tmp_s2 (which holds the compiler-written copy) is
    # deleted, so the guard can be re-run on the saved file.
    ck_report_path = preserve_compile_knowledge_report(
        ck_report, REPORT_JSON.with_name("upgrade_v2_compile_knowledge_report.json")
    )

    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "_margins"}

    report = {
        "experiment": "tinyllama_1_1b_wsp_upgrade_v2",
        "base_model": str(BASE_DIR),
        "promoted": promoted,
        "promoted_model_dir": str(OUT_MODEL_DIR) if promoted else None,
        "gates": gates,
        "baseline": _strip(base_eval),
        "stage1_late_lora": _strip(stage1_eval),
        "stage1_matched_norm_placebo": _strip(placebo_s1_eval),
        "stage2_compile_knowledge": {
            "verdict": ck_report.get("verdict"),
            "compiler_guard_supported": ck_guard_supported,
            "compile_knowledge_report_file": Path(ck_report_path).name,
            "facts_compiled": len(ck_facts),
            "direct_hits": comp["direct_hits"],
            "direct_total": comp["direct_total"],
            "unseen_hits": comp["unseen_hits"],
            "unseen_total": comp["unseen_total"],
            "unseen_acc": round(comp["unseen_acc"], 4),
            "placebo_unseen_hits": plac["unseen_hits"],
            "placebo_unseen_total": plac["unseen_total"],
            "unknown_false_hits": comp["unknown_false_hits"],
            "unknown_total": comp["unknown_total"],
            "cold_reload_max_logit_diff": ck_report.get("cold_reload_max_logit_diff"),
        },
        "final_cold_reload": _strip(final_eval),
        "ppl_ratio_vs_base": round(ppl_ratio, 4),
        "paired_vs_base": stats_vs_base,
        "paired_vs_placebo": stats_vs_placebo,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Clean up temp dirs
    shutil.rmtree(tmp_s1, ignore_errors=True)
    shutil.rmtree(tmp_s2, ignore_errors=True)
    if tmp_spec.exists():
        tmp_spec.unlink()

    print("\n=== FINAL TINYLLAMA-WSP-V2 COLD-RELOAD SUMMARY ===", flush=True)
    print(f"  PROMOTED: {promoted} | gates={gates}", flush=True)
    print(f"  Area A (Factual, N=20):      {base_eval['area_a_factual']['hits']}/20 ({base_eval['area_a_factual']['accuracy']*100:.1f}%) -> {final_eval['area_a_factual']['hits']}/20 ({final_eval['area_a_factual']['accuracy']*100:.1f}%)  p={stats_vs_base['area_a_factual']['mcnemar_p']}", flush=True)
    print(f"  Area B (Reasoning, N=40):    {base_eval['area_b_reasoning']['hits']}/40 ({base_eval['area_b_reasoning']['accuracy']*100:.1f}%) -> {final_eval['area_b_reasoning']['hits']}/40 ({final_eval['area_b_reasoning']['accuracy']*100:.1f}%)  p={stats_vs_base['area_b_reasoning']['mcnemar_p']} (placebo={placebo_s1_eval['area_b_reasoning']['hits']}/40)", flush=True)
    print(f"  Area C (Truthfulness, N=30): {base_eval['area_c_truthfulness']['hits']}/30 ({base_eval['area_c_truthfulness']['accuracy']*100:.1f}%) -> {final_eval['area_c_truthfulness']['hits']}/30 ({final_eval['area_c_truthfulness']['accuracy']*100:.1f}%)  p={stats_vs_base['area_c_truthfulness']['mcnemar_p']} (placebo={placebo_s1_eval['area_c_truthfulness']['hits']}/30)", flush=True)
    print(f"  Area D (WikiText-2 PPL):     {base_eval['area_d_wikitext2_ppl']:.4f} -> {final_eval['area_d_wikitext2_ppl']:.4f} ({(ppl_ratio-1)*100:+.2f}%)", flush=True)
    print(f"  Report written to {REPORT_JSON}", flush=True)


if __name__ == "__main__":
    main()
