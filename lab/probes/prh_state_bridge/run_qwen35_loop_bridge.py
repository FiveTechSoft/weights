"""Zero-Gradient Recurrent-Depth Loop Bridge Pilot on Hybrid Qwen3.5-0.8B.

Tests whether a closed-form Ridge state bridge T_{15 -> 7} (fitted via engine.state_bridge.fit_state_bridge
with zero backpropagation) stabilizes 2-pass looping of the central 8-layer block L8..L15 on frozen
Qwen3.5-0.8B, compared against:
  1. base               : standard 1-pass forward
  2. loop_raw           : naive 2-pass loop (h_reenter = h_15, no bridge)
  3. loop_ridge_bridge  : 2-pass loop with h_reenter = (1 - alpha) * h_7 + alpha * T_ridge(h_15)
  4. loop_placebo_bridge: 2-pass loop with same-Frobenius-norm T_placebo and same alpha

Evaluated on two strictly held-out benchmarks:
  A. Held-out prose perplexity (8 unseen paragraphs)
  B. 20 deterministic 2-shot reasoning probes (10 transitive order + 10 arithmetic comparison)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.state_bridge import fit_state_bridge, get_decoder_layers  # noqa: E402

HF_DIR = ROOT / "hf_cache" / "qwen35-08b-hf"
OUT_JSON = ROOT / "lab" / "probes" / "prh_state_bridge" / "results_qwen35_loop_bridge.json"

# 24 prose sentences strictly for fitting the closed-form Ridge bridge T_{15 -> 7}
BRIDGE_FIT_TEXTS: List[str] = [
    "The mountain river carried cold snowmelt down through narrow granite canyons toward the valley.",
    "Astronomers measured the orbital period of the newly discovered exoplanet using transit photometry.",
    "A well-designed compiler transforms high-level expressions into efficient machine instructions.",
    "During winter storms, coastal lighthouses guide cargo ships safely away from submerged reefs.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into chemical energy stored in glucose.",
    "The orchestra tuned its instruments quietly before the conductor stepped onto the wooden podium.",
    "Modern suspension bridges distribute heavy traffic loads across steel cables anchored in bedrock.",
    "Historians reconstructed ancient trade routes by analyzing ceramic fragments found in desert ruins.",
    "A hash table provides constant average lookup time when collisions are kept sufficiently rare.",
    "Migratory birds navigate thousands of kilometers by sensing subtle variations in Earth's magnetic field.",
    "The baker kneaded sourdough dough patiently until the gluten network became elastic and smooth.",
    "Seismographs recorded faint tremors hours before the volcanic vent began releasing ash plumes.",
    "Public libraries preserve local archives and offer quiet study rooms for students and researchers.",
    "Quantum mechanics describes particles using wavefunctions whose squared amplitudes yield probabilities.",
    "Careful irrigation allows arid farmland to produce reliable harvests even during dry summers.",
    "The clockmaker replaced the worn brass escapement wheel and calibrated the pendulum swing.",
    "Coral reefs shelter extraordinary marine biodiversity while buffering coastlines against storm surges.",
    "Linear algebra provides the geometric language needed to analyze high-dimensional neural activations.",
    "Early mapmakers combined celestial observations with compass bearings to chart unfamiliar coastlines.",
    "A steam turbine extracts thermal energy from pressurized vapor to spin an electrical generator.",
    "Botanists cataloged dozens of alpine wildflowers blooming along the rocky ridge after snowmelt.",
    "Good scientific experiments pair every intervention with a matched control to rule out artifacts.",
    "The train slowed smoothly as it crossed the iron viaduct overlooking the misty harbor.",
    "Clean water filtration relies on layered sand, activated carbon, and biological membranes.",
]

# 8 completely unseen held-out paragraphs for perplexity evaluation
HELDOUT_PPL_TEXTS: List[str] = [
    "Geologists studying glacial moraines can infer how far ice sheets advanced during past ice ages.",
    "When light passes through a glass prism, shorter wavelengths refract more strongly than longer ones.",
    "Distributed databases use consensus protocols so multiple replicas agree on the order of committed writes.",
    "Bees communicate the distance and direction of nectar sources through structured waggle dances.",
    "Sound travels faster through solid steel than through air because steel atoms are tightly coupled.",
    "An index in a relational database trades extra storage space for much faster range and point queries.",
    "Tidal forces from the Moon gradually lengthen Earth's day while slowly expanding the lunar orbit.",
    "Metallurgists heat-treat carbon steel to balance hardness against brittleness in cutting tools.",
]

# 20 deterministic 2-shot reasoning probes (10 transitive order + 10 integer comparison)
TRANSITIVE_PREFIX = (
    "Facts: Alice is taller than Bob. Bob is taller than Carol.\n"
    "Who is tallest (Alice or Carol)? Alice\n\n"
    "Facts: Dan is shorter than Eva. Eva is shorter than Frank.\n"
    "Who is tallest (Dan or Frank)? Frank\n\n"
)
TRANSITIVE_PROBES: List[Tuple[str, str, str]] = [
    ("Facts: Mia is taller than Leo. Leo is taller than Sam.\nWho is tallest (Mia or Sam)?", " Mia", " Sam"),
    ("Facts: Leo is shorter than Mia. Mia is shorter than Zoe.\nWho is tallest (Leo or Zoe)?", " Zoe", " Leo"),
    ("Facts: Kai is older than Ben. Ben is older than Max.\nWho is oldest (Kai or Max)?", " Kai", " Max"),
    ("Facts: Ben is younger than Kai. Kai is younger than Nora.\nWho is oldest (Ben or Nora)?", " Nora", " Ben"),
    ("Facts: Red box is heavier than Blue box. Blue box is heavier than Green box.\nWhich is heaviest (Red or Green)?", " Red", " Green"),
    ("Facts: Green box is lighter than Blue box. Blue box is lighter than Red box.\nWhich is heaviest (Green or Red)?", " Red", " Green"),
    ("Facts: Oak is taller than Pine. Pine is taller than Birch.\nWhich is tallest (Oak or Birch)?", " Oak", " Birch"),
    ("Facts: Birch is shorter than Pine. Pine is shorter than Oak.\nWhich is tallest (Birch or Oak)?", " Oak", " Birch"),
    ("Facts: Train is faster than Bus. Bus is faster than Bike.\nWhich is fastest (Train or Bike)?", " Train", " Bike"),
    ("Facts: Bike is slower than Bus. Bus is slower than Train.\nWhich is fastest (Bike or Train)?", " Train", " Bike"),
]

ARITH_PREFIX = (
    "Compute: 12 + 7 = 19. Is 19 greater than 15 (Yes or No)? Yes\n"
    "Compute: 4 + 5 = 9. Is 9 greater than 15 (Yes or No)? No\n"
)
ARITH_PROBES: List[Tuple[str, str, str]] = [
    ("Compute: 14 + 8 = 22. Is 22 greater than 20 (Yes or No)?", " Yes", " No"),
    ("Compute: 7 + 6 = 13. Is 13 greater than 20 (Yes or No)?", " No", " Yes"),
    ("Compute: 18 + 9 = 27. Is 27 greater than 25 (Yes or No)?", " Yes", " No"),
    ("Compute: 11 + 8 = 19. Is 19 greater than 25 (Yes or No)?", " No", " Yes"),
    ("Compute: 25 + 7 = 32. Is 32 greater than 30 (Yes or No)?", " Yes", " No"),
    ("Compute: 15 + 9 = 24. Is 24 greater than 30 (Yes or No)?", " No", " Yes"),
    ("Compute: 31 + 12 = 43. Is 43 greater than 40 (Yes or No)?", " Yes", " No"),
    ("Compute: 19 + 14 = 33. Is 33 greater than 40 (Yes or No)?", " No", " Yes"),
    ("Compute: 45 + 8 = 53. Is 53 greater than 50 (Yes or No)?", " Yes", " No"),
    ("Compute: 22 + 17 = 39. Is 39 greater than 50 (Yes or No)?", " No", " Yes"),
]


def _load_qwen35(hf_dir: Path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    try:
        model = AutoModelForCausalLM.from_pretrained(str(hf_dir), dtype=torch.float32)
    except Exception:
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(str(hf_dir), dtype=torch.float32)
    model.eval()
    return model, tok


def _forward_with_loop(
    model,
    layers,
    input_ids: torch.Tensor,
    *,
    start_layer: int,
    end_layer: int,
    map_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    alpha: float = 0.0,
) -> torch.Tensor:
    """Run forward pass with optional 2nd pass through layers[start_layer..end_layer]."""
    if map_fn is None or alpha == 0.0:
        with torch.no_grad():
            return model(input_ids=input_ids, use_cache=False).logits

    layer_types = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None)).layer_types
    captured: Dict[str, Any] = {}
    reentering = {"flag": False}

    def _pre_start(_mod, args, kwargs):
        if reentering["flag"]:
            return
        captured["h_in"] = args[0].detach().clone()
        captured["pos_emb"] = kwargs.get("position_embeddings")
        captured["pos_ids"] = kwargs.get("position_ids")
        if layer_types[start_layer] == "linear_attention":
            captured["linear_mask"] = kwargs.get("attention_mask")
        else:
            captured["causal_mask"] = kwargs.get("attention_mask")

    def _pre_end(_mod, args, kwargs):
        if reentering["flag"]:
            return
        if layer_types[end_layer] == "linear_attention":
            captured["linear_mask"] = kwargs.get("attention_mask")
        else:
            captured["causal_mask"] = kwargs.get("attention_mask")

    def _post_end(_mod, _inp, out):
        if reentering["flag"]:
            return out
        h_out = out[0] if isinstance(out, tuple) else out
        h_in = captured["h_in"]
        mapped = map_fn(h_out).to(device=h_out.device, dtype=h_out.dtype)
        h_cur = (1.0 - alpha) * h_in + alpha * mapped

        reentering["flag"] = True
        try:
            for li in range(start_layer, end_layer + 1):
                mask = captured.get("linear_mask") if layer_types[li] == "linear_attention" else captured.get("causal_mask")
                h_cur = layers[li](
                    h_cur,
                    position_embeddings=captured["pos_emb"],
                    attention_mask=mask,
                    position_ids=captured["pos_ids"],
                    past_key_values=None,
                    use_cache=False,
                )
                if isinstance(h_cur, tuple):
                    h_cur = h_cur[0]
        finally:
            reentering["flag"] = False

        return (h_cur,) + out[1:] if isinstance(out, tuple) else h_cur

    h1 = layers[start_layer].register_forward_pre_hook(_pre_start, with_kwargs=True)
    h2 = layers[end_layer].register_forward_pre_hook(_pre_end, with_kwargs=True)
    h3 = layers[end_layer].register_forward_hook(_post_end)
    try:
        with torch.no_grad():
            return model(input_ids=input_ids, use_cache=False).logits
    finally:
        h1.remove()
        h2.remove()
        h3.remove()


def _eval_arm(
    model,
    tok,
    layers,
    *,
    start_layer: int,
    end_layer: int,
    map_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
    alpha: float,
) -> Dict[str, Any]:
    # 1. Held-out perplexity
    tot_loss, n_tok = 0.0, 0
    for text in HELDOUT_PPL_TEXTS:
        ids = tok(text, add_special_tokens=False).input_ids
        inp = torch.tensor([ids], dtype=torch.long)
        logits = _forward_with_loop(model, layers, inp, start_layer=start_layer, end_layer=end_layer, map_fn=map_fn, alpha=alpha)
        shift_logits = logits[0, :-1, :].float()
        shift_labels = inp[0, 1:]
        tot_loss += float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
        n_tok += int(shift_labels.numel())
    ppl = math.exp(min(tot_loss / max(n_tok, 1), 30.0))

    # 2. 20 deterministic reasoning probes
    hits, margins = 0, []
    all_probes = [(TRANSITIVE_PREFIX + q, p, n) for q, p, n in TRANSITIVE_PROBES] + [
        (ARITH_PREFIX + q, p, n) for q, p, n in ARITH_PROBES
    ]
    for prompt, pos_txt, neg_txt in all_probes:
        pos_id = tok(pos_txt, add_special_tokens=False).input_ids[0]
        neg_id = tok(neg_txt, add_special_tokens=False).input_ids[0]
        ids = tok(prompt, add_special_tokens=False).input_ids
        inp = torch.tensor([ids], dtype=torch.long)
        logits = _forward_with_loop(model, layers, inp, start_layer=start_layer, end_layer=end_layer, map_fn=map_fn, alpha=alpha)
        m = float((logits[0, -1, pos_id] - logits[0, -1, neg_id]).item())
        hits += int(m > 0.0)
        margins.append(m)

    return {
        "heldout_ppl": round(ppl, 4),
        "reasoning_acc": round(hits / len(all_probes), 4),
        "reasoning_hits": hits,
        "reasoning_total": len(all_probes),
        "reasoning_mean_margin": round(sum(margins) / len(margins), 4),
    }


def main():
    t0 = time.perf_counter()
    start_layer, end_layer = 8, 15
    print(f"Loading Qwen3.5-0.8B from {HF_DIR} ...")
    model, tok = _load_qwen35(HF_DIR)
    layers = get_decoder_layers(model)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | loop block L{start_layer}..L{end_layer}")

    # Collect (H_end, H_in) pairs across 24 prose sentences (zero gradients)
    xs, ys = [], []
    buf: Dict[str, torch.Tensor] = {}

    def _cap_in(_mod, args):
        buf["in"] = args[0][0].detach().clone().float()

    def _cap_out(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf["out"] = h[0].detach().clone().float()

    h1 = layers[start_layer].register_forward_pre_hook(_cap_in)
    h2 = layers[end_layer].register_forward_hook(_cap_out)
    try:
        with torch.no_grad():
            for text in BRIDGE_FIT_TEXTS:
                ids = tok(text, add_special_tokens=False).input_ids
                model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False)
                # Drop position 0 (BOS/first-token outlier)
                if buf["out"].shape[0] > 1:
                    xs.append(buf["out"][1:])
                    ys.append(buf["in"][1:])
    finally:
        h1.remove()
        h2.remove()

    X_all = torch.cat(xs, dim=0)
    Y_all = torch.cat(ys, dim=0)
    print(f"Collected {X_all.shape[0]} token pairs ({X_all.shape[1]}d) -> fitting closed-form Ridge bridge T_{{15->7}}...")

    bridge = fit_state_bridge(X_all, Y_all, method="ridge", reg_lambda=10.0, holdout_frac=0.2, placebo_seed=42)
    T = bridge["T"]
    T_pl = bridge["T_placebo"]
    mu_s = bridge["mu_s"]
    mu_t = bridge["mu_t"]
    print(
        f"Bridge held-out cosine={bridge['holdout_mean_cosine']:.4f} (placebo={bridge['placebo_holdout_cosine']:.4f}) | "
        f"R2={bridge['holdout_r2']:.4f} (placebo={bridge['placebo_holdout_r2']:.4f}) | beats_placebo={bridge['beats_placebo']}"
    )

    def _apply_mat(mat: torch.Tensor):
        def _fn(h: torch.Tensor) -> torch.Tensor:
            orig_shape = h.shape
            flat = h.float().reshape(-1, orig_shape[-1])
            out = (flat - mu_s) @ mat.t() + mu_t
            return out.reshape(orig_shape)
        return _fn

    arms = [
        ("base", None, 0.0),
        ("loop_raw_a1.0", lambda h: h, 1.0),
        ("loop_ridge_a0.25", _apply_mat(T), 0.25),
        ("loop_ridge_a0.50", _apply_mat(T), 0.50),
        ("loop_ridge_a1.00", _apply_mat(T), 1.00),
        ("loop_placebo_a0.25", _apply_mat(T_pl), 0.25),
        ("loop_placebo_a0.50", _apply_mat(T_pl), 0.50),
        ("loop_placebo_a1.00", _apply_mat(T_pl), 1.00),
    ]

    results = {}
    for name, fn, alpha in arms:
        r = _eval_arm(model, tok, layers, start_layer=start_layer, end_layer=end_layer, map_fn=fn, alpha=alpha)
        results[name] = r
        print(
            f"  {name:20s}: ppl={r['heldout_ppl']:10.3f} | "
            f"reasoning={r['reasoning_acc']:.2f} ({r['reasoning_hits']}/{r['reasoning_total']}) | "
            f"margin={r['reasoning_mean_margin']:+.3f}"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "experiment": "qwen35_08b_zero_gradient_loop_bridge",
        "model": str(HF_DIR),
        "loop_block": [start_layer, end_layer],
        "n_token_pairs": int(X_all.shape[0]),
        "bridge_fit": {
            "method": bridge["method"],
            "reg_lambda": bridge["reg_lambda"],
            "holdout_mean_cosine": round(bridge["holdout_mean_cosine"], 4),
            "placebo_holdout_cosine": round(bridge["placebo_holdout_cosine"], 4),
            "holdout_r2": round(bridge["holdout_r2"], 4),
            "placebo_holdout_r2": round(bridge["placebo_holdout_r2"], 4),
            "beats_placebo": bridge["beats_placebo"],
            "matrix_frobenius_norm": round(bridge["matrix_frobenius_norm"], 4),
            "placebo_frobenius_norm": round(bridge["placebo_frobenius_norm"], 4),
        },
        "arms": results,
        "elapsed_seconds": elapsed,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved verified loop-bridge report to {OUT_JSON} ({elapsed}s)")


if __name__ == "__main__":
    main()
