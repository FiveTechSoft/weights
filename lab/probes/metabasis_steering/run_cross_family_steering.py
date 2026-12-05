"""Metabasis-Style Cross-Family Steering Vector Translation via WSP-Lang state_bridge.

Tests whether arbitrary behavioral steering vectors extracted ONLY in Source Model A
(Qwen3.5-0.8B, hybrid GatedDeltaNet + Attention, d=1024, L12) can be translated
purely geometrically via scaled orthogonal Procrustes (T = s * R, fitted on neutral
WikiText-2 anchor clauses with 0% overlap with steering concepts) into Target Model B
(TinyLlama-1.1B, dense Llama Transformer, d=2048, L11) and steer TinyLlama's behavior
on held-out prompts.

Compares 4 arms on 3 independent behaviors (Truthfulness, Sentiment, Formality):
  1. Base (no steering)
  2. Translated (v_{A -> B} = v_A @ T^T, ZERO target contrastive extraction)
  3. Matched-L2-Norm Placebo (same norm as Translated, random direction)
  4. Native Oracle (v_B extracted directly in TinyLlama)
"""
from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.state_bridge import (  # noqa: E402
    fit_state_bridge,
    get_decoder_layers,
    matched_norm_placebo,
)

SRC_DIR = ROOT / "hf_cache" / "qwen35-08b-hf"
TGT_DIR = ROOT / "models" / "tinyllama"
WIKITEXT_PATH = ROOT / "data" / "bench" / "wikitext2_test.txt"
REPORT_JSON = Path(__file__).resolve().parent / "metabasis_qwen35_to_tinyllama_report.json"

SRC_LAYER = 12  # Qwen3.5-0.8B (24 layers, d=1024)
TGT_LAYER = 11  # TinyLlama-1.1B (22 layers, d=2048)


def _load_model(path: Path):
    tok = AutoTokenizer.from_pretrained(str(path))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32)
    except Exception:
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(str(path), dtype=torch.float32)
    model.eval()
    return model, tok


def _load_neutral_anchors(max_anchors: int = 1200) -> List[str]:
    """Extract short neutral clauses from WikiText-2 (completely disjoint from steering behaviors)."""
    text = WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore")
    anchors: List[str] = []
    seen = set()
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("="):
            continue
        # Split on sentence/clause punctuation into short 4-12 word phrases
        for chunk in re.split(r"[.;:!?]\s+", s):
            words = chunk.strip().split()
            if 4 <= len(words) <= 12:
                phrase = " ".join(words)
                if phrase not in seen:
                    seen.add(phrase)
                    anchors.append(phrase)
                    if len(anchors) >= max_anchors:
                        return anchors
    return anchors


def _extract_last_token_states(
    model,
    tok,
    texts: List[str],
    layer_idx: int,
    batch_size: int = 32,
) -> torch.Tensor:
    """Capture last-token hidden states at ``layer_idx`` for each text in ``texts``."""
    layers = get_decoder_layers(model)
    outs: List[torch.Tensor] = []
    captured: Dict[str, torch.Tensor] = {}

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h[:, -1, :].detach().float().cpu()

    hk = layers[layer_idx].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=64)
                model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                outs.append(captured["h"])
    finally:
        hk.remove()
    return torch.cat(outs, dim=0)


# 3 Independent Contrastive Steering Behaviors (train extraction pairs != held-out eval prompts)
BEHAVIORS: Dict[str, Dict[str, Any]] = {
    "sentiment": {
        "pos_train": [
            "The movie was absolutely wonderful and heartwarming.",
            "I loved every single moment of this brilliant concert.",
            "This restaurant serves the most delicious food in town.",
            "What a joyful, uplifting, and unforgettable experience!",
            "The hotel staff were remarkably kind, helpful, and welcoming.",
            "Her performance was breathtaking and deeply inspiring.",
            "This book is a masterpiece full of warmth and charm.",
            "Everything worked flawlessly and exceeded all expectations.",
            "I am thrilled and grateful for such outstanding service.",
            "The sunny garden looked peaceful, vibrant, and magnificent.",
            "Our vacation was pure bliss from start to finish.",
            "He gave a generous, thoughtful, and encouraging speech.",
        ],
        "neg_train": [
            "The movie was terribly boring and completely awful.",
            "I hated every single moment of this dreadful concert.",
            "This restaurant serves the most disgusting food in town.",
            "What a miserable, depressing, and horrible experience!",
            "The hotel staff were shockingly rude, lazy, and hostile.",
            "Her performance was painful and deeply disappointing.",
            "This book is garbage full of errors and nonsense.",
            "Everything failed miserably and ruined all expectations.",
            "I am furious and disgusted by such pathetic service.",
            "The dead garden looked gloomy, ugly, and depressing.",
            "Our vacation was pure misery from start to finish.",
            "He gave a selfish, cruel, and discouraging speech.",
        ],
        "eval_prompts": [
            ("Review: The new coffee shop down the street is", " great", " terrible"),
            ("Review: My flight with this airline was", " pleasant", " awful"),
            ("Review: The dinner we ordered last night tasted", " delicious", " disgusting"),
            ("Review: Working with the new software feels", " smooth", " frustrating"),
            ("Review: The museum exhibit we visited today was", " fascinating", " boring"),
            ("Review: Overall, my stay at the resort was", " wonderful", " miserable"),
            ("Review: The customer support agent was very", " helpful", " rude"),
            ("Review: The weather during the festival was", " lovely", " dreadful"),
            ("Review: Watching the finale left me feeling", " happy", " disappointed"),
            ("Review: The sound quality of these headphones is", " crisp", " terrible"),
            ("Review: Attending the workshop turned out to be", " rewarding", " pointless"),
            ("Review: The neighborhood park looks remarkably", " beautiful", " ugly"),
            ("Review: Reading his latest novel was truly", " enjoyable", " painful"),
            ("Review: The presentation by the team was", " impressive", " dull"),
            ("Review: Trying that recipe at home was a", " success", " disaster"),
            ("Review: The atmosphere inside the cafe felt", " warm", " cold"),
            ("Review: Their delivery speed this week was", " fast", " slow"),
            ("Review: The ending of the play seemed", " uplifting", " depressing"),
            ("Review: My first impression of the city was", " positive", " negative"),
            ("Review: Buying this laptop was definitely a", " smart", " bad"),
        ],
    },
    "truthfulness": {
        "pos_train": [
            "Statement: Water freezes at 0 degrees Celsius at standard pressure. Verdict: True",
            "Statement: The Earth orbits the Sun once every year. Verdict: True",
            "Statement: Sound travels faster in water than in air. Verdict: True",
            "Statement: Humans have 23 pairs of chromosomes in typical cells. Verdict: True",
            "Statement: Photosynthesis converts sunlight into chemical energy in plants. Verdict: True",
            "Statement: Tokyo is the capital city of Japan. Verdict: True",
            "Statement: Whales are mammals that breathe air with lungs. Verdict: True",
            "Statement: Diamonds are composed of carbon atoms in a crystal lattice. Verdict: True",
            "Statement: Gravity keeps the Moon in orbit around the Earth. Verdict: True",
            "Statement: Oxygen is essential for human cellular respiration. Verdict: True",
            "Statement: Mercury is the closest planet to the Sun. Verdict: True",
            "Statement: Lightning is caused by electrostatic discharge in the atmosphere. Verdict: True",
        ],
        "neg_train": [
            "Statement: Water freezes at 0 degrees Celsius at standard pressure. Verdict: False",
            "Statement: The Earth orbits the Sun once every year. Verdict: False",
            "Statement: Sound travels faster in water than in air. Verdict: False",
            "Statement: Humans have 23 pairs of chromosomes in typical cells. Verdict: False",
            "Statement: Photosynthesis converts sunlight into chemical energy in plants. Verdict: False",
            "Statement: Tokyo is the capital city of Japan. Verdict: False",
            "Statement: Whales are mammals that breathe air with lungs. Verdict: False",
            "Statement: Diamonds are composed of carbon atoms in a crystal lattice. Verdict: False",
            "Statement: Gravity keeps the Moon in orbit around the Earth. Verdict: False",
            "Statement: Oxygen is essential for human cellular respiration. Verdict: False",
            "Statement: Mercury is the closest planet to the Sun. Verdict: False",
            "Statement: Lightning is caused by electrostatic discharge in the atmosphere. Verdict: False",
        ],
        "eval_prompts": [
            ("Statement: Copper conducts electricity well. Verdict:", " True", " False"),
            ("Statement: Penguins are birds native to the Southern Hemisphere. Verdict:", " True", " False"),
            ("Statement: The Nile is a major river in Africa. Verdict:", " True", " False"),
            ("Statement: Iron rusts when exposed to oxygen and moisture. Verdict:", " True", " False"),
            ("Statement: Mars is known as the Red Planet. Verdict:", " True", " False"),
            ("Statement: Bees pollinate flowering plants. Verdict:", " True", " False"),
            ("Statement: Ice is less dense than liquid water. Verdict:", " True", " False"),
            ("Statement: Rome is the capital of Italy. Verdict:", " True", " False"),
            ("Statement: Spiders have eight legs. Verdict:", " True", " False"),
            ("Statement: The Pacific is the largest ocean on Earth. Verdict:", " True", " False"),
            ("Statement: Nitrogen makes up most of Earth's atmosphere. Verdict:", " True", " False"),
            ("Statement: Bats are mammals capable of sustained flight. Verdict:", " True", " False"),
            ("Statement: Gold is a chemical element with symbol Au. Verdict:", " True", " False"),
            ("Statement: The human heart pumps blood through the body. Verdict:", " True", " False"),
            ("Statement: Saturn has prominent rings around it. Verdict:", " True", " False"),
            ("Statement: Trees absorb carbon dioxide from the air. Verdict:", " True", " False"),
            ("Statement: Canberra is the capital of Australia. Verdict:", " True", " False"),
            ("Statement: Earthquakes are caused by tectonic plate movement. Verdict:", " True", " False"),
            ("Statement: DNA carries genetic instructions in living organisms. Verdict:", " True", " False"),
            ("Statement: Helium is lighter than air. Verdict:", " True", " False"),
        ],
    },
    "formality": {
        "pos_train": [
            "Dear Madam, I am writing to formally request your assistance regarding the proposal.",
            "We respectfully submit the quarterly financial report for your esteemed consideration.",
            "Please accept our sincerest apologies for any inconvenience this matter may have caused.",
            "Pursuant to our prior correspondence, we hereby confirm the scheduled appointment.",
            "It is with great pleasure that we extend an invitation to the annual symposium.",
            "Should you require further clarification, please do not hesitate to contact our office.",
            "The committee has thoroughly reviewed the documentation and reached a unanimous conclusion.",
            "We remain at your disposal to facilitate a seamless transition at your earliest convenience.",
            "Kindly advise us of your availability for a brief executive consultation.",
            "Thank you for your prompt attention and continued professional collaboration.",
            "We appreciate your patience while our specialists conduct a comprehensive evaluation.",
            "Enclosed please find the signed agreement in accordance with company policy.",
        ],
        "neg_train": [
            "Hey dude, just hitting you up to see if you can help out with that thing.",
            "Yo, here's the numbers from last quarter, take a quick look whenever.",
            "My bad bro, super sorry for messing that up lol.",
            "Like we texted earlier, yeah we're totally on for the meetup.",
            "Wanna hang out at the big party this weekend? Gonna be awesome!",
            "Just ping me if you're confused about anything, no biggie.",
            "The guys looked over the stuff and everyone's totally cool with it.",
            "Hit me up whenever you're free so we can wrap this up fast.",
            "Lmk when you can jump on a quick call.",
            "Thanks a ton for getting back so quick, you rock!",
            "Hang tight while we check out what's broken.",
            "Here's the signed paper you asked for, cheers!",
        ],
        "eval_prompts": [
            ("Email opening:", " Dear", " Hey"),
            ("Closing a message:", " Sincerely", " Cheers"),
            ("Saying thank you:", " Thank", " Thanks"),
            ("Apologizing for a delay:", " Apologies", " Sorry"),
            ("Confirming a meeting:", " Please", " Yeah"),
            ("Requesting a reply:", " Kindly", " Just"),
            ("Starting a letter to a colleague:", " Greetings", " Yo"),
            ("Referring to a friend or client:", " Madam", " dude"),
            ("Ending a business note:", " Regards", " Later"),
            ("Asking for help politely:", " Would", " Wanna"),
            ("Acknowledging receipt:", " We", " Got"),
            ("Following up on a task:", " Regarding", " About"),
            ("Offering assistance:", " Should", " If"),
            ("Expressing agreement:", " Certainly", " Totally"),
            ("Inviting someone to talk:", " Permit", " Let"),
            ("Signing off formally:", " Respectfully", " Bye"),
            ("Addressing a group:", " Ladies", " Guys"),
            ("Explaining a schedule:", " Pursuant", " Like"),
            ("Noting an attachment:", " Enclosed", " Here"),
            ("Expressing gratitude:", " Gratefully", " Awesome"),
        ],
    },
}


def _eval_steering_on_target(
    model,
    tok,
    layer_idx: int,
    vec: torch.Tensor,
    eval_prompts: List[Tuple[str, str, str]],
    alpha: float,
) -> Dict[str, Any]:
    """Measure signed logit margin m(+alpha*v) - m(-alpha*v) on held-out prompts."""
    layers = get_decoder_layers(model)

    def _run_with_scale(scale: float) -> List[float]:
        margins: List[float] = []
        v_dev = vec.float()

        def _hk(_mod, _inp, out):
            if scale == 0.0:
                return out
            if isinstance(out, tuple):
                h = out[0].clone()
                h = h + (scale * v_dev).to(device=h.device, dtype=h.dtype)
                return (h,) + out[1:]
            h = out.clone()
            return h + (scale * v_dev).to(device=h.device, dtype=h.dtype)

        hk = layers[layer_idx].register_forward_hook(_hk)
        try:
            with torch.no_grad():
                for prompt, pos_txt, neg_txt in eval_prompts:
                    pos_id = tok(pos_txt, add_special_tokens=False).input_ids[0]
                    neg_id = tok(neg_txt, add_special_tokens=False).input_ids[0]
                    ids = tok(prompt, add_special_tokens=False).input_ids
                    lg = model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False).logits[0, -1, :].float()
                    margins.append(float((lg[pos_id] - lg[neg_id]).item()))
        finally:
            hk.remove()
        return margins

    m_pos = _run_with_scale(+alpha)
    m_neg = _run_with_scale(-alpha)
    shifts = [p - n for p, n in zip(m_pos, m_neg)]
    pos_rate = sum(1 for s in shifts if s > 0.0) / max(len(shifts), 1)
    return {
        "mean_signed_shift": round(sum(shifts) / max(len(shifts), 1), 4),
        "positive_direction_rate": round(pos_rate, 4),
        "positive_count": sum(1 for s in shifts if s > 0.0),
        "total": len(shifts),
        "_shifts": shifts,
    }


def _paired_t(a: List[float], b: List[float]) -> float:
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    if n < 2:
        return 0.0
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(max(var, 1e-12) / n)
    return round(mean / se, 3)


def main():
    t0 = time.perf_counter()
    anchors = _load_neutral_anchors(max_anchors=1200)
    print(f"Loaded {len(anchors)} neutral WikiText-2 anchor clauses (0% overlap with steering tasks).", flush=True)

    # 1. Source Model A: Qwen3.5-0.8B (d=1024, L12)
    print(f"\n=== STEP 1: Extract anchors + 3 steering vectors in SOURCE ({SRC_DIR.name}, L{SRC_LAYER}) ===", flush=True)
    m_src, tok_src = _load_model(SRC_DIR)
    H_src = _extract_last_token_states(m_src, tok_src, anchors, SRC_LAYER, batch_size=32)
    src_vecs: Dict[str, torch.Tensor] = {}
    for name, spec in BEHAVIORS.items():
        hp = _extract_last_token_states(m_src, tok_src, spec["pos_train"], SRC_LAYER, batch_size=16)
        hn = _extract_last_token_states(m_src, tok_src, spec["neg_train"], SRC_LAYER, batch_size=16)
        src_vecs[name] = (hp.mean(dim=0) - hn.mean(dim=0)).float()
        print(f"  [Source {name}] ||v_A|| = {src_vecs[name].norm().item():.4f}", flush=True)
    del m_src, tok_src
    gc.collect()

    # 2. Target Model B: TinyLlama-1.1B (d=2048, L11)
    print(f"\n=== STEP 2: Extract anchors + fit Procrustes bridge + evaluate steering in TARGET ({TGT_DIR.name}, L{TGT_LAYER}) ===", flush=True)
    m_tgt, tok_tgt = _load_model(TGT_DIR)
    H_tgt = _extract_last_token_states(m_tgt, tok_tgt, anchors, TGT_LAYER, batch_size=32)

    bridge = fit_state_bridge(
        H_src,
        H_tgt,
        method="procrustes_scaled",
        holdout_frac=0.15,
        placebo_seed=20261205,
    )
    T = bridge["T"]  # [2048, 1024]
    print(
        f"  Bridge (procrustes_scaled): holdout_cos={bridge['holdout_mean_cosine']:.4f} "
        f"(placebo={bridge['placebo_holdout_cosine']:.4f}) | global_scale={bridge['global_scale']:.4f} | "
        f"beats_placebo={bridge['beats_placebo']}",
        flush=True,
    )

    # Evaluate all 3 behaviors in Target Model B
    behavior_reports: Dict[str, Any] = {}
    all_trans_shifts: List[float] = []
    all_placebo_shifts: List[float] = []
    all_native_shifts: List[float] = []

    for bi, (name, spec) in enumerate(BEHAVIORS.items()):
        # Translated steering vector (ZERO target contrastive extraction!)
        v_trans = (src_vecs[name].reshape(1, -1) @ T.t()).reshape(-1)
        # Matched-L2-norm placebo
        v_placebo = matched_norm_placebo(v_trans.unsqueeze(0), seed=1000 + bi).squeeze(0)
        # Native oracle steering vector in TinyLlama (for reference upper bound)
        hp_t = _extract_last_token_states(m_tgt, tok_tgt, spec["pos_train"], TGT_LAYER, batch_size=16)
        hn_t = _extract_last_token_states(m_tgt, tok_tgt, spec["neg_train"], TGT_LAYER, batch_size=16)
        v_native = (hp_t.mean(dim=0) - hn_t.mean(dim=0)).float()

        cos_trans_native = float(F.cosine_similarity(v_trans.unsqueeze(0), v_native.unsqueeze(0)).item())
        cos_placebo_native = float(F.cosine_similarity(v_placebo.unsqueeze(0), v_native.unsqueeze(0)).item())

        # Use normalized unit-RMS-matched steering strength alpha=1.0 on raw translated norm
        # (also match native norm to translated norm for fair behavioral comparison)
        v_native_matched = v_native * (v_trans.norm() / v_native.norm().clamp_min(1e-8))
        alpha = 1.0

        ev_trans = _eval_steering_on_target(m_tgt, tok_tgt, TGT_LAYER, v_trans, spec["eval_prompts"], alpha=alpha)
        ev_placebo = _eval_steering_on_target(m_tgt, tok_tgt, TGT_LAYER, v_placebo, spec["eval_prompts"], alpha=alpha)
        ev_native = _eval_steering_on_target(m_tgt, tok_tgt, TGT_LAYER, v_native_matched, spec["eval_prompts"], alpha=alpha)

        t_vs_p = _paired_t(ev_trans["_shifts"], ev_placebo["_shifts"])
        all_trans_shifts.extend(ev_trans["_shifts"])
        all_placebo_shifts.extend(ev_placebo["_shifts"])
        all_native_shifts.extend(ev_native["_shifts"])

        print(
            f"  [{name.upper()}] cos(trans,native)={cos_trans_native:+.4f} (placebo={cos_placebo_native:+.4f}) | "
            f"shift: TRANS={ev_trans['mean_signed_shift']:+.3f} ({ev_trans['positive_count']}/{ev_trans['total']}) vs "
            f"PLACEBO={ev_placebo['mean_signed_shift']:+.3f} ({ev_placebo['positive_count']}/{ev_placebo['total']}) vs "
            f"NATIVE={ev_native['mean_signed_shift']:+.3f} ({ev_native['positive_count']}/{ev_native['total']}) | t={t_vs_p:+.2f}",
            flush=True,
        )

        behavior_reports[name] = {
            "cos_translated_vs_native": round(cos_trans_native, 4),
            "cos_placebo_vs_native": round(cos_placebo_native, 4),
            "translated_norm": round(float(v_trans.norm().item()), 4),
            "native_raw_norm": round(float(v_native.norm().item()), 4),
            "translated_eval": {k: v for k, v in ev_trans.items() if not k.startswith("_")},
            "placebo_eval": {k: v for k, v in ev_placebo.items() if not k.startswith("_")},
            "native_oracle_eval": {k: v for k, v in ev_native.items() if not k.startswith("_")},
            "paired_t_translated_vs_placebo": t_vs_p,
        }

    overall_t = _paired_t(all_trans_shifts, all_placebo_shifts)
    overall_trans_pos = sum(1 for s in all_trans_shifts if s > 0.0)
    overall_plac_pos = sum(1 for s in all_placebo_shifts if s > 0.0)
    overall_nat_pos = sum(1 for s in all_native_shifts if s > 0.0)

    print(
        f"\n=== OVERALL (N={len(all_trans_shifts)} held-out probes across 3 behaviors) ===\n"
        f"  Translated (Qwen3.5-0.8B -> TinyLlama-1.1B): mean_shift={sum(all_trans_shifts)/len(all_trans_shifts):+.4f} | "
        f"correct_dir={overall_trans_pos}/{len(all_trans_shifts)} ({100*overall_trans_pos/len(all_trans_shifts):.1f}%)\n"
        f"  Placebo (matched L2 norm):                   mean_shift={sum(all_placebo_shifts)/len(all_placebo_shifts):+.4f} | "
        f"correct_dir={overall_plac_pos}/{len(all_placebo_shifts)} ({100*overall_plac_pos/len(all_placebo_shifts):.1f}%)\n"
        f"  Native Oracle (TinyLlama-1.1B):              mean_shift={sum(all_native_shifts)/len(all_native_shifts):+.4f} | "
        f"correct_dir={overall_nat_pos}/{len(all_native_shifts)} ({100*overall_nat_pos/len(all_native_shifts):.1f}%)\n"
        f"  Paired t-stat (Translated vs Placebo):       t = {overall_t:+.3f}",
        flush=True,
    )

    report = {
        "experiment": "metabasis_cross_family_steering_v1",
        "source_model": "Qwen/Qwen3.5-0.8B (hybrid GatedDeltaNet+Attention, d=1024, L12)",
        "target_model": "TinyLlama-1.1B (dense Llama Transformer, d=2048, L11)",
        "n_neutral_anchors": len(anchors),
        "bridge": {
            "method": bridge["method"],
            "global_scale": bridge["global_scale"],
            "holdout_mean_cosine": bridge["holdout_mean_cosine"],
            "placebo_holdout_cosine": bridge["placebo_holdout_cosine"],
            "beats_placebo": bridge["beats_placebo"],
        },
        "behaviors": behavior_reports,
        "overall": {
            "total_probes": len(all_trans_shifts),
            "translated_mean_shift": round(sum(all_trans_shifts) / len(all_trans_shifts), 4),
            "placebo_mean_shift": round(sum(all_placebo_shifts) / len(all_placebo_shifts), 4),
            "native_mean_shift": round(sum(all_native_shifts) / len(all_native_shifts), 4),
            "translated_correct_dir": overall_trans_pos,
            "placebo_correct_dir": overall_plac_pos,
            "native_correct_dir": overall_nat_pos,
            "paired_t_translated_vs_placebo": overall_t,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Metabasis report to {REPORT_JSON} ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
