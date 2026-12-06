"""V2: fixed fresh semantic readout, multiple shuffled alignment controls."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch

RANK = 32
RELATIVE_DIRS = ("hf_cache/qwen35-08b-hf", "models/tinyllama")
LAYERS = (12, 11)
EXPECTED_HASHES = (
    "058498f86a915716a9df283d5eb3f6b3864a93acf08b4fa9ab1eea5493a4b5cf",
    "f6c9157436f43b0c0d3a6c2375730928f4c8a358eb6504dc7fca37b949beeeec",
)
SEEDS = range(2026120601, 2026120800)
CONCEPTS = {
    "fruit_vehicle": (
        "apple pear peach plum cherry apricot mango banana orange lemon lime grape kiwi papaya pineapple nectarine",
        "car truck bus van taxi scooter motorcycle bicycle tractor tram train ambulance bulldozer forklift jeep minivan",
        "blueberry raspberry blackberry strawberry cranberry gooseberry mulberry currant pomegranate fig date guava persimmon lychee rambutan kumquat pomelo grapefruit tangerine clementine melon watermelon cantaloupe quince",
        "airplane helicopter glider seaplane sailboat ferry canoe kayak yacht submarine speedboat tugboat dinghy catamaran barge skiff sled snowmobile rickshaw moped carriage limousine hovercraft wagon",
    ),
    "instrument_furniture": (
        "piano violin cello flute trumpet clarinet trombone oboe bassoon saxophone guitar harp banjo mandolin accordion tuba",
        "chair table sofa bed desk stool bench wardrobe dresser bookshelf cabinet nightstand armchair ottoman bookcase sideboard",
        "ukulele sitar lute lyre dulcimer zither harmonica piccolo cornet euphonium flugelhorn ocarina recorder marimba xylophone vibraphone glockenspiel timpani bongos conga tambourine cymbal gong castanets",
        "futon loveseat settee recliner chaise divan credenza buffet armoire chest vanity commode console cupboard hutch cot bunk crib cradle hammock pouf banquette secretaire footstool",
    ),
    "water_building": (
        "ocean sea lake river pond stream bay gulf strait lagoon reservoir canal creek inlet brook estuary",
        "house school hospital library church museum hotel barn warehouse factory temple mosque cathedral courthouse theater office",
        "waterfall cascade spring fjord cove harbor sound channel tributary delta bayou marsh swamp tarn loch mere pool puddle backwater headwaters rapids rivulet runnel wetland",
        "bungalow cottage cabin chalet mansion villa palace castle fortress synagogue basilica chapel monastery convent abbey pagoda depot hangar garage kiosk pavilion greenhouse observatory granary",
    ),
}


def cohort():
    fit_subjects = ("The courier", "A carpenter", "The tailor", "A baker",
                    "The gardener", "A librarian", "The mechanic", "A florist")
    fit_actions = ("measured the narrow shelf", "carried a sealed envelope",
                   "drew a circle in chalk", "counted the brass buttons",
                   "arranged the spare pencils", "washed the ceramic plate",
                   "checked the printed timetable", "stacked the folded towels",
                   "painted the wooden frame", "tied the loose ribbon",
                   "polished the silver handle", "wrapped the small parcel",
                   "sorted the numbered cards", "mended the torn fabric",
                   "weighed the flour carefully", "swept the tiled floor")
    test_subjects = ("A pilot", "The dentist", "A referee", "The detective",
                     "A farmer", "The astronomer", "A sailor", "The poet")
    test_actions = ("whistled softly", "paused to reflect", "greeted an old acquaintance",
                    "laughed at the remark", "apologized for the interruption",
                    "remembered the distant summer", "agreed to postpone the discussion",
                    "hesitated before answering")
    anchors = [f"{s} {a}." for s in fit_subjects for a in fit_actions]
    anchors += [f"{s} {a}." for s in test_subjects for a in test_actions]
    train, test = [], []
    for pos, neg, test_pos, test_neg in CONCEPTS.values():
        for left, right in zip(pos.split(), neg.split(), strict=True):
            for word in (left, right):
                train.append(f"The exhibit contains a {word}. Item:")
        for left, right in zip(test_pos.split(), test_neg.split(), strict=True):
            for word in (left, right):
                test.extend((f"One example mentioned was the {word}. Note:",
                             f"The description referred to a {word}. Label:"))
    texts = anchors + train + test
    if len(anchors)!=192 or len(train)!=96 or len(test)!=288 or len(texts)!=len(set(texts)):
        raise ValueError("invalid frozen text cohort")
    return texts


def fingerprint(path):
    files = sorted(p for p in path.iterdir()
                   if p.is_file() and (p.suffix in {".safetensors", ".json", ".model"}
                                       or p.name in {"vocab.txt", "merges.txt"}))
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("local SafeTensors checkpoint required")
    if len(files) > 256 or sum(p.stat().st_size for p in files) > 10 * 1024**3:
        raise ValueError("checkpoint exceeds fixed file budget")
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode() + b"\0")
        with p.open("rb") as f:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def extract(path, layer, device, texts):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                       trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float16)
    except ValueError:
        from transformers import Qwen3_5ForConditionalGeneration
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float16)
    model = model.to(device).eval()
    outputs = []
    try:
        for text in texts:
            enc = tok(text, return_tensors="pt", truncation=False)
            if not 1 <= enc["input_ids"].shape[1] <= 64:
                raise ValueError("fixed sequence budget exceeded")
            result = model(**{k: v.to(device) for k, v in enc.items()},
                           use_cache=False, output_hidden_states=True)
            outputs.append(result.hidden_states[layer+1][0, -1].float().cpu())
        return torch.stack(outputs).double()
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def basis(x):
    center = x.mean(dim=0)
    _, s, vh = torch.linalg.svd(x-center, full_matrices=False)
    if len(s)<RANK or s[RANK-1]<=s[0]*1e-8:
        raise ValueError("insufficient alignment rank")
    return center, vh[:RANK].T.contiguous()


def rotation(left, right):
    u, _, vh = torch.linalg.svd(left.T @ right)
    return u @ vh


def project(x):
    center, p = basis(x[:128])
    z = (x-center) @ p
    return z/z[:128].square().mean().sqrt()


def paired_direction(x, k):
    train = x[192+32*k:192+32*(k+1)]
    return (train[0::2]-train[1::2]).mean(dim=0)


def outcomes(x, direction, k):
    # Ordering within each pair: positive template 1/2, negative template 1/2.
    test = x[288+96*k:288+96*(k+1)].reshape(24,2,2,-1)
    margin = ((test[:,0]-test[:,1]) @ direction).mean(dim=1)
    return margin>0


def contingency(a, b):
    return [int((a & b).sum()), int((a & ~b).sum()),
            int((~a & b).sum()), int((~a & ~b).sum())]


def histogram(counts, n):
    return [counts.count(i) for i in range(n+1)]


def evaluate(a, b):
    if any(x.ndim!=2 or len(x)!=576 or not torch.isfinite(x).all() for x in (a,b)):
        raise ValueError("invalid cohort states")
    za, zb = project(a), project(b)
    rot = rotation(za[:128],zb[:128])
    x = torch.nn.functional.normalize(za[128:192],dim=1)
    y = torch.nn.functional.normalize(zb[128:192],dim=1)
    def retrieval(r):
        return int(((x @ r @ y.T).argmax(dim=1)==torch.arange(64)).sum())
    donor = [paired_direction(za,k) for k in range(3)]
    def transported(r):
        return [outcomes(zb,d @ r,k) for k,d in enumerate(donor)]
    real = transported(rot)
    counts, paired_projected, paired_full = {}, [], []
    for k,name in enumerate(CONCEPTS):
        native_proj = outcomes(zb,paired_direction(zb,k),k)
        native_full = outcomes(b,paired_direction(b,k),k)
        paired_projected.append(contingency(real[k],native_proj))
        paired_full.append(contingency(real[k],native_full))
        counts[name] = dict(donor_full=int(outcomes(a,paired_direction(a,k),k).sum()),
                            donor_projected=int(outcomes(za,donor[k],k).sum()),
                            native_projected=int(native_proj.sum()),
                            native_full=int(native_full.sum()),
                            transported=int(real[k].sum()))
    null_retrieval, null_semantic = [], []
    for seed in SEEDS:
        perm = torch.randperm(128,generator=torch.Generator().manual_seed(seed))
        r = rotation(za[:128],zb[perm])
        null_retrieval.append(retrieval(r))
        null_semantic.append(sum(int(v.sum()) for v in transported(r)))
    observed_retrieval = retrieval(rot)
    observed = sum(row["transported"] for row in counts.values())
    exceed = sum(v>=observed for v in null_semantic)
    # Nearest-rank 95th percentile, fixed sample count 199.
    q95 = sorted(null_retrieval)[189]
    med = sorted(null_semantic)[99]
    gates = dict(retrieval=observed_retrieval>=32 and observed_retrieval>q95,
                 native_and_donor=all(row["native_full"]>=18 and row["donor_projected"]>=18
                                      for row in counts.values()),
                 transported=observed>=54 and all(row["transported"]>=16 for row in counts.values()),
                 shuffle_exceedance=1+exceed<=10,
                 shuffle_advantage=observed-med>=12)
    return dict(concepts=counts,anchor_retrieval=observed_retrieval,
                anchor_null_hist=histogram(null_retrieval,64),
                semantic_null_hist=histogram(null_semantic,72),
                transported_total=observed,shuffle_exceedances=exceed,
                paired_native_projected=[sum(c[i] for c in paired_projected) for i in range(4)],
                paired_native_full=[sum(c[i] for c in paired_full) for i in range(4)],
                gates=gates,verdict="SUPPORTED_READOUT" if all(gates.values()) else "NOT_SUPPORTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if torch.cuda.device_count() < 2:
        raise ValueError("two CUDA devices required")
    paths = [args.root / p for p in RELATIVE_DIRS]
    for p, expected_type, width, count in zip(paths, ("qwen3_5", "llama"), (1024, 2048), (24, 22)):
        cfg = json.loads((p/"config.json").read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config", cfg)
        if (cfg.get("model_type") not in {expected_type, expected_type+"_text"}
                or text_cfg.get("hidden_size") != width
                or text_cfg.get("num_hidden_layers") != count):
            raise ValueError("unexpected local model geometry")
    hashes = [fingerprint(p) for p in paths]
    if tuple(hashes) != EXPECTED_HASHES:
        raise ValueError("local checkpoint fingerprint differs from v1")
    texts = cohort()
    a, b = [extract(p, layer, f"cuda:{i}", texts)
            for i, (p, layer) in enumerate(zip(paths, LAYERS))]
    if hashes != [fingerprint(p) for p in paths]:
        raise ValueError("checkpoint changed during extraction")
    scores = evaluate(a, b)
    print(json.dumps(dict(**scores, source_sha256=hashes[0],
                          target_sha256=hashes[1])))


if __name__ == "__main__":
    main()
