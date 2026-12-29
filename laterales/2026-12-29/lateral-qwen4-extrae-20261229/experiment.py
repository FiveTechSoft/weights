import json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "/home/hatch/workspace/weights-improvement/models/Qwen2.5-0.5B"
DIM = 8

RELATIONS = {
 "capital-de": [("France","Paris"),("Spain","Madrid"),("Italy","Rome"),
  ("Germany","Berlin"),("Portugal","Lisbon"),("Norway","Oslo"),
  ("Sweden","Stockholm"),("Finland","Helsinki"),("Denmark","Copenhagen"),
  ("Poland","Warsaw"),("Greece","Athens"),("Turkey","Ankara"),
  ("Egypt","Cairo"),("Japan","Tokyo"),("China","Beijing"),
  ("India","Delhi"),("Brazil","Brasilia"),("Canada","Ottawa"),
  ("Mexico","Mexico City"),("Australia","Canberra")],
 "plural": [("cat","cats"),("dog","dogs"),("book","books"),("tree","trees"),
  ("house","houses"),("car","cars"),("bird","birds"),("fish","fishes"),
  ("child","children"),("man","men"),("woman","women"),("foot","feet"),
  ("tooth","teeth"),("mouse","mice"),("city","cities"),("box","boxes"),
  ("watch","watches"),("baby","babies"),("leaf","leaves"),("knife","knives")],
 "pasado": [("walk","walked"),("play","played"),("jump","jumped"),
  ("look","looked"),("work","worked"),("call","called"),("open","opened"),
  ("close","closed"),("go","went"),("come","came"),("see","saw"),
  ("take","took"),("give","gave"),("write","wrote"),("read","read"),
  ("eat","ate"),("drink","drank"),("run","ran"),("sing","sang"),
  ("buy","bought")],
 "comparativo": [("big","bigger"),("small","smaller"),("fast","faster"),
  ("slow","slower"),("hot","hotter"),("cold","colder"),("tall","taller"),
  ("short","shorter"),("young","younger"),("old","older"),("good","better"),
  ("bad","worse"),("happy","happier"),("easy","easier"),("strong","stronger"),
  ("weak","weaker"),("bright","brighter"),("dark","darker"),("rich","richer"),
  ("poor","poorer")],
 "antonimo": [("hot","cold"),("big","small"),("fast","slow"),("happy","sad"),
  ("good","bad"),("easy","difficult"),("rich","poor"),("strong","weak"),
  ("bright","dark"),("young","old"),("tall","short"),("open","closed"),
  ("love","hate"),("win","lose"),("buy","sell"),("come","go"),
  ("up","down"),("left","right"),("day","night"),("true","false")],
 "moneda-de": [("Japan","yen"),("Britain","pound"),("Switzerland","franc"),
  ("Sweden","krona"),("Norway","krone"),("Denmark","krone"),
  ("Poland","zloty"),("Hungary","forint"),("India","rupee"),
  ("China","yuan"),("Korea","won"),("Russia","ruble"),("Brazil","real"),
  ("Mexico","peso"),("Thailand","baht"),("Turkey","lira"),
  ("Israel","shekel"),("Egypt","pound"),("Canada","dollar"),
  ("Australia","dollar")],
}
# nota: moneda-de comparte B entre pares (krone/pound/dollar repetidos);
# candidatos sellados se deduplican por B en la evaluacion.

def load_embeddings(words):
    from transformers import AutoTokenizer
    from safetensors.torch import load_file
    tok = AutoTokenizer.from_pretrained(MODEL)
    emb = load_file(os.path.join(MODEL, "model.safetensors"))["model.embed_tokens.weight"].float().numpy()
    vecs, ntok = {}, {}
    for w in words:
        ids = tok.encode(" " + w, add_special_tokens=False)
        ntok[w] = len(ids)
        vecs[w] = emb[ids].mean(axis=0)
    return vecs, ntok, emb.shape

def extract(vecs, words):
    X = np.stack([vecs[w] for w in words]).astype(np.float64)
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:DIM].T
    scale = np.abs(P).max(axis=0) / 127.0
    codes = np.clip(np.round(P / scale), -127, 127).astype(np.int8)
    code = {w: codes[i].astype(np.float64) for i, w in enumerate(words)}
    rel_vec = {}
    for rel, pairs in RELATIONS.items():
        train = pairs[:12]
        v = np.mean([code[b] - code[a] for a, b in train], axis=0)
        rel_vec[rel] = np.clip(np.round(v), -127, 127).astype(np.int8).astype(np.float64)
    return code, rel_vec

def evaluate(code, rel_vec, shuffle=False):
    rels = list(RELATIONS)
    mapping = {r: r for r in rels}
    if shuffle:
        rng = np.random.default_rng(0)
        perm = list(rng.permutation(rels))
        if perm == rels:
            perm = perm[::-1]
        mapping = dict(zip(rels, perm))
    per, correct, total, const_correct = {}, 0, 0, 0
    for rel, pairs in RELATIONS.items():
        sealed = pairs[12:]
        cand_words = []
        for _, b in sealed:
            if b not in cand_words:
                cand_words.append(b)
        c = 0
        for a, b in sealed:
            target = code[a] + rel_vec[mapping[rel]]
            pred = min(cand_words, key=lambda w: float(np.sum((code[w] - target) ** 2)))
            c += int(pred == b)
            const_correct += int(cand_words[0] == b)
        per[rel] = {"acc": c / len(sealed), "n": len(sealed), "candidates": len(cand_words)}
        correct += c; total += len(sealed)
    return {"acc": correct / total, "correct": correct, "total": total,
            "per_relation": per, "constant_acc": const_correct / total}

def main():
    t0 = time.time()
    words = sorted({w for pairs in RELATIONS.values() for pair in pairs for w in pair})
    vecs, ntok, shape = load_embeddings(words)
    code, rel_vec = extract(vecs, words)
    real = evaluate(code, rel_vec)
    revuelto = evaluate(code, rel_vec, shuffle=True)
    # pieza apagada: repetir extraccion, cifra a cifra
    code2, rel_vec2 = extract(vecs, words)
    real2 = evaluate(code2, rel_vec2)
    piece_off = (real["acc"] == real2["acc"] and
                 all(np.array_equal(code[w], code2[w]) for w in words))
    # forma sin contenido: embeddings aleatorios, misma extraccion
    rng = np.random.default_rng(0)
    std = float(np.std(np.stack([vecs[w] for w in words])))
    rvecs = {w: rng.normal(0, std, size=shape[1]) for w in words}
    rcode, rrel = extract(rvecs, words)
    random_arm = evaluate(rcode, rrel)
    nbytes = len(words) * DIM + len(RELATIONS) * DIM
    model_bytes = os.path.getsize(os.path.join(MODEL, "model.safetensors"))
    scope = len(words) * len(RELATIONS)
    res = {
        "model_local": "Qwen2.5-0.5B (no hay Qwen4 en esta maquina)",
        "vocab_words": len(words), "dim": DIM,
        "words_multi_token": sum(1 for v in ntok.values() if v > 1),
        "artefact_bytes": nbytes,
        "real": real, "revuelto_acc": revuelto["acc"],
        "constant_acc": real["constant_acc"],
        "random_weights_acc": random_arm["acc"],
        "piece_off_exact": bool(piece_off),
        "I_artefact": (real["acc"] - revuelto["acc"]) / nbytes * 1000,
        "scope_combinations": scope,
        "scope_per_byte": scope / nbytes,
        "model_bytes": model_bytes,
        "I_model_if_it_travelled": (real["acc"] - revuelto["acc"]) / model_bytes * 1000,
        "cpu_seconds": round(time.time() - t0, 2),
    }
    gate = {
        "1_sellado>=50": real["acc"] >= 0.50,
        "2_controles<=25": revuelto["acc"] <= 0.25 and real["constant_acc"] <= 0.25,
        "3_real-aleatorio>=30pp": real["acc"] - random_arm["acc"] >= 0.30,
        "4_bytes<=4096": nbytes <= 4096,
        "5_pieza_apagada": bool(piece_off),
    }
    res["gate"] = gate
    res["verdict"] = ("POSITIVO" if all(gate.values()) else
                      "PARCIAL" if gate["2_controles<=25"] and gate["5_pieza_apagada"]
                      and real["acc"] >= 0.35 else "NEGATIVO")
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
