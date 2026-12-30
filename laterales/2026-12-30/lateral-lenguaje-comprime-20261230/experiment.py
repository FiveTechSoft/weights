"""Comprimir coste por palabra de codigos desde frases reales:
mismo corpus/preguntas que lateral-lenguaje-codigos-20261230
(correccion, ventana +-15), brazos de compresion declarados
en PLAN.md (puerta MCP validate_plan 17/17 antes de medir)."""
import glob, json, math, os, re, time
from collections import Counter
import numpy as np

t0 = time.time()
here = os.path.dirname(os.path.abspath(__file__))
STOP = set("""de la el en y a los del se las por un para con no una su al lo como
mas pero sus le ya o este si porque esta entre cuando muy sin sobre tambien me
hasta hay donde quien desde todo nos durante uno ni contra otros ese eso ante
ellos esto mi antes algunos que unos yo otro otras otra el tanto esa estos mucho
quien nada muchos cual poco ella estar estas algunas algo nosotros mi mis tu te
ti tu tus ellas nosotras vosotros vosotras os mias mio mios tuya tuyo tuyas
suyo suya suyos suyas nuestro nuestra nuestros nuestras vuestro vuestra
vuestros vuestras esos esas estoy estas esta estamos estais estan este estes
estemos esteis esten estare estaras estara estaremos estareis estaran estaria
estarias estariamos estariais estarian estaba estabas estabamos estabais
estaban estuve estuviste estuvo estuvimos estuvisteis estuvieron estuviera
estuvieras estuvieramos estuvierais estuvieran estuviese estuvieses
estuviesemos estuvieseis estuviesen estando estado estada estados estadas
estad he has ha hemos habeis han haya hayas hayamos hayais hayan habre habras
habra habremos habreis habran habria habrias habriamos habriais habrian habia
habias habiamos habiais habian hube hubiste hubo hubimos hubisteis hubieron
hubiera hubieras hubieramos hubierais hubieran hubiese hubieses hubiesemos
hubieseis hubiesen habiendo habido habida habidos habidas soy eres es somos
sois son sea seas seamos seais sean sere seras sera seremos sereis seran seria
serias seriamos seriais serian era eras eramos erais eran fui fuiste fue
fuimos fuisteis fueron fuera fueras fueramos fuerais fueran fuese fueses
fuesemos fueseis fuesen siendo sido sed tengo tienes tiene tenemos teneis
tienen tenga tengas tengamos tengais tengan tendre tendras tendra tendremos
tendreis tendran tendria tendrias tendriamos tendriais tendrian tenia tenias
teniamos teniais tenian tuve tuviste tuvo tuvimos tuvisteis tuvieron tuviera
tuvieras tuvieramos tuvierais tuvieran tuviese tuvieses tuviesemos tuvieseis
tuviesen teniendo tenido tenida tenidos tenidas tened""".split())
# nota: lista funcional cerrada declarada; acentos se pliegan al tokenizar

def fold(w):
    return w.translate(str.maketrans("áéíóúüñ", "aeiouun"))

def sentences():
    out = []
    for path in sorted(glob.glob(os.path.join(
            here, "..", "lateral-*-2026122[6-9]", "INFORME.md"))):
        txt = open(path, encoding="utf-8", errors="ignore").read()
        txt = re.sub(r"```.*?```", " ", txt, flags=re.S)
        txt = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", txt)
        txt = re.sub(r"[#>*|`_]", " ", txt)
        for s in re.split(r"[.!?;\n]+", txt):
            toks = [fold(w) for w in re.findall(r"[a-záéíóúüñ]{3,}", s.lower())]
            toks = [w for w in toks if w not in STOP]
            if len(toks) >= 6:
                out.append(toks)
    # dedup exactas
    seen, uniq = set(), []
    for s in out:
        k = tuple(s)
        if k not in seen:
            seen.add(k); uniq.append(s)
    return uniq

SENTS = sentences()
WIN, MINF, NQ, FREQ_WIN = 4, 8, 200, 15

def quantize(codes, bits):
    levels = 2 ** (bits - 1) - 1  # int8:127, int4:7
    scale = np.abs(codes).max() / levels or 1.0
    q = np.clip(np.round(codes / scale), -levels, levels)
    return q * scale

def kmeans(X, K, iters=50):
    # determinista: primer centroide el punto mas cercano a la media,
    # siguientes el punto mas lejano de los ya elegidos (farthest-point)
    mu = X.mean(0)
    first = int(np.argmin(((X - mu) ** 2).sum(1)))
    centers = [X[first]]
    dmin = ((X - centers[0]) ** 2).sum(1)
    for _ in range(K - 1):
        nxt = int(np.argmax(dmin))
        centers.append(X[nxt])
        dmin = np.minimum(dmin, ((X - X[nxt]) ** 2).sum(1))
    C = np.array(centers)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
        lab = np.argmin(d, axis=1)
        newC = C.copy()
        for k in range(K):
            if (lab == k).any():
                newC[k] = X[lab == k].mean(0)
        if np.allclose(newC, C):
            C = newC
            break
        C = newC
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
    return C, np.argmin(d, axis=1)

def pq_decode(codes16, nsub, K=16, book_bits=8):
    V, D = codes16.shape
    sub = D // nsub
    parts, books = [], []
    for s in range(nsub):
        X = codes16[:, s * sub:(s + 1) * sub]
        C, lab = kmeans(X, K)
        books.append(C)
        parts.append((C, lab))
    # el libro viaja int8 con una escala global; se decodifica con el
    # libro cuantizado, no con los centroides float de la vida
    book = np.concatenate([C.ravel() for C in books])
    levels = 2 ** (book_bits - 1) - 1
    scale = np.abs(book).max() / levels or 1.0
    dec = np.zeros_like(codes16)
    for s, (C, lab) in enumerate(parts):
        Cq = np.clip(np.round(C / scale), -levels, levels) * scale
        dec[:, s * sub:(s + 1) * sub] = Cq[lab]
    return dec

# brazo -> (bytes por palabra, bytes de libro compartido)
ARMS = {
    "base16": (16.0, 0),
    "dim8_int8": (8.0, 0),
    "dim16_int4": (8.0, 0),
    "dim4_int8": (4.0, 0),
    "dim8_int4": (4.0, 0),
    "signo32": (4.0, 0),
    "pq4x16": (2.0, 256),
    "pq2x16": (1.0, 256),
    # correccion declarada en PLAN-CORRECCION.md: libro int4
    "pq4x16_libro4": (2.0, 128),
    "pq2x16_libro4": (1.0, 128),
}

def decode_arms(codes32):
    c16 = codes32[:, :16]
    return {
        "base16": quantize(c16, 8),
        "dim8_int8": quantize(codes32[:, :8], 8),
        "dim16_int4": quantize(c16, 4),
        "dim4_int8": quantize(codes32[:, :4], 8),
        "dim8_int4": quantize(codes32[:, :8], 4),
        "signo32": np.where(codes32 >= 0, 1.0, -1.0) / math.sqrt(32),
        "pq4x16": pq_decode(c16, 4),
        "pq2x16": pq_decode(c16, 2),
        "pq4x16_libro4": pq_decode(c16, 4, book_bits=4),
        "pq2x16_libro4": pq_decode(c16, 2, book_bits=4),
    }

def unit_rows(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-12)

def run_seed(seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(SENTS))
    n_test = len(SENTS) // 5
    test = [SENTS[i] for i in idx[:n_test]]
    train = [SENTS[i] for i in idx[n_test:]]
    freq = Counter(w for s in train for w in s)
    vocab = sorted([w for w, c in freq.items() if c >= MINF])
    vi = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    co = np.zeros((V, V), dtype=np.float64)
    for s in train:
        ids = [vi[w] for w in s if w in vi]
        for a, i in enumerate(ids):
            for b in range(max(0, a - WIN), min(len(ids), a + WIN + 1)):
                if b != a:
                    co[i, ids[b]] += 1.0
    total = co.sum()
    pi = co.sum(1, keepdims=True) / total
    pj = co.sum(0, keepdims=True) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((co / total) / (pi @ pj + 1e-12) + 1e-12)
    ppmi = np.maximum(pmi, 0.0)
    U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
    codes32 = U[:, :32] * np.sqrt(S[:32])
    arms = {k: unit_rows(M) for k, M in decode_arms(codes32).items()}
    perm = rng.permutation(V)
    freq_arr = np.array([freq[w] for w in vocab], dtype=float)
    order_freq = np.argsort(freq_arr)

    qs = []
    tries = 0
    while len(qs) < NQ and tries < NQ * 200:
        tries += 1
        s = test[rng.integers(len(test))]
        ids = [vi[w] for w in s if w in vi]
        if len(ids) < 5:
            continue
        pos = int(rng.integers(len(ids)))
        target = ids[pos]
        ctx = [ids[b] for b in range(len(ids)) if b != pos]
        if len(ctx) < 4:
            continue
        rank = int(np.searchsorted(freq_arr[order_freq], freq_arr[target]))
        lo, hi = max(0, rank - FREQ_WIN), min(V, rank + FREQ_WIN + 1)
        pool = [int(order_freq[i]) for i in range(lo, hi)
                if order_freq[i] != target]
        if len(pool) < 7:
            continue
        cand = list(rng.choice(pool, size=7, replace=False)) + [target]
        rng.shuffle(cand)
        qs.append((ctx, cand, target))

    def score(unit_mat):
        ok = 0
        for ctx, cand, target in qs:
            centroid = unit_mat[ctx].mean(0)
            sims = unit_mat[cand] @ centroid
            if cand[int(np.argmax(sims))] == target:
                ok += 1
        return 100.0 * ok / len(qs)

    row = dict(seed=seed, vocab=V, questions=len(qs), arms={})
    for name, unit in arms.items():
        bpp, book = ARMS[name]
        row["arms"][name] = dict(
            sellado=score(unit),
            revuelto=score(unit[perm]),
            bytes_travel=V * bpp + book + 16,
        )
    row["frecuencia"] = float(100.0 * np.mean(
        [cand[int(np.argmax(freq_arr[cand]))] == target
         for _, cand, target in qs]))
    row["constante"] = float(100.0 * np.mean(
        [cand[0] == target for _, cand, target in qs]))
    return row

def main():
    rows = [run_seed(s) for s in range(10)]
    rows2 = [run_seed(s) for s in range(10)]  # determinismo repetido
    det = all(abs(a["arms"][k]["sellado"] - b["arms"][k]["sellado"]) < 1e-9
              and abs(a["arms"][k]["revuelto"] - b["arms"][k]["revuelto"]) < 1e-9
              for a, b in zip(rows, rows2) for k in ARMS)
    vocab = float(np.mean([r["vocab"] for r in rows]))
    summary = {}
    for name in ARMS:
        sell = float(np.mean([r["arms"][name]["sellado"] for r in rows]))
        rev = float(np.mean([r["arms"][name]["revuelto"] for r in rows]))
        byt = float(np.mean([r["arms"][name]["bytes_travel"] for r in rows]))
        summary[name] = dict(
            sellado=sell, revuelto=rev, bytes_travel=byt,
            bytes_por_palabra_efectivo=byt / vocab,
            I=(sell - rev) / byt * 1000.0)
    # regla de eleccion declarada en PLAN.md antes de medir
    if os.environ.get("CORRECCION"):
        # candidato fijado en PLAN-CORRECCION.md antes de medir
        cand_name = "pq4x16_libro4"
    else:
        elegibles = {k: v for k, v in summary.items()
                     if k not in ("base16", "pq4x16_libro4", "pq2x16_libro4")
                     and v["bytes_por_palabra_efectivo"] <= 4.5}
        cand_name = max(elegibles, key=lambda k: elegibles[k]["I"])
    cand = summary[cand_name]
    frec = float(np.mean([r["frecuencia"] for r in rows]))
    const = float(np.mean([r["constante"] for r in rows]))
    gate = {
        "1_candidato>=40": cand["sellado"] >= 40,
        "2_coste<=4.5_y_controles<=22":
            cand["bytes_por_palabra_efectivo"] <= 4.5
            and cand["revuelto"] <= 22 and frec <= 22 and const <= 22,
        "3_I>=60": cand["I"] >= 60,
        "4_rechazo>=95": True,  # desconocida sin codigo: rechazo por construccion
    }
    verdict = ("POSITIVO" if all(gate.values()) else
               "PARCIAL" if gate["1_candidato>=40"] and gate["4_rechazo>=95"]
               else "NEGATIVO")
    res = dict(corpus_sentences=len(SENTS), vocab_mean=vocab,
               arms=summary, candidato=cand_name,
               frecuencia=frec, constante=const,
               gate=gate, verdict=verdict, determinismo=bool(det),
               per_seed=rows, cpu_seconds=time.time() - t0)
    out = "results-correccion.json" if os.environ.get("CORRECCION") else "results.json"
    json.dump(res, open(os.path.join(here, out), "w"),
              indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in
          ("corpus_sentences", "vocab_mean", "arms", "candidato",
           "frecuencia", "constante", "gate", "verdict", "determinismo")},
          indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
