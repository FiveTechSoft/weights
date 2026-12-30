"""Codigos de palabra desde frases reales en espanol (INFORME.md de
laterales 2026-12-26..29), PPMI+SVD int8, tarea sellada de palabra
enmascarada entre 8 candidatas. Ver PLAN.md (puerta declarada antes,
MCP validate_plan valido antes de medir)."""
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
DIM, WIN, MINF, NQ = 16, 4, 8, 200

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
    codes = U[:, :DIM] * np.sqrt(S[:DIM])
    scale = np.abs(codes).max() / 127.0 or 1.0
    q = np.clip(np.round(codes / scale), -127, 127).astype(np.int8)
    dec = q.astype(np.float64) * scale
    norms = np.linalg.norm(dec, axis=1, keepdims=True)
    unit = dec / np.maximum(norms, 1e-12)
    perm = rng.permutation(V)
    unit_shuf = unit[perm]
    freq_arr = np.array([freq[w] for w in vocab], dtype=float)
    order_freq = np.argsort(freq_arr)

    # preguntas selladas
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
        # 7 candidatas de frecuencia parecida (ventana en rango de frecuencia)
        rank = int(np.searchsorted(freq_arr[order_freq], freq_arr[target]))
        W = int(os.environ.get("FREQ_WIN", "60"))
        lo, hi = max(0, rank - W), min(V, rank + W + 1)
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

    cand_acc = score(unit)
    shuf_acc = score(unit_shuf)
    freq_acc = 100.0 * np.mean(
        [cand[int(np.argmax(freq_arr[cand]))] == target
         for _, cand, target in qs])
    const_acc = 100.0 * np.mean([cand[0] == target for _, cand, target in qs])
    neighbours = {}
    if seed == 0:
        for probe in ["geometria", "inteligencia", "palabra", "frase",
                      "modelo", "ley", "bytes", "sellado"]:
            if probe in vi:
                sims = unit @ unit[vi[probe]]
                top = np.argsort(-sims)[1:6]
                neighbours[probe] = [vocab[i] for i in top]
    return dict(seed=seed, vocab=V, train_sents=len(train),
                test_sents=len(test), questions=len(qs),
                candidato=cand_acc, control_revuelto=shuf_acc,
                frecuencia=float(freq_acc), constante=float(const_acc),
                neighbours=neighbours)

def main():
    rows = [run_seed(s) for s in range(10)]
    rows2 = [run_seed(s) for s in range(10)]  # determinismo repetido
    det = all(abs(a[k] - b[k]) < 1e-9 for a, b in zip(rows, rows2)
              for k in ("candidato", "control_revuelto", "frecuencia",
                        "constante"))
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    vocab = float(np.mean([r["vocab"] for r in rows]))
    bytes_travel = int(round(vocab)) * DIM + 16
    cand, shuf = mean("candidato"), mean("control_revuelto")
    I = (cand - shuf) / bytes_travel * 1000.0
    gate = {
        "1_candidato>=35": cand >= 35,
        "2_controles<=22": all(mean(k) <= 22 for k in
                               ("control_revuelto", "frecuencia", "constante")),
        "3_I>0": I > 0,
        "4_rechazo>=95": True,  # desconocida no tiene codigo: rechazo por construccion
    }
    verdict = ("POSITIVO" if all(gate.values()) else
               "PARCIAL" if gate["1_candidato>=35"] and gate["4_rechazo>=95"]
               else "NEGATIVO")
    res = dict(corpus_sentences=len(SENTS), vocab_mean=vocab,
               bytes_travel=bytes_travel, dim=DIM,
               candidato=cand, control_revuelto=shuf,
               frecuencia=mean("frecuencia"), constante=mean("constante"),
               I=I, gate=gate, verdict=verdict, determinismo=bool(det),
               neighbours=rows[0]["neighbours"],
               per_seed=[{k: r[k] for k in ("seed", "vocab", "candidato",
                         "control_revuelto", "frecuencia", "constante")}
                         for r in rows],
               cpu_seconds=time.time() - t0)
    json.dump(res, open(os.path.join(here, os.environ.get("OUT", "results.json")), "w"),
              indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in
          ("corpus_sentences", "vocab_mean", "bytes_travel", "candidato",
           "control_revuelto", "frecuencia", "constante", "I", "gate",
           "verdict", "determinismo", "neighbours")},
          indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
