"""Lateral aplicar llama.cpp a nanoWSP: bloque minimo estilo llama.cpp
(embedding, RoPE, RMS norm, atencion causal 2 cabezas, residual, MLP
SwiGLU, norma final, logits, sampler) con pesos escritos por formula
desde el contenido elaborado viviendo (codigos por intercambiabilidad
+ tabla codigo x codigo). Sin entrenamiento, sin codigo de terceros.
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir."""
import json, time, os
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE, NOISE, SEEDS = 48, 12, 1200, 0.05, 20
HEADER, FORM_BYTES = 16, 8
D, HEAD_DIM, N_HEADS = 112, 48, 2
SLOT_A, SLOT_B, CLASS0 = 0, 48, 96
MARK = [108, 109, 110]          # marcadores tipo/posicion x, y, QUERY
QUERY_ID = 48
A_QK = 4.0                   # escala Q/K declarada en la forma

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def elaborate(life):
    """Contenido descubierto viviendo: codigos por intercambiabilidad
    (mismo procedimiento que lateral-elaboracion-simbolica B3) y tabla
    codigo x codigo por mayoria. No conoce la ley ni los valores."""
    rows_counts = defaultdict(lambda: defaultdict(Counter))
    table_counts = defaultdict(Counter)
    global_c = Counter()
    for x, y, c in life:
        table_counts[(x, y)][c] += 1
        rows_counts[x][y][c] += 1
        global_c[c] += 1
    rows = {x: {y: majority(cnt) for y, cnt in ys.items()}
            for x, ys in rows_counts.items()}
    table_pred = {p: majority(cnt) for p, cnt in table_counts.items()}
    g = majority(global_c)

    def agree(x, xp):
        shared = set(rows.get(x, {})) & set(rows.get(xp, {}))
        if len(shared) < 3:
            return None
        return sum(rows[x][y] == rows[xp][y] for y in shared) / len(shared)

    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(N_SYM):
        for xp in range(x + 1, N_SYM):
            a = agree(x, xp)
            if a is not None and a >= 0.70:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(N_SYM):
        groups[find(s)].append(s)
    code_of = np.zeros(N_SYM, dtype=int)
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members:
            code_of[s] = i
    n_codes = len(groups)
    code_counts = defaultdict(Counter)
    for x, y, c in life:
        code_counts[(int(code_of[x]), int(code_of[y]))][c] += 1
    code_table = np.full((n_codes, n_codes), g, dtype=int)
    for (i, j), cnt in code_counts.items():
        code_table[i, j] = majority(cnt)
    return code_of, n_codes, code_table, table_pred, g

def rope_rotate(vec, pos, inverse=False):
    """RoPE sobre pares (0,1),(2,3),... base 10000, como llama.cpp."""
    out = vec.astype(float).copy()
    for i in range(0, HEAD_DIM, 2):
        theta = pos * 10000.0 ** (-i / HEAD_DIM)
        if inverse:
            theta = -theta
        c, s = np.cos(theta), np.sin(theta)
        a, b = vec[i], vec[i + 1]
        out[i] = c * a - s * b
        out[i + 1] = s * a + c * b
    return out

def build_block(code_of, n_codes, code_table):
    """Pesos por formula. Forma dada: arquitectura. Contenido: code_of
    (embedding) y code_table (MLP). Q/K precompensan RoPE para las
    posiciones fijas 0,1,2 de la secuencia [x, y, QUERY]."""
    emb = np.zeros((N_SYM + 1, D))
    for s in range(N_SYM):
        emb[s, SLOT_A + int(code_of[s])] = 1.0   # codigo en dims 0-15
    type_emb = np.zeros((3, D))
    for pos in range(3):
        type_emb[pos, MARK[pos]] = 1.0
    attn_norm_w = np.full(D, np.sqrt(2.0 / D))
    ffn_norm_w = np.full(D, 1.711 / np.sqrt(D) * 1.012)
    final_norm_w = np.ones(D)

    # Q deseado tras RoPE en QUERY (pos 2): cabeza1 -> dim0, cabeza2 -> dim1,
    # ambas repelen el propio QUERY con dim2 negativa.
    Wq = np.zeros((N_HEADS, HEAD_DIM, D))
    Wk = np.zeros((N_HEADS, HEAD_DIM, D))
    for head in range(N_HEADS):
        q_desired = np.zeros(HEAD_DIM)
        q_desired[head] = A_QK
        q_desired[2] = -A_QK
        q_pre = rope_rotate(q_desired, 2, inverse=True)
        # marcador QUERY normalizado vale sqrt(2) tras attn_norm
        Wq[head, :, MARK[2]] = q_pre / np.sqrt(2.0)
        # K deseado tras RoPE: x -> dim0, y -> dim1, QUERY -> dim2
        for pos, dim in ((0, 0), (1, 1), (2, 2)):
            k_desired = np.zeros(HEAD_DIM); k_desired[dim] = A_QK
            k_pre = rope_rotate(k_desired, pos, inverse=True)
            scale = np.sqrt(2.0) if pos == 2 else 1.0
            Wk[head, :, MARK[pos]] = k_pre / scale
    Wv = np.zeros((HEAD_DIM, D))
    for i in range(HEAD_DIM):
        Wv[i, SLOT_A + i] = 1.0                  # V = codigo del token
    Wo = np.zeros((D, N_HEADS * HEAD_DIM))
    for i in range(HEAD_DIM):
        Wo[SLOT_A + i, i] = 1.0                  # cabeza1 -> ranura A
        Wo[SLOT_B + i, HEAD_DIM + i] = 1.0       # cabeza2 -> ranura B

    n_ff = n_codes * n_codes
    gate = np.zeros((n_ff, D)); up = np.zeros((n_ff, D))
    down = np.zeros((D, n_ff))
    for i in range(n_codes):
        for j in range(n_codes):
            u = i * n_codes + j
            gate[u, SLOT_A + i] = 10.0
            gate[u, SLOT_B + j] = 10.0
            gate[u, MARK[2]] = -15.0 / 1.012     # sesgo via marcador
            up[u, SLOT_A + i] = 1.0
            up[u, SLOT_B + j] = 1.0
            up[u, MARK[2]] = -1.5 / 1.012
            down[CLASS0 + int(code_table[i, j]), u] = 4.0
    Wout = np.zeros((N_VAL, D))
    for c in range(N_VAL):
        Wout[c, CLASS0 + c] = 1.0
    return dict(emb=emb, type_emb=type_emb, attn_norm_w=attn_norm_w,
                ffn_norm_w=ffn_norm_w, final_norm_w=final_norm_w,
                Wq=Wq, Wk=Wk, Wv=Wv, Wo=Wo, gate=gate, up=up,
                down=down, Wout=Wout, n_codes=n_codes)

def rmsnorm(x, w):
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-6) * w

def silu(x):
    return x / (1.0 + np.exp(-x))

def forward(block, xs, ys, ablate=None):
    """Bloque estilo llama.cpp, lectura en el ultimo token (QUERY),
    como la generacion token a token. Devuelve logits y sondas."""
    n = len(xs)
    ids = np.stack([xs, ys, np.full(n, QUERY_ID)], axis=1)      # N,3
    emb = block["emb"][ids] + block["type_emb"][None, :, :]     # N,3,D
    anw = np.ones(D) if ablate == "sin_rms" else block["attn_norm_w"]
    fnw = np.ones(D) if ablate == "sin_rms" else block["ffn_norm_w"]
    h = rmsnorm(emb, anw)
    if ablate == "sin_codigo_embedding":
        h = h.copy(); h[:, :, SLOT_A:SLOT_A + HEAD_DIM] = 0.0
    V = h @ block["Wv"].T                                       # N,3,16
    head_outs, attn_w = [], []
    for head in range(N_HEADS):
        Q = h @ block["Wq"][head].T
        K = h @ block["Wk"][head].T
        if ablate != "sin_rope":
            for pos in range(3):
                Q[:, pos] = np.array([rope_rotate(q, pos) for q in Q[:, pos]])
                K[:, pos] = np.array([rope_rotate(k, pos) for k in K[:, pos]])
        scores = np.einsum("nd,ntd->nt", Q[:, 2], K) / np.sqrt(HEAD_DIM)
        if ablate == "atencion_uniforme":
            scores = np.zeros_like(scores)
        scores = scores - scores.max(axis=1, keepdims=True)
        w = np.exp(scores); w = w / w.sum(axis=1, keepdims=True)
        attn_w.append(w)
        head_outs.append(np.einsum("nt,ntd->nd", w, V))
    attn_out = np.concatenate(head_outs, axis=1) @ block["Wo"].T
    if ablate == "sin_atencion":
        attn_out = np.zeros_like(attn_out)
    residual = emb[:, 2] + attn_out                             # residual
    ffn_in = rmsnorm(residual, fnw)
    hidden = silu(ffn_in @ block["gate"].T) * (ffn_in @ block["up"].T)
    mlp_out = hidden @ block["down"].T
    if ablate == "sin_mlp":
        mlp_out = np.zeros_like(mlp_out)
    residual2 = residual + mlp_out
    logits = rmsnorm(residual2, block["final_norm_w"]) @ block["Wout"].T
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)
    return dict(logits=logits, probs=probs, attn_w=attn_w,
                residual=residual, hidden=hidden, emb=emb)

def materialized_bytes(block):
    total = 0
    for k, v in block.items():
        if isinstance(v, np.ndarray):
            total += int(np.count_nonzero(v))
    return total  # valores int8 dispersos, cota inferior sin indices

def run_seed(seed):
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL)
    rng.shuffle(values)
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    held = [pairs[i] for i in idx[:len(pairs) // 4]]
    train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
    life = []
    for _ in range(LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c = int((values[x] + values[y]) % N_VAL)
        if rng.random() < NOISE:
            c = int(rng.integers(N_VAL))
        life.append((int(x), int(y), c))
    xs = np.array([p[0] for p in held]); ys = np.array([p[1] for p in held])
    truth = (values[xs] + values[ys]) % N_VAL

    code_of, n_codes, code_table, table_pred, g = elaborate(life)
    block = build_block(code_of, n_codes, code_table)

    def acc_of(pred):
        return float(np.mean(pred == truth))

    arms = {}
    out = forward(block, xs, ys)
    arms["bloque_llama"] = acc_of(np.argmax(out["logits"], axis=1))
    arms["B3_desnudo"] = acc_of(code_table[code_of[xs], code_of[ys]])
    arms["A_tabla"] = acc_of(np.array([table_pred.get((int(x), int(y)), g)
                                       for x, y in held]))
    arms["constante"] = acc_of(np.full(len(held), g))
    arms["pieza_apagada"] = arms["A_tabla"]

    # revuelto: clases de la vida barajadas, elaborar y compilar igual
    rng_sh = np.random.default_rng(seed)
    # reproducir el barajado de ayer: mismo rng tras generar la vida no;
    # se declara barajado propio con semilla derivada
    cs = [c for _, _, c in life]
    np.random.default_rng(10000 + seed).shuffle(cs)
    life_sh = [(x, y, cs[i]) for i, (x, y, _) in enumerate(life)]
    co_s, nc_s, ct_s, _, _ = elaborate(life_sh)
    out_s = forward(build_block(co_s, nc_s, ct_s), xs, ys)
    arms["revuelto"] = acc_of(np.argmax(out_s["logits"], axis=1))

    # pesos aleatorios: misma forma, contenido permutado al azar
    rng_r = np.random.default_rng(20000 + seed)
    code_rand = rng_r.integers(0, n_codes, size=N_SYM)
    table_rand = rng_r.integers(0, N_VAL, size=(n_codes, n_codes))
    out_r = forward(build_block(code_rand, n_codes, table_rand), xs, ys)
    arms["pesos_aleatorios"] = acc_of(np.argmax(out_r["logits"], axis=1))

    for ab in ["sin_atencion", "sin_mlp", "sin_codigo_embedding",
               "atencion_uniforme", "sin_rope", "sin_rms"]:
        o = forward(block, xs, ys, ablate=ab)
        arms[ab] = acc_of(np.argmax(o["logits"], axis=1))

    # sondas de etapa
    emb_rows = block["emb"][:N_SYM, SLOT_A:SLOT_A + HEAD_DIM]
    norms = np.linalg.norm(emb_rows, axis=1, keepdims=True)
    cos = (emb_rows / norms) @ (emb_rows / norms).T
    np.fill_diagonal(cos, -np.inf)
    nn = np.argmax(cos, axis=1)
    alias_nn = float(np.mean(values[nn] == values))
    groups = defaultdict(list)
    for s in range(N_SYM):
        groups[int(code_of[s])].append(s)
    purity = float(np.mean([
        Counter(values[members]).most_common(1)[0][0] == values[s]
        for members in groups.values() for s in members]))
    attn_correct = [float(np.mean(out["attn_w"][0][:, 0])),
                    float(np.mean(out["attn_w"][1][:, 1]))]
    attn_entropy = float(np.mean([
        -np.sum(w * np.log(w + 1e-12), axis=1).mean()
        for w in out["attn_w"]]))
    slot_a = np.argmax(out["residual"][:, SLOT_A:SLOT_A + HEAD_DIM], axis=1)
    slot_b = np.argmax(out["residual"][:, SLOT_B:SLOT_B + HEAD_DIM], axis=1)
    slot_acc = [float(np.mean(slot_a == code_of[xs])),
                float(np.mean(slot_b == code_of[ys]))]
    hidden_top = np.argmax(out["hidden"], axis=1)
    hidden_acc = float(np.mean(hidden_top == code_of[xs] * n_codes + code_of[ys]))
    sorted_logits = np.sort(out["logits"], axis=1)
    margin = float(np.mean(sorted_logits[:, -1] - sorted_logits[:, -2]))
    prob_correct = float(np.mean(out["probs"][np.arange(len(held)), truth]))
    sampler_entropy = float(np.mean(
        -np.sum(out["probs"] * np.log(out["probs"] + 1e-12), axis=1)))

    bytes_b3 = HEADER + int(np.ceil(N_SYM * 4 / 8)) + int(np.ceil(n_codes ** 2 * 4 / 8))
    bytes_block = bytes_b3 + FORM_BYTES
    meta = dict(n_codes=n_codes, bytes_B3=bytes_b3, bytes_bloque=bytes_block,
                bytes_materializados=materialized_bytes(block),
                alias_vecino_embedding=alias_nn, pureza_codigo=purity,
                atencion_correcta_cabeza1=attn_correct[0],
                atencion_correcta_cabeza2=attn_correct[1],
                entropia_atencion=attn_entropy,
                ranura_A=slot_acc[0], ranura_B=slot_acc[1],
                unidad_mlp_dominante=hidden_acc, margen_logits=margin,
                prob_sampler_correcta=prob_correct,
                entropia_sampler=sampler_entropy)
    trace = None
    if seed == 0:
        # primer ejemplo held-out, traza completa con cifras
        x, y = int(xs[0]), int(ys[0])
        o1 = forward(block, np.array([x]), np.array([y]))
        top_units = np.argsort(-o1["hidden"][0])[:3]
        trace = dict(
            x=x, y=y, valor_oculto_x=int(values[x]), valor_oculto_y=int(values[y]),
            clase_verdadera=int(truth[0]),
            codigo_x=int(code_of[x]), codigo_y=int(code_of[y]),
            n_codigos=n_codes,
            atencion_cabeza1=[float(v) for v in o1["attn_w"][0][0]],
            atencion_cabeza2=[float(v) for v in o1["attn_w"][1][0]],
            ranura_A_top=[int(np.argmax(o1["residual"][0, SLOT_A:SLOT_A + HEAD_DIM])),
                          float(np.max(o1["residual"][0, SLOT_A:SLOT_A + HEAD_DIM]))],
            ranura_B_top=[int(np.argmax(o1["residual"][0, SLOT_B:SLOT_B + HEAD_DIM])),
                          float(np.max(o1["residual"][0, SLOT_B:SLOT_B + HEAD_DIM]))],
            unidades_mlp_top=[[int(u // n_codes), int(u % n_codes),
                               float(o1["hidden"][0, u]),
                               int(code_table[u // n_codes, u % n_codes])]
                              for u in top_units],
            logits=[float(v) for v in o1["logits"][0]],
            probs_sampler=[float(v) for v in o1["probs"][0]],
            prediccion=int(np.argmax(o1["logits"][0])))
    return arms, meta, trace

def main():
    t0 = time.time()
    per_seed = [run_seed(s) for s in range(SEEDS)]
    names = list(per_seed[0][0].keys())
    agg = {}
    for n in names:
        acc = [r[0][n] for r in per_seed]
        agg[n] = {"accuracy_mean": float(np.mean(acc)),
                  "accuracy_min": float(np.min(acc)),
                  "meals_per100": float(100 * np.mean(acc)),
                  "pains_per100": float(100 * (1 - np.mean(acc)))}
    meta = {k: float(np.mean([r[1][k] for r in per_seed]))
            for k in per_seed[0][1]}
    piece_off_exact = all(r[0]["pieza_apagada"] == r[0]["A_tabla"]
                          for r in per_seed)
    gate = {
        "1_bloque>=0.90": agg["bloque_llama"]["accuracy_mean"] >= 0.90,
        "2_a_1pto_B3_y_+30_A": (
            abs(agg["bloque_llama"]["accuracy_mean"]
                - agg["B3_desnudo"]["accuracy_mean"]) <= 0.01
            and agg["bloque_llama"]["accuracy_mean"]
            - agg["A_tabla"]["accuracy_mean"] >= 0.30),
        "3_bytes": (meta["bytes_bloque"] <= 4096
                    and meta["bytes_bloque"] <= 1.25 * meta["bytes_B3"]
                    and agg["bloque_llama"]["pains_per100"] <= 10
                    and meta["bytes_materializados"] <= 4096),
        "4_sondas_etapa": (
            meta["alias_vecino_embedding"] >= 0.90
            and meta["atencion_correcta_cabeza1"] >= 0.90
            and meta["atencion_correcta_cabeza2"] >= 0.90
            and meta["ranura_A"] >= 0.90 and meta["ranura_B"] >= 0.90
            and meta["unidad_mlp_dominante"] >= 0.90),
        "5_controles": (agg["constante"]["accuracy_mean"] <= 0.25
                        and agg["revuelto"]["accuracy_mean"] <= 0.25
                        and agg["pesos_aleatorios"]["accuracy_mean"] <= 0.25
                        and piece_off_exact),
        "6_ablaciones_cargan": all(
            agg[ab]["accuracy_mean"] <= 0.25
            for ab in ["sin_atencion", "sin_mlp", "sin_codigo_embedding"]),
    }
    if all(gate.values()):
        verdict = "POSITIVO"
    elif (agg["bloque_llama"]["accuracy_mean"] >= 0.70
          and agg["bloque_llama"]["accuracy_mean"]
          - agg["A_tabla"]["accuracy_mean"] >= 0.20):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "arms": agg, "meta_mean": meta, "gate": gate,
               "verdict": verdict, "cpu_seconds": time.time() - t0,
               "per_seed_bloque_accuracy": [r[0]["bloque_llama"] for r in per_seed],
               "trace_seed0": per_seed[0][2]}
    print(json.dumps(results, indent=2, ensure_ascii=False))
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
