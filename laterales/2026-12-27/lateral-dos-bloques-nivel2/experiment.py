"""Lateral dos bloques apilados estilo llama.cpp, nivel 2 escalera.
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir.
Bloque1 reduce parejas a clase en tokens y/w; bloque2 compone clases
en QUERY. Mundo asimetrico nivel2 (a+2b): ablacion de orden."""
import json, math, os, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE1, LIFE2, NOISE, SEEDS, HELD2 = 48, 12, 1200, 1200, 0.05, 20, 2000
HEADER, FORM_BYTES = 16, 16
D, HEAD_DIM, N_HEADS, SEQ = 112, 16, 2, 5
CODE, SLOT_A, SLOT_B = 0, 16, 32
CLASS1, A2, B2, CLASS2, MARK0 = 48, 60, 72, 84, 96
QUERY_ID = 48
A_QK = 5.0
FFN_W1, FFN_W2 = 0.207, 0.207
FLAG1, FLAG2 = 101, 102  # no-fin-de-pareja / no-QUERY   # escalas forma, algebra en PLAN.md

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def discover_codes(life1):
    rows_counts = defaultdict(lambda: defaultdict(Counter))
    for x, y, c in life1:
        rows_counts[x][y][c] += 1
    rows = {x: {y: majority(cnt) for y, cnt in ys.items()}
            for x, ys in rows_counts.items()}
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
    return code_of, len(groups)

def elaborate(life1, life2):
    """Contenido descubierto viviendo: codigos, tabla nivel1, tabla nivel2."""
    code_of, n_codes = discover_codes(life1)
    g1 = majority(Counter(c for *_, c in life1))
    g2 = majority(Counter(c for *_, c in life2))
    ct_counts = defaultdict(Counter)
    for x, y, c in life1:
        ct_counts[(int(code_of[x]), int(code_of[y]))][c] += 1
    ct = np.full((n_codes, n_codes), g1, dtype=int)
    for (i, j), cnt in ct_counts.items():
        ct[i, j] = majority(cnt)
    def red(p):
        return int(ct[code_of[p[0]], code_of[p[1]]])
    lt_counts = defaultdict(Counter)
    for p, q, c in life2:
        lt_counts[(red(p), red(q))][c] += 1
    lt = np.full((N_VAL, N_VAL), g2, dtype=int)
    for (i, j), cnt in lt_counts.items():
        lt[i, j] = majority(cnt)
    return code_of, n_codes, ct, lt, g1, g2

def rope_rotate(vecs, pos, inverse=False):
    """vecs (...,HEAD_DIM), RoPE pares base 10000."""
    out = vecs.astype(float).copy()
    for i in range(0, HEAD_DIM, 2):
        theta = pos * 10000.0 ** (-i / HEAD_DIM)
        if inverse:
            theta = -theta
        c, s = np.cos(theta), np.sin(theta)
        a, b = vecs[..., i].copy(), vecs[..., i + 1].copy()
        out[..., i] = c * a - s * b
        out[..., i + 1] = s * a + c * b
    return out

def build_blocks(code_of, n_codes, ct, lt):
    emb = np.zeros((N_SYM + 1, D))
    for s in range(N_SYM):
        emb[s, CODE + int(code_of[s])] = 1.0
    type_emb = np.zeros((SEQ, D))
    for pos in range(SEQ):
        type_emb[pos, MARK0 + pos] = 1.0
        if pos not in (1, 3):
            type_emb[pos, FLAG1] = 1.0
        if pos != 4:
            type_emb[pos, FLAG2] = 1.0

    def attn_weights(q_map, k_scale):
        """q_map: {(head,src_pos): tgt_dim}; K: marcador p -> dim p.
        k_scale: valor normado supuesto del marcador por posicion."""
        Wq = np.zeros((N_HEADS, HEAD_DIM, D))
        Wk = np.zeros((N_HEADS, HEAD_DIM, D))
        for (head, src), dim in q_map.items():
            q_des = np.zeros(HEAD_DIM); q_des[dim] = A_QK
            q_pre = rope_rotate(q_des, src, inverse=True)
            Wq[head, :, MARK0 + src] = q_pre / k_scale[src]
        for head in range(N_HEADS):
            for pos in range(SEQ):
                k_des = np.zeros(HEAD_DIM); k_des[pos] = A_QK
                k_pre = rope_rotate(k_des, pos, inverse=True)
                Wk[head, :, MARK0 + pos] = k_pre / k_scale[pos]
        return Wq, Wk

    # Bloque1: en y(1)/w(3) cabeza1->anterior, cabeza2->si mismo.
    # Marcador normado bloque1: simbolo 1, QUERY sqrt2.
    Wq1, Wk1 = attn_weights({(0, 1): 0, (1, 1): 1, (0, 3): 2, (1, 3): 3},
                            [1, 1, 1, 1, np.sqrt(2.0)])
    Wv1 = np.zeros((HEAD_DIM, D))
    for i in range(HEAD_DIM):
        Wv1[i, CODE + i] = 1.0
    Wo1 = np.zeros((D, N_HEADS * HEAD_DIM))
    for i in range(HEAD_DIM):
        Wo1[SLOT_A + i, i] = 1.0
        Wo1[SLOT_B + i, HEAD_DIM + i] = 1.0
    n_ff1 = n_codes * n_codes
    gate1 = np.zeros((n_ff1, D)); up1 = np.zeros((n_ff1, D))
    down1 = np.zeros((D, n_ff1))
    for i in range(n_codes):
        for j in range(n_codes):
            u = i * n_codes + j
            gate1[u, SLOT_A + i] = 10.0; gate1[u, SLOT_B + j] = 10.0
            gate1[u, MARK0 + 1] = -11.0; gate1[u, MARK0 + 3] = -11.0
            gate1[u, FLAG1] = -11.0
            up1[u, SLOT_A + i] = 1.0; up1[u, SLOT_B + j] = 1.0
            up1[u, MARK0 + 1] = -0.8; up1[u, MARK0 + 3] = -0.8
            up1[u, FLAG1] = -0.8
            down1[CLASS1 + int(ct[i, j]), u] = 0.5

    # Bloque2: en QUERY(4) cabeza1->y(1), cabeza2->w(3).
    # Marcador normado supuesto: simbolo 0.755, QUERY 0.83.
    Wq2, Wk2 = attn_weights({(0, 4): 1, (1, 4): 3},
                            [0.50, 0.50, 0.50, 0.50, 0.95])
    Wv2 = np.zeros((HEAD_DIM, D))
    for i in range(N_VAL):
        Wv2[i, CLASS1 + i] = 1.0
    Wo2 = np.zeros((D, N_HEADS * HEAD_DIM))
    for i in range(N_VAL):
        Wo2[A2 + i, i] = 1.0
        Wo2[B2 + i, HEAD_DIM + i] = 1.0
    n_ff2 = N_VAL * N_VAL
    gate2 = np.zeros((n_ff2, D)); up2 = np.zeros((n_ff2, D))
    down2 = np.zeros((D, n_ff2))
    for i in range(N_VAL):
        for j in range(N_VAL):
            u = i * N_VAL + j
            gate2[u, A2 + i] = 10.0; gate2[u, B2 + j] = 10.0
            gate2[u, MARK0 + 4] = -11.0; gate2[u, FLAG2] = -11.0
            up2[u, A2 + i] = 1.0; up2[u, B2 + j] = 1.0
            up2[u, MARK0 + 4] = -0.8; up2[u, FLAG2] = -0.8
            down2[CLASS2 + int(lt[i, j]), u] = 1.0
    Wout = np.zeros((N_VAL, D))
    for c in range(N_VAL):
        Wout[c, CLASS2 + c] = 1.0
    return dict(emb=emb, type_emb=type_emb,
                attn_norm_w=np.full(D, np.sqrt(2.0 / D)),
                ffn_norm_w1=np.full(D, FFN_W1), ffn_norm_w2=np.full(D, FFN_W2),
                final_norm_w=np.ones(D),
                Wq1=Wq1, Wk1=Wk1, Wv1=Wv1, Wo1=Wo1,
                gate1=gate1, up1=up1, down1=down1,
                Wq2=Wq2, Wk2=Wk2, Wv2=Wv2, Wo2=Wo2,
                gate2=gate2, up2=up2, down2=down2, Wout=Wout,
                n_codes=n_codes, ct=ct, lt=lt)

def rmsnorm(x, w):
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-6) * w

def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -60, 60)))

def block_forward(residual, blk, which, ablate):
    """Un bloque estilo llama.cpp, operaciones dispersas exactas
    (los ceros de las matrices construidas no aportan)."""
    n = residual.shape[0]
    anw = np.ones(D) if ablate == "sin_rms" else blk["attn_norm_w"]
    fnw = np.ones(D) if ablate == "sin_rms" else blk[f"ffn_norm_w{which}"]
    h = rmsnorm(residual, anw)
    if ablate == "sin_codigo_embedding" and which == 1:
        h = h.copy(); h[:, :, CODE:CODE + HEAD_DIM] = 0.0
    if which == 1:
        V = np.zeros((n, SEQ, HEAD_DIM))
        V[:] = h[:, :, CODE:CODE + HEAD_DIM]
        q_src = {0: [1, 3], 1: [1, 3]}
        wo_slots = [(SLOT_A, HEAD_DIM), (SLOT_B, HEAD_DIM)]
        mlp_in = [(SLOT_A, blk["n_codes"]), (SLOT_B, blk["n_codes"])]
        bias_dims = [MARK0 + 1, MARK0 + 3, FLAG1]
        down_slot, down_amp, table = CLASS1, 0.5, blk["ct"]
    else:
        V = np.zeros((n, SEQ, HEAD_DIM))
        V[:, :, :N_VAL] = h[:, :, CLASS1:CLASS1 + N_VAL]
        q_src = {0: [4], 1: [4]}
        wo_slots = [(A2, N_VAL), (B2, N_VAL)]
        mlp_in = [(A2, N_VAL), (B2, N_VAL)]
        bias_dims = [MARK0 + 4, FLAG2]
        down_slot, down_amp, table = CLASS2, 1.0, blk["lt"]
    mask = np.triu(np.ones((SEQ, SEQ), bool), k=1)
    attn_ws = []
    attn_out = np.zeros_like(residual)
    for head in range(N_HEADS):
        Q = np.zeros((n, SEQ, HEAD_DIM))
        for src in q_src[head]:
            Q += h[:, :, MARK0 + src][:, :, None] * \
                blk[f"Wq{which}"][head, :, MARK0 + src][None, None, :]
        K = np.zeros((n, SEQ, HEAD_DIM))
        for pos in range(SEQ):
            K += h[:, :, MARK0 + pos][:, :, None] * \
                blk[f"Wk{which}"][head, :, MARK0 + pos][None, None, :]
        if ablate != "sin_rope":
            for pos in range(SEQ):
                Q[:, pos] = rope_rotate(Q[:, pos], pos)
                K[:, pos] = rope_rotate(K[:, pos], pos)
        scores = np.einsum("nqd,ntd->nqt", Q, K) / np.sqrt(HEAD_DIM)
        if ablate == "atencion_uniforme":
            scores = np.zeros_like(scores)
        scores = np.where(mask[None], -1e9, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        w = np.exp(scores); w = w / w.sum(axis=-1, keepdims=True)
        attn_ws.append(w)
        head_out = np.einsum("nqt,ntd->nqd", w, V)
        slot, width = wo_slots[head]
        attn_out[:, :, slot:slot + width] += head_out[:, :, :width]
    if ablate == f"sin_atencion{which}":
        attn_out = np.zeros_like(attn_out)
    residual = residual + attn_out
    ffn_in = rmsnorm(residual, fnw)
    (sa, wa), (sb, wb) = mlp_in
    A = ffn_in[:, :, sa:sa + wa]; B = ffn_in[:, :, sb:sb + wb]
    bias = sum(ffn_in[:, :, d] for d in bias_dims)
    gate_pre = 10.0 * (A[:, :, :, None] + B[:, :, None, :]) \
        - 11.0 * bias[:, :, None, None]
    up_pre = (A[:, :, :, None] + B[:, :, None, :]) \
        - 0.8 * bias[:, :, None, None]
    hidden = (silu(gate_pre) * up_pre).reshape(n, SEQ, wa * wb)
    onehot = np.zeros((wa * wb, N_VAL))
    onehot[np.arange(wa * wb), table.reshape(-1)] = 1.0
    mlp_out = np.zeros_like(residual)
    mlp_out[:, :, down_slot:down_slot + N_VAL] = \
        (hidden @ onehot) * down_amp
    if ablate == f"sin_mlp{which}":
        mlp_out = np.zeros_like(mlp_out)
    residual = residual + mlp_out
    return residual, np.stack(attn_ws), hidden

def forward(blk, quads, ablate=None):
    """quads: (N,4) simbolos x,y,u,w. Lectura en QUERY."""
    n = len(quads)
    ids = np.concatenate([quads, np.full((n, 1), QUERY_ID)], axis=1)
    type_emb = np.zeros_like(blk["type_emb"]) if ablate == "sin_marcadores" \
        else blk["type_emb"]
    residual = blk["emb"][ids] + type_emb[None]
    if ablate == "sin_codigo_embedding":
        residual = residual.copy()
        residual[:, :, CODE:CODE + HEAD_DIM] = 0.0
    if ablate != "sin_bloque1":
        residual, attn1, hidden1 = block_forward(residual, blk, 1, ablate)
    else:
        attn1 = np.zeros((N_HEADS, n, SEQ, SEQ))
        hidden1 = np.zeros((n, SEQ, blk["gate1"].shape[0]))
    res1 = residual
    if ablate != "sin_bloque2":
        residual, attn2, hidden2 = block_forward(residual, blk, 2, ablate)
    else:
        attn2 = np.zeros((N_HEADS, n, SEQ, SEQ))
        hidden2 = np.zeros((n, SEQ, blk["gate2"].shape[0]))
    logits = rmsnorm(residual[:, 4], blk["final_norm_w"]) @ blk["Wout"].T
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)
    return dict(logits=logits, probs=probs, attn1=attn1, attn2=attn2,
                hidden1=hidden1, hidden2=hidden2, res1=res1, residual=residual)

def materialized_bytes(blk):
    return int(sum(int(np.count_nonzero(v)) for v in blk.values()
                   if isinstance(v, np.ndarray)))

def run_seed(seed):
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL)
    rng.shuffle(values)
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    held1 = [pairs[i] for i in idx[:len(pairs) // 4]]
    train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
    def cls1(x, y): return int((values[x] + values[y]) % N_VAL)
    def cls2(p, q): return int((cls1(*p) + 2 * cls1(*q)) % N_VAL)
    life1 = []
    for _ in range(LIFE1):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c = cls1(x, y)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life1.append((int(x), int(y), c))
    life2, lived2 = [], set()
    for _ in range(LIFE2):
        p = train_pairs[rng.integers(len(train_pairs))]
        q = train_pairs[rng.integers(len(train_pairs))]
        c = cls2(p, q)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life2.append((tuple(map(int, p)), tuple(map(int, q)), c))
        lived2.add((p, q))
    held2 = []
    while len(held2) < HELD2:
        p = pairs[rng.integers(len(pairs))]
        q = pairs[rng.integers(len(pairs))]
        if (p, q) not in lived2:
            held2.append((p, q))
    quads = np.array([[p[0], p[1], q[0], q[1]] for p, q in held2])
    truth = np.array([cls2(p, q) for p, q in held2])
    a_true = np.array([cls1(*p) for p, q in held2])
    b_true = np.array([cls1(*q) for p, q in held2])
    truth_swap = np.array([cls2(q, p) for p, q in held2])
    quads_swap = quads[:, [2, 3, 0, 1]]

    code_of, n_codes, ct, lt, g1, g2 = elaborate(life1, life2)
    blk = build_blocks(code_of, n_codes, ct, lt)
    def acc(pred, t=truth): return float(np.mean(pred == t))

    arms = {}
    out = forward(blk, quads)
    pred = np.argmax(out["logits"], axis=1)
    arms["dos_bloques"] = acc(pred)
    # desnuda C, tabla A, plano B (ayer)
    def red(p): return int(ct[code_of[p[0]], code_of[p[1]]])
    arms["C_escalera_desnuda"] = acc(np.array(
        [lt[red(p), red(q)] for p, q in held2]))
    tabA_counts = defaultdict(Counter)
    for p, q, c in life2: tabA_counts[(p, q)][c] += 1
    tabA = {k: majority(v) for k, v in tabA_counts.items()}
    arms["A_tabla"] = acc(np.array([tabA.get((p, q), g2) for p, q in held2]))
    flat_counts = defaultdict(Counter)
    for p, q, c in life2:
        flat_counts[(code_of[p[0]], code_of[p[1]],
                     code_of[q[0]], code_of[q[1]])][c] += 1
    flat = {k: majority(v) for k, v in flat_counts.items()}
    arms["B_plano"] = acc(np.array([
        flat.get((code_of[p[0]], code_of[p[1]],
                  code_of[q[0]], code_of[q[1]]), g2) for p, q in held2]))
    arms["constante"] = acc(np.full(len(held2), g2))
    arms["pieza_apagada"] = arms["A_tabla"]
    # revuelto
    rng_sh = np.random.default_rng(10000 + seed)
    def shuffled(life):
        cs = [c for *_, c in life]; rng_sh.shuffle(cs)
        return [(*life[i][:-1], cs[i]) for i in range(len(life))]
    co_s, nc_s, ct_s, lt_s, _, _ = elaborate(shuffled(life1), shuffled(life2))
    arms["revuelto"] = acc(np.argmax(
        forward(build_blocks(co_s, nc_s, ct_s, lt_s), quads)["logits"], axis=1))
    # aleatorio misma forma
    rng_r = np.random.default_rng(20000 + seed)
    arms["pesos_aleatorios"] = acc(np.argmax(forward(build_blocks(
        rng_r.integers(0, n_codes, N_SYM), n_codes,
        rng_r.integers(0, N_VAL, (n_codes, n_codes)),
        rng_r.integers(0, N_VAL, (N_VAL, N_VAL))), quads)["logits"], axis=1))
    # orden
    pred_swap = np.argmax(forward(blk, quads_swap)["logits"], axis=1)
    arms["orden_swap_verdad_original"] = acc(pred_swap, truth)
    arms["orden_swap_verdad_swap"] = acc(pred_swap, truth_swap)
    for ab in ["atencion_uniforme", "sin_marcadores", "sin_bloque1",
               "sin_bloque2", "sin_mlp1", "sin_mlp2", "sin_atencion1",
               "sin_atencion2", "sin_codigo_embedding", "sin_rope", "sin_rms"]:
        arms[ab] = acc(np.argmax(forward(blk, quads, ablate=ab)["logits"], axis=1))

    # sondas
    attn1, attn2 = out["attn1"], out["attn2"]
    class1_y = np.argmax(out["res1"][:, 1, CLASS1:CLASS1 + N_VAL], axis=1)
    class1_w = np.argmax(out["res1"][:, 3, CLASS1:CLASS1 + N_VAL], axis=1)
    a2_dec = np.argmax(out["residual"][:, 4, A2:A2 + N_VAL], axis=1)
    b2_dec = np.argmax(out["residual"][:, 4, B2:B2 + N_VAL], axis=1)
    hid1_y = np.argmax(out["hidden1"][:, 1], axis=1)
    hid1_w = np.argmax(out["hidden1"][:, 3], axis=1)
    hid2_q = np.argmax(out["hidden2"][:, 4], axis=1)
    sorted_logits = np.sort(out["logits"], axis=1)
    meta = dict(
        n_codes=n_codes,
        atencion1_y_cab1=float(np.mean(attn1[0, :, 1, 0])),
        atencion1_y_cab2=float(np.mean(attn1[1, :, 1, 1])),
        atencion1_w_cab1=float(np.mean(attn1[0, :, 3, 2])),
        atencion1_w_cab2=float(np.mean(attn1[1, :, 3, 3])),
        class1_y_decodifica=float(np.mean(class1_y == a_true)),
        class1_w_decodifica=float(np.mean(class1_w == b_true)),
        mlp1_dominante_y=float(np.mean(
            hid1_y == code_of[quads[:, 0]] * n_codes + code_of[quads[:, 1]])),
        mlp1_dominante_w=float(np.mean(
            hid1_w == code_of[quads[:, 2]] * n_codes + code_of[quads[:, 3]])),
        atencion2_cab1_a_y=float(np.mean(attn2[0, :, 4, 1])),
        atencion2_cab2_a_w=float(np.mean(attn2[1, :, 4, 3])),
        a2_decodifica=float(np.mean(a2_dec == a_true)),
        b2_decodifica=float(np.mean(b2_dec == b_true)),
        mlp2_dominante=float(np.mean(hid2_q == a_true * N_VAL + b_true)),
        margen_logits=float(np.mean(sorted_logits[:, -1] - sorted_logits[:, -2])),
        prob_sampler_correcta=float(np.mean(
            out["probs"][np.arange(len(held2)), truth])),
        entropia_sampler=float(np.mean(
            -np.sum(out["probs"] * np.log(out["probs"] + 1e-12), axis=1))),
        bytes_materializados=materialized_bytes(blk))
    bytes_C = (HEADER + math.ceil(N_SYM * 4 / 8)
               + math.ceil(n_codes * n_codes * 4 / 8)
               + math.ceil(N_VAL * N_VAL * 4 / 8))
    meta["bytes_C_desnuda"] = bytes_C
    meta["bytes_dos_bloques"] = bytes_C + FORM_BYTES
    trace = None
    if seed == 0:
        o1 = forward(blk, quads[:1])
        trace = dict(
            cuadrupla=[int(v) for v in quads[0]],
            a_verdadera=int(a_true[0]), b_verdadera=int(b_true[0]),
            clase_verdadera=int(truth[0]), prediccion=int(pred[0]),
            codigos=[int(code_of[s]) for s in quads[0]], n_codigos=n_codes,
            atencion1_y=[float(attn1[0, 0, 1, 0]), float(attn1[1, 0, 1, 1])],
            atencion1_w=[float(attn1[0, 0, 3, 2]), float(attn1[1, 0, 3, 3])],
            class1_y=int(class1_y[0]), class1_w=int(class1_w[0]),
            atencion2=[float(attn2[0, 0, 4, 1]), float(attn2[1, 0, 4, 3])],
            a2=int(a2_dec[0]), b2=int(b2_dec[0]),
            mlp2_unidad=[int(hid2_q[0] // N_VAL), int(hid2_q[0] % N_VAL)],
            prob_sampler_correcta=float(out["probs"][0, truth[0]]))
    return arms, meta, trace

def main():
    t0 = time.time()
    per_seed = [run_seed(s) for s in range(SEEDS)]
    agg = {}
    for name in per_seed[0][0]:
        accs = [r[0][name] for r in per_seed]
        agg[name] = {"accuracy_mean": float(np.mean(accs)),
                     "accuracy_min": float(np.min(accs)),
                     "meals_per100": float(100 * np.mean(accs)),
                     "pains_per100": float(100 * (1 - np.mean(accs)))}
    meta = {k: float(np.mean([r[1][k] for r in per_seed]))
            for k in per_seed[0][1]}
    piece_off = all(r[0]["pieza_apagada"] == r[0]["A_tabla"] for r in per_seed)
    db, C = agg["dos_bloques"]["accuracy_mean"], agg["C_escalera_desnuda"]["accuracy_mean"]
    gate = {
        "1_dos_bloques>=0.90": db >= 0.90,
        "2_a_1pto_C_y_+30_A_B": (abs(db - C) <= 0.01
            and db - agg["A_tabla"]["accuracy_mean"] >= 0.30
            and db - agg["B_plano"]["accuracy_mean"] >= 0.30),
        "3_bytes": (meta["bytes_dos_bloques"] <= 4096
            and meta["bytes_dos_bloques"] <= 1.25 * meta["bytes_C_desnuda"]
            and agg["dos_bloques"]["pains_per100"] <= 10
            and meta["bytes_materializados"] <= 4096),
        "4_sondas": (meta["class1_y_decodifica"] >= 0.90
            and meta["class1_w_decodifica"] >= 0.90
            and meta["atencion2_cab1_a_y"] >= 0.80
            and meta["atencion2_cab2_a_w"] >= 0.80
            and meta["a2_decodifica"] >= 0.90
            and meta["b2_decodifica"] >= 0.90
            and meta["mlp2_dominante"] >= 0.90),
        "5_orden_carga": (agg["orden_swap_verdad_original"]["accuracy_mean"] <= 0.25
            and agg["orden_swap_verdad_swap"]["accuracy_mean"] >= 0.90
            and agg["atencion_uniforme"]["accuracy_mean"] <= 0.25),
        "6_controles_y_ablaciones": (
            agg["constante"]["accuracy_mean"] <= 0.25
            and agg["revuelto"]["accuracy_mean"] <= 0.25
            and agg["pesos_aleatorios"]["accuracy_mean"] <= 0.25
            and piece_off
            and all(agg[ab]["accuracy_mean"] <= 0.25 for ab in
                    ["sin_bloque1", "sin_bloque2", "sin_mlp1", "sin_mlp2",
                     "sin_codigo_embedding"])),
    }
    if all(gate.values()):
        verdict = "POSITIVO"
    elif db >= 0.70 and db - agg["A_tabla"]["accuracy_mean"] >= 0.20:
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "arms": agg, "meta_mean": meta, "gate": gate,
               "verdict": verdict, "cpu_seconds": time.time() - t0,
               "per_seed_dos_bloques": [r[0]["dos_bloques"] for r in per_seed],
               "trace_seed0": per_seed[0][2]}
    print(json.dumps(results, indent=2, ensure_ascii=False))
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
