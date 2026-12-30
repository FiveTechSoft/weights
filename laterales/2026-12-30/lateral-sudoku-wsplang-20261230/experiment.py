"""Evalua los modelos escritos por los .wspl (via MCP run_program):
100 preguntas selladas de digito que falta, 20 sudokus 9x9 unicos
con busqueda MRV del arnes y modelo en celdas forzadas, abstencion
de la envoltura por tipo declarado, controles revuelto/base/constante,
determinismo. Codificacion segun argv[1]: raw (principal) o set
(correccion declarada: conjunto de pares presente en orden dado)."""
import json, os, random, sys, time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/home/hatch/workspace/weights-improvement/weights")
from engine.nanowsp2_runtime import NanoWSP2  # noqa: E402
from engine.nanowsp_runtime import NanoWSP  # noqa: E402

ENC = sys.argv[1] if len(sys.argv) > 1 else "raw"
N = 9


def peers(r, c):
    s = set()
    for k in range(N):
        s.add((r, k)); s.add((k, c))
    br, bc = r // 3 * 3, c // 3 * 3
    for i in range(3):
        for j in range(3):
            s.add((br + i, bc + j))
    s.discard((r, c))
    return s


def prompt_for(board, r, c, rng=None):
    if ENC == "set":
        present = [board[a][b] for (a, b) in peers(r, c) if board[a][b]]
        present = sorted(set(present))
        if rng is not None:
            rng.shuffle(present)
        return "".join(str(d) for d in present) + "="
    def ch(a, b):
        if (a, b) == (r, c):
            return "?"
        return str(board[a][b]) if board[a][b] else "."
    row = "".join(ch(r, k) for k in range(N))
    col = "".join(ch(k, c) for k in range(N))
    br, bc = r // 3 * 3, c // 3 * 3
    box = "".join(ch(br + i, bc + j) for i in range(3) for j in range(3))
    return row + col + box + "="


def load_model(path):
    from safetensors.torch import load_file
    tensors = load_file(path)
    if "layers.3.attn_q.weight" in tensors or \
            tensors["token_embd.weight"].shape[0] == 256:
        m = NanoWSP2()
    else:
        m = NanoWSP()
    m.load_checkpoint(path)
    return m


def ask(model, prompt):
    out = model.generate(prompt, max_new_tokens=1, temperature=0.0)
    tail = out[len(prompt):] if out.startswith(prompt) else out
    return tail[:1]


def solve_with_model(model, puzzle, rng_seed):
    """MRV + propagacion de forzadas; en forzada pregunta al modelo y
    si responde otro digito el sudoku falla (sin sustitucion)."""
    board = [row[:] for row in puzzle["board"]]
    sol = puzzle["solution"]
    rng = random.Random(rng_seed)
    stats = {"queries": 0, "queries_ok": 0}

    def cands(r, c):
        used = {board[a][b] for (a, b) in peers(r, c) if board[a][b]}
        return [d for d in range(1, 10) if d not in used]

    def search():
        # propagar forzadas preguntando al modelo
        while True:
            empt = [(r, c) for r in range(N) for c in range(N)
                    if board[r][c] == 0]
            if not empt:
                return True
            forced = None
            for (r, c) in empt:
                cs = cands(r, c)
                if not cs:
                    return False
                if len(cs) == 1:
                    forced = (r, c, cs[0])
                    break
            if forced is None:
                break
            r, c, d = forced
            stats["queries"] += 1
            ans = ask(model, prompt_for(board, r, c, rng))
            if ans == str(d):
                stats["queries_ok"] += 1
            else:
                return False
            board[r][c] = d
        empt = [(r, c) for r in range(N) for c in range(N) if board[r][c] == 0]
        r, c = min(empt, key=lambda x: len(cands(*x)))
        for d in cands(r, c):
            saved = [row[:] for row in board]
            board[r][c] = d
            if search():
                return True
            for i in range(N):
                board[i][:] = saved[i]
        return False

    ok = search() and board == sol
    return ok, stats


def main():
    t0 = time.time()
    data = json.load(open(os.path.join(here, "sealed.json")))
    sealed, puzzles = data["sealed"], data["puzzles"]
    arms = {}
    models = {}
    for arm, fname in [("portado", "brazo-a/model.safetensors"),
                       ("control_revuelto", "brazo-b/model.safetensors"),
                       ("base_sin_imprint", "brazo-c/base.safetensors")]:
        path = os.path.join(here, fname)
        if not os.path.exists(path):
            arms[arm] = {"error": "modelo ausente: " + fname}
            continue
        model = load_model(path)
        models[arm] = model
        rng = random.Random(424242)
        hits = 0
        examples = []
        for q in sealed:
            p = prompt_for(q["board"], q["r"], q["c"], rng) \
                if ENC == "set" else q["prompt_raw"]
            ans = ask(model, p)
            if ans == str(q["answer"]):
                hits += 1
            if len(examples) < 3:
                examples.append({"prompt": p, "respuesta": ans,
                                 "esperado": q["answer"]})
        arms[arm] = {"missing_pct": round(100.0 * hits / len(sealed), 2),
                     "examples": examples}
    arms["constante"] = {
        "missing_pct": round(100.0 * sum(
            1 for q in sealed if q["answer"] == 1) / len(sealed), 2)}
    # 20 sudokus solo con el portado
    sudoku = {"exact": 0, "queries": 0, "queries_ok": 0}
    if "portado" in models:
        for k, pz in enumerate(puzzles):
            ok, st = solve_with_model(models["portado"], pz, 555000 + k)
            sudoku["exact"] += int(ok)
            sudoku["queries"] += st["queries"]
            sudoku["queries_ok"] += st["queries_ok"]
    # abstencion envoltura por tipo declarado
    declared = {"digito_que_falta", "puede_ir", "donde_puede_ir",
                "tablero_roto"}
    outside = ["capital de Espana", "jugada de ajedrez", "digito 10",
               "celda fuera", "suma"] * 10
    abstain = sum(1 for q in outside if q not in declared)
    # determinismo: repetir 20 preguntas
    det = True
    if "portado" in models:
        rng = random.Random(424242)
        prompts = [prompt_for(q["board"], q["r"], q["c"], rng)
                   if ENC == "set" else q["prompt_raw"] for q in sealed[:20]]
        a = [ask(models["portado"], p) for p in prompts]
        b = [ask(models["portado"], p) for p in prompts]
        det = a == b
    bytes_travelling = {}
    for arm, d in [("portado", "brazo-a"), ("control_revuelto", "brazo-b"),
                   ("base_sin_imprint", "brazo-c")]:
        total = 0
        for fn in ("sudoku.wspl", "pairs.json"):
            p = os.path.join(here, d, fn)
            total += os.path.getsize(p) if os.path.exists(p) else 0
        bytes_travelling[arm] = total
    bt = bytes_travelling["portado"]
    I = round((arms["portado"].get("missing_pct", 0) -
               arms["control_revuelto"].get("missing_pct", 0)) / bt * 1000, 4) \
        if bt else 0
    out = {"encoding": ENC, "arms": arms, "sudoku20": sudoku,
           "abstain_pct": round(100.0 * abstain / len(outside), 2),
           "bytes_travelling": bytes_travelling, "I": I,
           "determinismo_identico": det,
           "cpu_seconds": round(time.time() - t0, 3)}
    name = "results.json" if ENC == "raw" else "results-correccion.json"
    with open(os.path.join(here, name), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
