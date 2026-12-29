import json, os, time
import numpy as np
from experiment import RELATIONS, DIM, MODEL, load_embeddings, extract, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    t0 = time.time()
    words = sorted({w for pairs in RELATIONS.values() for pair in pairs for w in pair})
    vecs, ntok, shape = load_embeddings(words)
    code, rel_vec = extract(vecs, words)
    real = evaluate(code, rel_vec)
    # control corregido: permutar asignacion palabra->codigo, mismos bytes
    rng = np.random.default_rng(0)
    perm = list(rng.permutation(words))
    shuffled_code = {w: code[perm[i]] for i, w in enumerate(words)}
    revuelto = evaluate(shuffled_code, rel_vec)
    revuelto_relaciones = evaluate(code, rel_vec, shuffle=True)
    code2, rel_vec2 = extract(vecs, words)
    piece_off = (evaluate(code2, rel_vec2)["acc"] == real["acc"] and
                 all(np.array_equal(code[w], code2[w]) for w in words))
    rng_r = np.random.default_rng(0)
    std = float(np.std(np.stack([vecs[w] for w in words])))
    rvecs = {w: rng_r.normal(0, std, size=shape[1]) for w in words}
    rcode, rrel = extract(rvecs, words)
    random_arm = evaluate(rcode, rrel)
    nbytes = len(words) * DIM + len(RELATIONS) * DIM
    model_bytes = os.path.getsize(os.path.join(MODEL, "model.safetensors"))
    scope = len(words) * len(RELATIONS)
    res = {
        "model_local": "Qwen2.5-0.5B (no hay Qwen4 en esta maquina)",
        "vocab_words": len(words), "dim": DIM, "artefact_bytes": nbytes,
        "real": real, "revuelto_codigos_acc": revuelto["acc"],
        "revuelto_relaciones_acc_secundario": revuelto_relaciones["acc"],
        "constant_acc": real["constant_acc"],
        "random_weights_acc": random_arm["acc"],
        "piece_off_exact": bool(piece_off),
        "I_artefact": (real["acc"] - revuelto["acc"]) / nbytes * 1000,
        "scope_combinations": scope, "scope_per_byte": scope / nbytes,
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
    json.dump(res, open(os.path.join(HERE, "results-correccion.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
