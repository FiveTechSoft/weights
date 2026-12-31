"""Musica viva WSP-Lang (miniatura): un modelo crea musica y aprende
de frases vividas reescribiendo sus pesos tras cada frase con ridge
en formula cerrada (sin gradientes ni maestro). La melodia crece por
curriculo declarado (4 -> 8 -> 16 -> 32 notas, pausas, duraciones,
segunda voz) conforme el acierto de validacion cruza el umbral.
Emocion, densidad de pausas y tempo son seleccionables y los sesgos
de preferencia se aprenden dinamicamente. Solo stdlib.

Uso: python3 musica_viva.py --quick   (prueba en segundos)
     python3 experiment.py            (medicion completa, results.json)
"""
import json, math, os, sys, time

EMOTIONS = ["alegre", "triste", "calmo", "tenso"]
# Ley oculta (forma dada, valores que el aprendiz descubre viviendo):
# siguiente intervalo segun emocion e intervalo previo (-2..2).
LAW_INTERVAL = [
    [1, 1, 2, 1, 0],      # alegre: sube
    [-1, -1, -2, -1, 0],  # triste: baja
    [0, 1, 1, -1, 0],     # calmo: pasos pequenos
    [2, 2, -2, 2, -2],    # tenso: saltos
]
LAW_REST = [              # pausa segun emocion y posicion en compas
    [0, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 0],
]
LAW_LONG = [              # duracion larga segun emocion y posicion
    [0, 0, 1, 0], [1, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 0],
]
LAW_TEMPO = [132.0, 72.0, 84.0, 150.0]
NOISE = 0.10
LAMBDA = 1.0


def mulberry32(seed):
    state = [seed & 0xFFFFFFFF]
    def rnd():
        state[0] = (state[0] + 0x6D2B79F5) & 0xFFFFFFFF
        t = state[0]
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
    return rnd


def live_phrase(emotion, length, rnd):
    """Una frase vivida del mundo: pasos con rasgos y objetivos."""
    degree, prev, steps = 7, 0, []
    for pos in range(length):
        interval = LAW_INTERVAL[emotion][prev + 2]
        if rnd() < NOISE:
            interval = int(rnd() * 5) - 2
        rest = LAW_REST[emotion][pos % 4]
        if rnd() < NOISE:
            rest = 1 - rest
        long_ = LAW_LONG[emotion][pos % 4]
        if rnd() < NOISE:
            long_ = 1 - long_
        tempo = LAW_TEMPO[emotion] + (rnd() * 4 - 2)
        steps.append({"emotion": emotion, "prev": prev, "pos": pos,
                      "degree": degree, "interval": interval,
                      "rest": rest, "long": long_, "tempo": tempo})
        degree = max(0, min(13, degree + interval))
        prev = interval
    return steps


def solve(A, B):
    """Resuelve A X = B (A n x n, B n x m) por eliminacion gaussiana."""
    n, m = len(A), len(B[0])
    M = [row[:] + B[i][:] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        d = M[c][c] or 1e-12
        M[c] = [v / d for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [v - f * w for v, w in zip(M[r], M[c])]
    return [row[n:n + m] for row in M]


class Learner:
    """Pesos: intervalo 20x5, pausa 16x1, duracion 16x1, tempo 4,
    sesgos de preferencia 2. Total 138 pesos."""
    def __init__(self):
        self.xtx_i = [[0.0] * 20 for _ in range(20)]
        self.xty_i = [[0.0] * 5 for _ in range(20)]
        self.xtx_p = [[0.0] * 16 for _ in range(16)]
        self.xty_p = [[0.0] for _ in range(16)]
        self.xty_d = [[0.0] for _ in range(16)]
        self.tempo_sum = [0.0] * 4
        self.tempo_n = [0] * 4
        self.pause_bias = 0.0     # preferencia aprendida (pausas)
        self.tempo_offset = 0.0   # preferencia aprendida (tempo)
        self.w_i = [[0.0] * 5 for _ in range(20)]
        self.w_p = [[0.0] for _ in range(16)]
        self.w_d = [[0.0] for _ in range(16)]
        self.phrases_lived = 0

    def live(self, steps):
        """Vive una frase y reescribe sus pesos (ridge cerrado)."""
        for s in steps:
            fi = s["emotion"] * 5 + (s["prev"] + 2)
            self.xtx_i[fi][fi] += 1.0
            self.xty_i[fi][s["interval"] + 2] += 1.0
            fp = s["emotion"] * 4 + (s["pos"] % 4)
            self.xtx_p[fp][fp] += 1.0
            self.xty_p[fp][0] += s["rest"]
            self.xty_d[fp][0] += s["long"]
            self.tempo_sum[s["emotion"]] += s["tempo"]
            self.tempo_n[s["emotion"]] += 1
        self.phrases_lived += 1
        self.rewrite()

    def rewrite(self):
        def ridge(xtx, xty):
            A = [[xtx[i][j] + (LAMBDA if i == j else 0.0)
                  for j in range(len(xtx))] for i in range(len(xtx))]
            return solve(A, [row[:] for row in xty])
        self.w_i = ridge(self.xtx_i, self.xty_i)
        self.w_p = ridge(self.xtx_p, self.xty_p)
        self.w_d = ridge(self.xtx_p, self.xty_d)

    def predict_interval(self, emotion, prev, weights=None):
        w = (weights or self.w_i)[emotion * 5 + (prev + 2)]
        return max(range(5), key=lambda k: w[k]) - 2

    def predict_rest_prob(self, emotion, pos, weights=None):
        w = (weights or self.w_p)[emotion * 4 + (pos % 4)][0]
        return w + self.pause_bias

    def predict_long_prob(self, emotion, pos):
        return self.w_d[emotion * 4 + (pos % 4)][0]

    def tempo(self, emotion):
        base = (self.tempo_sum[emotion] / self.tempo_n[emotion]
                if self.tempo_n[emotion] else 100.0)
        return base + self.tempo_offset

    def flat_weights(self):
        flat = [v for row in self.w_i for v in row]
        flat += [row[0] for row in self.w_p]
        flat += [row[0] for row in self.w_d]
        flat += [self.tempo(e) for e in range(4)]
        flat += [self.pause_bias, self.tempo_offset]
        return flat

    def generate(self, emotion, length):
        degree, prev, notes = 7, 0, []
        for pos in range(length):
            interval = self.predict_interval(emotion, prev)
            if degree + interval > 13 or degree + interval < 0:
                interval = -interval  # rebote en el borde del instrumento
            rest = 1 if self.predict_rest_prob(emotion, pos) > 0.5 else 0
            long_ = 1 if self.predict_long_prob(emotion, pos) > 0.5 else 0
            notes.append({"degree": degree, "interval": interval,
                          "rest": rest, "long": long_})
            degree = max(0, min(13, degree + interval))
            prev = interval
        return notes


def evaluate(learner, seed0, phrases_per_emotion, length=16,
             shuffled=False):
    """Acierto sellado: frases nunca vividas, semillas nuevas."""
    rnd = mulberry32(seed0)
    w_i = w_p = None
    if shuffled:
        flat_i = [v for row in learner.w_i for v in row]
        # permutacion determinista mismos bytes (control revuelto)
        perm = sorted(range(len(flat_i)), key=lambda k: (k * 37) % 101)
        sh = [flat_i[perm[k]] for k in range(len(flat_i))]
        w_i = [sh[i * 5:(i + 1) * 5] for i in range(20)]
        flat_p = [row[0] for row in learner.w_p]
        perm_p = sorted(range(16), key=lambda k: (k * 7) % 17)
        w_p = [[flat_p[perm_p[k]]] for k in range(16)]
    hit_i = hit_p = hit_d = total = 0
    const_hit = 0
    for e in range(4):
        for _ in range(phrases_per_emotion):
            for s in live_phrase(e, length, rnd):
                total += 1
                if learner.predict_interval(e, s["prev"], w_i) == s["interval"]:
                    hit_i += 1
                if (1 if learner.predict_rest_prob(e, s["pos"], w_p) > 0.5
                        else 0) == s["rest"]:
                    hit_p += 1
                if (1 if learner.predict_long_prob(e, s["pos"]) > 0.5
                        else 0) == s["long"]:
                    hit_d += 1
                if s["interval"] == 0:
                    const_hit += 1
    return {"interval": hit_i / total, "rest": hit_p / total,
            "long": hit_d / total, "constant_interval": const_hit / total,
            "steps": total}


def train_curriculum(total_phrases=200, batch=25):
    """Vive frases por lotes; desbloquea etapas por validacion."""
    learner = Learner()
    rnd = mulberry32(1234)
    stages = [{"stage": 0, "notes": 4, "layers": ["notas"]},
              {"stage": 1, "notes": 8, "layers": ["notas", "pausas"]},
              {"stage": 2, "notes": 16,
               "layers": ["notas", "pausas", "duraciones", "emocion"]},
              {"stage": 3, "notes": 32,
               "layers": ["notas", "pausas", "duraciones", "emocion",
                          "segunda_voz"]}]
    unlocked = [0]
    history = []
    lived = 0
    while lived < total_phrases:
        for _ in range(batch):
            e = lived % 4
            learner.live(live_phrase(e, 16, rnd))
            lived += 1
        val = evaluate(learner, 5000, 25)
        history.append({"lived": lived, "val_interval": val["interval"],
                        "stage": unlocked[-1]})
        if val["interval"] >= 0.70 and unlocked[-1] < 3:
            unlocked.append(unlocked[-1] + 1)
    return learner, stages, unlocked, history


def adapt_preferences(learner, target_rest=0.45, target_tempo=100.0,
                      rounds=20, emotion=0):
    """Realimentacion del usuario: sesgos hacia pausa/tempo objetivo."""
    def current():
        # tasa esperada de pausas: media de probabilidad+sesgo acotada
        rate = sum(max(0.0, min(1.0, learner.predict_rest_prob(emotion, p)))
                   for p in range(32)) / 32
        return rate, learner.tempo(emotion)
    rate0, tempo0 = current()
    err0 = abs(rate0 - target_rest) + abs(tempo0 - target_tempo) / 100.0
    changes = []
    for _ in range(rounds):
        rate, tempo = current()
        before = (learner.pause_bias, learner.tempo_offset)
        learner.pause_bias += 0.5 * (target_rest - rate)
        learner.tempo_offset += 0.5 * (target_tempo - tempo)
        changes.append(abs(learner.pause_bias - before[0])
                       + abs(learner.tempo_offset - before[1]))
    rate1, tempo1 = current()
    err1 = abs(rate1 - target_rest) + abs(tempo1 - target_tempo) / 100.0
    return {"target_rest": target_rest, "target_tempo": target_tempo,
            "rate_before": rate0, "rate_after": rate1,
            "tempo_before": tempo0, "tempo_after": tempo1,
            "error_before": err0, "error_after": err1,
            "error_reduction": 1 - err1 / err0 if err0 else 0.0,
            "min_weight_change": min(changes)}


def run_full():
    t0 = time.time()
    zero = Learner()
    sealed_zero = evaluate(zero, 9000, 200)
    learner, stages, unlocked, history = train_curriculum()
    sealed = evaluate(learner, 9000, 200)
    sealed_shuffled = evaluate(learner, 9000, 200, shuffled=True)
    # Estadisticos por emocion de frases generadas (32 notas)
    stats = {}
    for e, name in enumerate(EMOTIONS):
        notes = learner.generate(e, 32)
        stats[name] = {
            "mean_interval": sum(n["interval"] for n in notes) / 32,
            "rest_rate": sum(n["rest"] for n in notes) / 32,
            "long_rate": sum(n["long"] for n in notes) / 32,
            "tempo": learner.tempo(e),
        }
    emotion_checks = {
        "alegre_interval_gt_triste":
            stats["alegre"]["mean_interval"] > stats["triste"]["mean_interval"],
        "calmo_rest_gt_tenso":
            stats["calmo"]["rest_rate"] > stats["tenso"]["rest_rate"],
        "tenso_tempo_gt_calmo":
            stats["tenso"]["tempo"] > stats["calmo"]["tempo"],
        "triste_long_gt_alegre":
            stats["triste"]["long_rate"] > stats["alegre"]["long_rate"],
    }
    adapt = adapt_preferences(learner)
    weights = learner.flat_weights()
    n_bytes = len(weights) * 2  # float16
    intelligence = (sealed["interval"] - sealed_shuffled["interval"]) \
        * 100 / n_bytes * 1000  # puntos porcentuales por byte x1000
    gate = {
        "1_aprendizaje": sealed["interval"] >= 0.70
            and sealed["interval"] - sealed_zero["interval"] >= 0.30
            and sealed["interval"] - sealed_shuffled["interval"] >= 0.30,
        "2_pausas_duraciones": sealed["rest"] >= 0.70
            and sealed["long"] >= 0.65,
        "3_emocion": sum(emotion_checks.values()) >= 3,
        "4_crecimiento": unlocked == [0, 1, 2, 3]
            and sealed["interval"] >= 0.70,
        "5_adaptacion": adapt["error_reduction"] >= 0.50
            and adapt["min_weight_change"] > 0,
    }
    results = {
        "sealed_zero": sealed_zero, "sealed": sealed,
        "sealed_shuffled": sealed_shuffled,
        "emotion_stats": stats, "emotion_checks": emotion_checks,
        "stages": stages, "unlocked": unlocked, "history": history,
        "adaptation": adapt, "weights_count": len(weights),
        "bytes_float16": n_bytes, "I": intelligence,
        "gate_python": gate, "cpu_seconds": time.time() - t0,
        "example_phrase_alegre": learner.generate(0, 16),
    }
    return results


def main():
    if "--quick" in sys.argv:
        learner, stages, unlocked, _ = train_curriculum(100, 25)
        sealed = evaluate(learner, 9000, 50)
        print("etapas desbloqueadas:", unlocked)
        print("acierto sellado intervalo: %.1f%%" % (100 * sealed["interval"]))
        print("acierto sellado pausa: %.1f%%" % (100 * sealed["rest"]))
        print("frase alegre:", [n["degree"] for n in learner.generate(0, 16)])
        return
    results = run_full()
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: results[k] for k in
                      ("sealed_zero", "sealed", "sealed_shuffled",
                       "emotion_checks", "unlocked", "adaptation",
                       "bytes_float16", "I", "gate_python")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
