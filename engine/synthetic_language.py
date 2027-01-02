"""Stage 6: the synthetic learner on real language.

Word symbols are discovered from lived real sentences (PPMI + SVD,
closed form, int8 codes), linguistic relation rules are induced as
ridge maps in the discovered code space, two rules compose softly
through code vectors without decoding the intermediate word, and a
relation memory keeps one slot per rule so learning a second rule
leaves the first byte-identical. Words never lived have no code and
are rejected (abstention). No dictionary of meanings, no rule given,
no donor weights, no backpropagation. The surface morphology pattern
(+s/+es, -o->-a) is designer-given and declared; which pairs exist
in the lived vocabulary and what law they follow in code space is
discovered, not given.
"""
import collections
import hashlib

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds


def split_sentences(sentences):
    """Deterministic lived/sealed split by hash, 85/15."""
    lived, sealed = [], []
    for s in sentences:
        h = int(hashlib.sha256(" ".join(s).encode()).hexdigest()[:8], 16)
        (sealed if h % 100 < 15 else lived).append(s)
    return lived, sealed


class WordCodes:
    """Discovered word symbols: int8 codes, dim bytes per word."""

    def __init__(self, vocab, codes_int8, scale, freq):
        self.vocab = vocab
        self.idx = {w: i for i, w in enumerate(vocab)}
        self.codes_int8 = codes_int8
        self.scale = scale
        self.freq = freq
        self.codes = codes_int8.astype(np.float64) * scale
        norms = np.linalg.norm(self.codes, axis=1, keepdims=True) + 1e-12
        self.unit = self.codes / norms

    @property
    def dim(self):
        return self.codes.shape[1]

    def __contains__(self, word):
        return word in self.idx

    def code(self, word):
        """Code vector, or None for a word never lived (abstention)."""
        i = self.idx.get(word)
        return None if i is None else self.codes[i]

    def neighbours(self, word, k=6):
        i = self.idx[word]
        sims = self.unit @ self.unit[i]
        order = np.argsort(-sims)
        return [self.vocab[j] for j in order if j != i][:k]

    def model_bytes(self):
        return int(self.codes_int8.nbytes)


def build_codes(lived, vocab_n=4000, dim=16, window=4):
    """Discover codes from lived sentences only. Returns (WordCodes,
    cooccurrence_table_bytes)."""
    freq = collections.Counter(w for s in lived for w in s)
    vocab = [w for w, _ in freq.most_common(vocab_n)]
    idx = {w: i for i, w in enumerate(vocab)}
    v = len(vocab)
    co = np.zeros((v, v), dtype=np.float64)
    for s in lived:
        ids = [idx[w] for w in s if w in idx]
        for a in range(len(ids)):
            for b in range(max(0, a - window), min(len(ids), a + window + 1)):
                if a != b:
                    co[ids[a], ids[b]] += 1.0 / abs(a - b)
    total = co.sum()
    pa = co.sum(1, keepdims=True) / total
    pb = co.sum(0, keepdims=True) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        ppmi = np.maximum(0.0, np.log((co / total) / (pa @ pb + 1e-12) + 1e-12))
    ppmi[co == 0] = 0.0
    u, svals, _ = svds(sparse.csr_matrix(ppmi), k=dim, random_state=0)
    order = np.argsort(-svals)
    u, svals = u[:, order], svals[order]
    codes = u * np.sqrt(svals)
    scale = float(np.abs(codes).max() / 127.0)
    codes_int8 = np.round(codes / scale).astype(np.int8)
    table_bytes = int(np.count_nonzero(co)) * 8  # stored as float64 pairs
    return WordCodes(vocab, codes_int8, scale, freq), table_bytes


def build_form_codes(vocab, dim=32, n=2):
    """Discovered spelling codes: character n-grams of lived words
    (IDF-weighted, SVD, closed form). The form channel carries stem
    identity, which semantic codes alone do not: finer semantic
    codes left exact generation at ~1 % (probe, 2027-01-02)."""
    grams_per_word = []
    df = collections.Counter()
    for w in vocab:
        s = "^" + w + "$"
        grams = [s[i:i + n] for i in range(len(s) - n + 1)]
        grams_per_word.append(grams)
        df.update(set(grams))
    gram_vocab = [g for g, c in df.items() if c >= 2]
    gi = {g: i for i, g in enumerate(gram_vocab)}
    data, rows, cols = [], [], []
    for i, grams in enumerate(grams_per_word):
        for g, cnt in collections.Counter(grams).items():
            if g in gi:
                data.append(cnt)
                rows.append(i)
                cols.append(gi[g])
    mat = sparse.csr_matrix(
        (data, (rows, cols)), shape=(len(vocab), len(gram_vocab)),
        dtype=np.float64)
    doc_freq = np.asarray((mat > 0).sum(axis=0)).ravel()
    idf = np.log((len(vocab) + 1) / (doc_freq + 1)) + 1.0
    mat = mat.multiply(idf)
    u, svals, _ = svds(mat.asfptype(), k=dim, random_state=0)
    order = np.argsort(-svals)
    return u[:, order] * np.sqrt(svals[order])


def build_joint_codes(lived, vocab_n=4000, sem_dim=32, form_dim=32,
                      form_weight=4.0):
    """Joint semantic+form codes, int8, sem_dim+form_dim bytes per
    word. Returns (WordCodes, cooccurrence_table_bytes)."""
    semantic, table_bytes = build_codes(lived, vocab_n=vocab_n,
                                        dim=sem_dim)
    form = build_form_codes(semantic.vocab, dim=form_dim)
    form_unit = form / (np.linalg.norm(form, axis=1, keepdims=True)
                        + 1e-12)
    joint = np.hstack([semantic.unit, form_weight * form_unit])
    scale = float(np.abs(joint).max() / 127.0)
    codes_int8 = np.round(joint / scale).astype(np.int8)
    return (WordCodes(semantic.vocab, codes_int8, scale,
                      semantic.freq), table_bytes)


def _clean(word_codes, a, b):
    return len(a) >= 3 and word_codes.freq[a] >= 5 and word_codes.freq[b] >= 5


def relation_pairs(word_codes):
    """Morphological pairs present in the lived vocabulary."""
    idx = word_codes.idx
    plural = []
    for w in word_codes.vocab:
        for suf in ("s", "es"):
            if w + suf in idx and _clean(word_codes, w, w + suf):
                plural.append((w, w + suf))
                break
    gender = [(w, w[:-1] + "a") for w in word_codes.vocab
              if w.endswith("o") and w[:-1] + "a" in idx
              and _clean(word_codes, w, w[:-1] + "a")]
    return {"plural": plural, "gender": gender}


def induce_relation(word_codes, pairs, lam=1.0):
    """Closed-form ridge law in code space: code[a] @ W ~= code[b]."""
    x = np.array([word_codes.code(a) for a, _ in pairs])
    y = np.array([word_codes.code(b) for _, b in pairs])
    dim = word_codes.dim
    return np.linalg.solve(x.T @ x + lam * np.eye(dim), x.T @ y)


def quantize_map(w):
    """int8 round-trip of a relation map; returns (bytes, restored)."""
    scale = float(np.abs(w).max() / 127.0) or 1.0
    q = np.round(w / scale).astype(np.int8)
    return int(q.nbytes), q.astype(np.float64) * scale


class RelationMemory:
    """One slot per relation; learning a new slot never touches the
    bytes of the slots already consolidated."""

    def __init__(self):
        self.slots = {}

    def learn(self, name, w):
        nbytes, restored = quantize_map(w)
        self.slots[name] = {"map": restored, "bytes": nbytes,
                            "sha256": hashlib.sha256(
                                restored.tobytes()).hexdigest()}

    def slot_sha256(self, name):
        return self.slots[name]["sha256"]

    def model_bytes(self):
        return sum(s["bytes"] for s in self.slots.values())


def choose(word_codes, pred_vec, candidates, unit=None):
    """Pick the candidate whose code is closest to the predicted
    vector. Abstains (None) on a zero prediction."""
    if pred_vec is None or not np.any(pred_vec):
        return None
    unit = word_codes.unit if unit is None else unit
    pn = pred_vec / (np.linalg.norm(pred_vec) + 1e-12)
    scores = [unit[word_codes.idx[c]] @ pn for c in candidates]
    return candidates[int(np.argmax(scores))]


def predict_relation(word_codes, w, word, candidates, unit=None):
    code = word_codes.code(word)
    if code is None:
        return None  # never lived: abstain, do not invent
    return choose(word_codes, code @ w, candidates, unit=unit)


def predict_composed(word_codes, w_first, w_second, word, candidates):
    """Compose two laws softly: the intermediate stays a code vector,
    never decoded to a word."""
    code = word_codes.code(word)
    if code is None:
        return None
    return choose(word_codes, code @ w_first @ w_second, candidates)


def generate_composed(word_codes, w_first, w_second, word, exclude=()):
    """Generate in open vocabulary: compose two laws softly and decode
    the nearest lived word (no candidate list given). Abstains (None)
    on a stem never lived."""
    code = word_codes.code(word)
    if code is None:
        return None
    vec = code @ w_first @ w_second
    if not np.any(vec):
        return None
    pn = vec / (np.linalg.norm(vec) + 1e-12)
    sims = word_codes.unit @ pn
    for w in (word,) + tuple(exclude):
        if w in word_codes.idx:
            sims[word_codes.idx[w]] = -9.0
    return word_codes.vocab[int(np.argmax(sims))]


def blind_judge(judge_codes, sealed_vocab, items):
    """Score anonymized generated forms without arm labels.

    items: list of (generated, true_form). The judge codes were
    discovered only from sealed sentences the learner never lived.
    Returns one dict per item, in the order received."""
    out = []
    for generated, true_form in items:
        semantic = None
        if generated in judge_codes.idx and true_form in judge_codes.idx:
            semantic = float(
                judge_codes.unit[judge_codes.idx[generated]]
                @ judge_codes.unit[judge_codes.idx[true_form]])
        out.append({
            "feminine_plural_shape": bool(
                generated.endswith("as") or generated.endswith("es")),
            "exact": generated == true_form,
            "sealed_attested": generated in sealed_vocab,
            "semantic": semantic,
        })
    return out
