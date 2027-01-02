"""Stage 5: compile consolidated artifacts into one weight set.

Compilation is not learning: stages 2-4 discovered the codes, laws
and revisions from experiences; this module only writes that
knowledge into weight space, closed-form, no gradient, no donor.

Architecture (designer-given, declared): one small bilinear network
holding every consolidated artifact as a slot.

- Embedding weights E[slot, ctx, symbol, code]: one-hot row with the
  learned code for reliable symbols, an all-zero row for unreliable
  ones, so abstention is a zero activation, not a Python list check.
- Bilinear weights T[slot, ctx, code_x, code_y, code_out]: +1 at the
  learned table cell, 0 elsewhere, all-zero row for unknown cells.

Forward is pure matrix algebra: embedding matvec, bilinear
contraction, argmax with margin; abstain when the top logit is below
0.5 (unreliable input or unknown cell gives exactly zero logits).
Composition is soft: softmax(mid logits / temp) feeds the second
contraction directly, never decoded to a symbol or code in Python.

Honest limit: at full rank the bilinear tensor is functionally the
learned table materialised as weights, exact by construction, and
dense float weights cost more bytes than the nibble artifact. What
stage 5 tests is that inference, soft composition, a sparse
reversible delta patch with byte-exact rollback, zero interference
on other slots, and int8/int4 quantisation all work in weight space.
Low-rank compression of the tensor is not claimed here.
"""
import hashlib

import numpy as np

N_SYMBOLS = 64
N_CTX = 2
ABSTAIN_LOGIT = 0.5
SOFT_TEMP = 0.05


class WeightNet:
    """All consolidated artifacts compiled into one weight set."""

    def __init__(self, embedding, bilinear):
        self.E = np.asarray(embedding, dtype=np.float32)
        self.T = np.asarray(bilinear, dtype=np.float32)

    @property
    def n_slots(self):
        return self.E.shape[0]

    @property
    def n_codes(self):
        return self.E.shape[3]

    def copy(self):
        return WeightNet(self.E.copy(), self.T.copy())

    def sha256(self):
        h = hashlib.sha256()
        h.update(self.E.tobytes())
        h.update(self.T.tobytes())
        return h.hexdigest()

    def slot_sha256(self, slot):
        h = hashlib.sha256()
        h.update(self.E[slot].tobytes())
        h.update(self.T[slot].tobytes())
        return h.hexdigest()

    def logits(self, slot, ctx, x, y):
        ex = self.E[slot, ctx, x]
        ey = self.E[slot, ctx, y]
        return np.einsum("a,b,abc->c", ex, ey, self.T[slot, ctx])

    def predict(self, slot, ctx, x, y):
        """(code or -1 to abstain, margin) from weights alone."""
        return _decide(self.logits(slot, ctx, x, y))

    def compose(self, slot, ctx1, x, y, ctx2, z):
        """Soft composition: mid distribution stays in weight space."""
        mid = self.logits(slot, ctx1, x, y)
        if mid.max() < ABSTAIN_LOGIT:
            return -1, 0.0
        soft = _softmax(mid / SOFT_TEMP)
        ez = self.E[slot, ctx2, z]
        out = np.einsum("a,b,abc->c", soft, ez, self.T[slot, ctx2])
        return _decide(out)

    def weight_bytes(self):
        n = self.E.size + self.T.size
        return {"float32": 4 * n, "int8": n, "int4_packed": (n + 1) // 2,
                "n_weights": int(n)}


def _decide(logits):
    top = int(np.argmax(logits))
    if logits[top] < ABSTAIN_LOGIT:
        return -1, 0.0
    rest = np.delete(logits, top)
    margin = float(logits[top] - (rest.max() if rest.size else 0.0))
    return top, margin


def _softmax(v):
    v = v - v.max()
    e = np.exp(v)
    return e / e.sum()


def compile_artifacts(artifacts):
    """Artifacts (codes + tables + unreliable) -> one WeightNet."""
    n_slots = len(artifacts)
    n_codes = max(len(ctx) for a in artifacts for ctx in a["tables"])
    E = np.zeros((n_slots, N_CTX, N_SYMBOLS, n_codes), dtype=np.float32)
    T = np.zeros((n_slots, N_CTX, n_codes, n_codes, n_codes),
                 dtype=np.float32)
    for slot, artifact in enumerate(artifacts):
        unreliable = {tuple(k) for k in artifact.get("unreliable", [])}
        codes = artifact["codes"]
        for ctx in range(N_CTX):
            for symbol in range(N_SYMBOLS):
                if (ctx, symbol) in unreliable:
                    continue  # zero row: abstention as zero activation
                E[slot, ctx, symbol, codes[ctx * N_SYMBOLS + symbol]] = 1.0
            for cx, row in enumerate(artifact["tables"][ctx]):
                for cy, value in enumerate(row):
                    if value is not None and value >= 0:
                        T[slot, ctx, cx, cy, value] = 1.0
    return WeightNet(E, T)


class SparsePatch:
    """Sparse delta between two weight sets, reversible byte-exactly.

    Stored form: flat index (4 bytes) + int8 value per changed entry,
    plus a 16-byte header; that is the byte cost reported.
    """

    def __init__(self, entries_e, entries_t):
        self.entries_e = entries_e  # list of (flat_index, delta)
        self.entries_t = entries_t

    @property
    def nnz(self):
        return len(self.entries_e) + len(self.entries_t)

    @property
    def stored_bytes(self):
        return 16 + 5 * self.nnz

    def apply(self, net, sign=+1):
        out = net.copy()
        for flat, delta in self.entries_e:
            out.E.flat[flat] += sign * delta
        for flat, delta in self.entries_t:
            out.T.flat[flat] += sign * delta
        return out

    def rollback(self, net):
        return self.apply(net, sign=-1)


def delta_patch(before, after):
    """Sparse patch turning `before` weights into `after` weights."""
    def entries(a, b):
        diff = (b - a).ravel()
        idx = np.nonzero(diff)[0]
        return [(int(i), float(diff[i])) for i in idx]
    return SparsePatch(entries(before.E, after.E),
                       entries(before.T, after.T))


def quantize_roundtrip(net, bits):
    """int8/int4 round-trip; our weights are -1/0/+1, near-exact."""
    def q(w):
        if bits == 8:
            return np.round(np.clip(w, -128, 127)).astype(np.float32)
        return np.round(np.clip(w, -8, 7)).astype(np.float32)
    return WeightNet(q(net.E), q(net.T))


def shuffled_weights(net, seed):
    """Control revuelto: permute the output axis of every slot/ctx."""
    rng = np.random.default_rng(seed)
    out = net.copy()
    for slot in range(net.n_slots):
        for ctx in range(N_CTX):
            perm = rng.permutation(net.n_codes)
            out.T[slot, ctx] = out.T[slot, ctx][:, :, perm]
    return out


def placebo_patch(net, slot, nnz, seed):
    """Equal-norm, equal-sparsity placebo: rewrite nnz/2 random cells
    of one slot (move each cell's +1 to a random output), the same
    shape of delta as a real revision patch but with no knowledge."""
    rng = np.random.default_rng(seed)
    n = net.n_codes
    cells = [(ctx, a, b) for ctx in range(N_CTX)
             for a in range(n) for b in range(n)
             if net.T[slot, ctx, a, b].max() > 0.5]
    k = min(nnz // 2, len(cells))
    chosen = [cells[i] for i in rng.choice(len(cells), size=k,
                                           replace=False)]
    entries = []
    for ctx, a, b in chosen:
        old = int(np.argmax(net.T[slot, ctx, a, b]))
        new = int(rng.integers(0, n))
        base = ((slot * N_CTX + ctx) * n + a) * n + b
        entries.append((int((base * n) + old), -1.0))
        entries.append((int((base * n) + new), +1.0))
    return SparsePatch([], entries)


def zero_weights(net):
    return WeightNet(np.zeros_like(net.E), np.zeros_like(net.T))
