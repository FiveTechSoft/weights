"""Synthetic worlds and reproducible experiences (Synthetic Learner 1.0).

Designer-given and declared: 64 unknown symbols, 16 hidden concepts
with 4 aliases each, two contexts whose hidden operations differ per
seed from a family the learner is NOT told, 5% noise, positive,
negative and contradictory experiences, half of all pairs sealed, and
compositions never presented during learning. The result of an
experience is itself a symbol (a random alias of the result concept),
so composition chains in the learner's own discovered code space with
no shared-label interface given. Truth accessors exist for evaluation
only; the learner never receives the dictionary or the rule.
"""
import random
from dataclasses import dataclass, field

N_SYM, N_CONCEPT, N_CTX, NOISE = 64, 16, 2, 0.05
REPEATS, NEG_FRAC, TRAIN_FRAC = 4, 0.25, 0.5

# Hidden operation family. The learner is not told this list exists.
_OPS = [
    lambda a, b: (a + b) % 16,
    lambda a, b: (a - b) % 16,
    lambda a, b: (a + 2 * b) % 16,
    lambda a, b: (2 * a + b) % 16,
    lambda a, b: (a * b) % 16,
    lambda a, b: a ^ b,
    lambda a, b: (a + b + 1) % 16,
    lambda a, b: (3 * a - b) % 16,
]


@dataclass
class World:
    seed: int
    concept: list          # symbol -> hidden concept (eval only)
    ops: list              # context -> hidden operation (eval only)
    episodes: list = field(default_factory=list)   # (ctx, x, y, r, positive)
    sealed: list = field(default_factory=list)     # (ctx, x, y) never lived

    def aliases(self, concept):
        return [s for s in range(N_SYM) if self.concept[s] == concept]

    def result_concept(self, ctx, x, y):
        return self.ops[ctx](self.concept[x], self.concept[y])

    def compose_concept(self, ctx1, x, y, ctx2, z):
        mid = self.result_concept(ctx1, x, y)
        return self.ops[ctx2](mid, self.concept[z])


def make_world(seed):
    """Build one reproducible world and its lived experiences."""
    rng = random.Random(seed)
    concept = [i // 4 for i in range(N_SYM)]
    rng.shuffle(concept)
    ops = [_OPS[seed % len(_OPS)], _OPS[(seed + 3) % len(_OPS)]]
    world = World(seed=seed, concept=concept, ops=ops)
    for ctx in range(N_CTX):
        pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
        rng.shuffle(pairs)
        cut = int(len(pairs) * TRAIN_FRAC)
        train, sealed = pairs[:cut], pairs[cut:]
        world.sealed += [(ctx, x, y) for x, y in sealed]
        for x, y in train:
            truth = world.result_concept(ctx, x, y)
            for _ in range(REPEATS):
                r_concept = truth
                if rng.random() < NOISE:      # contradictory experience
                    r_concept = rng.randrange(N_CONCEPT)
                r = rng.choice(world.aliases(r_concept))
                world.episodes.append((ctx, x, y, r, True))
            if rng.random() < NEG_FRAC:       # negative experience
                wrong = rng.choice([c for c in range(N_CONCEPT) if c != truth])
                r = rng.choice(world.aliases(wrong))
                world.episodes.append((ctx, x, y, r, False))
    rng.shuffle(world.episodes)
    return world


def sealed_triples(world, n=2000):
    """Composition problems never presented during learning."""
    rng = random.Random(10_000 + world.seed)
    return [(rng.randrange(N_CTX), rng.randrange(N_SYM), rng.randrange(N_SYM),
             rng.randrange(N_CTX), rng.randrange(N_SYM)) for _ in range(n)]


# --- Stage 3: hard world -------------------------------------------------
# Partial aliases (skewed frequency, role-restricted symbols), polysemy
# (symbols meaning another concept in context 1), homonym ambiguity,
# law exceptions, 10% noise, and a silent distribution change: after
# phase A the context-1 law changes without warning. Truth accessors
# are for evaluation only; the learner receives episodes alone.
HARD_NOISE = 0.10
N_POLYSEMOUS, N_HOMONYM, N_EXCEPTIONS = 8, 4, 13


@dataclass
class HardWorld:
    seed: int
    concept: list           # symbol -> base concept (eval only)
    ops: list               # context -> hidden operation, phase A
    drift_op: object        # context-1 operation after the change
    polysemous: dict        # symbol -> concept it means in context 1
    homonyms: dict          # symbol -> alternative concept
    exceptions: list        # context -> {(a, b): exceptional concept}
    episodes: list = field(default_factory=list)
    sealed: list = field(default_factory=list)
    train_pairs: list = field(default_factory=list)  # (ctx, x, y) lived

    def concept_of(self, ctx, symbol):
        """Deterministic meaning; homonyms report their base concept."""
        if ctx == 1 and symbol in self.polysemous:
            return self.polysemous[symbol]
        return self.concept[symbol]

    def _law(self, ctx, a, b, drifted=False):
        exc = self.exceptions[ctx].get((a, b))
        if exc is not None:
            return exc
        op = self.drift_op if (drifted and ctx == 1) else self.ops[ctx]
        return op(a, b)

    def result_concept(self, ctx, x, y, drifted=False):
        return self._law(ctx, self.concept_of(ctx, x),
                         self.concept_of(ctx, y), drifted)

    def compose_concept(self, ctx1, x, y, ctx2, z, drifted=False):
        mid = self.result_concept(ctx1, x, y, drifted)
        return self._law(ctx2, mid, self.concept_of(ctx2, z), drifted)

    def result_symbols(self, ctx, concept):
        """Symbols that can appear as a result for a concept in ctx."""
        return [s for s in range(N_SYM)
                if s not in self.homonyms
                and self.concept_of(ctx, s) == concept]


def _hard_episodes(world, rng, pairs, repeats_of, drifted=False):
    episodes = []
    for ctx, x, y in pairs:
        for _ in range(repeats_of(x, y)):
            def effective(sym):
                if sym in world.homonyms and rng.random() < 0.5:
                    return world.homonyms[sym]
                return world.concept_of(ctx, sym)
            truth = world._law(ctx, effective(x), effective(y), drifted)
            r_concept = truth
            if rng.random() < HARD_NOISE:
                r_concept = rng.randrange(N_CONCEPT)
            r = rng.choice(world.result_symbols(ctx, r_concept))
            episodes.append((ctx, x, y, r, True))
        if rng.random() < NEG_FRAC:
            truth = world.result_concept(ctx, x, y, drifted)
            wrong = rng.choice([c for c in range(N_CONCEPT) if c != truth])
            r = rng.choice(world.result_symbols(ctx, wrong))
            episodes.append((ctx, x, y, r, False))
    rng.shuffle(episodes)
    return episodes


def make_hard_world(seed):
    """Build one reproducible hard world and its phase-A experiences."""
    rng = random.Random(50_000 + seed)
    concept = [i // 4 for i in range(N_SYM)]
    rng.shuffle(concept)
    ops = [_OPS[seed % len(_OPS)], _OPS[(seed + 3) % len(_OPS)]]
    # Drift law: the family member disagreeing most with context 1.
    drift_op = max(
        (op for op in _OPS if op is not ops[1]),
        key=lambda op: sum(op(a, b) != ops[1](a, b)
                           for a in range(16) for b in range(16)))
    by_concept = {c: [s for s in range(N_SYM) if concept[s] == c]
                  for c in range(N_CONCEPT)}
    # Polysemy: 4 swap pairs from 8 distinct concepts.
    poly_concepts = rng.sample(range(N_CONCEPT), N_POLYSEMOUS)
    polysemous = {}
    for i in range(0, N_POLYSEMOUS, 2):
        c1, c2 = poly_concepts[i], poly_concepts[i + 1]
        s1, s2 = by_concept[c1][0], by_concept[c2][0]
        polysemous[s1], polysemous[s2] = c2, c1
    # Homonyms: 4 symbols, alternative concept each, never results.
    homonyms = {}
    for s in rng.sample([s for s in range(N_SYM) if s not in polysemous],
                        N_HOMONYM):
        alt = rng.choice([c for c in range(N_CONCEPT) if c != concept[s]])
        homonyms[s] = alt
    # Exceptions: fixed cells breaking each context law.
    exceptions = []
    for ctx in range(N_CTX):
        cells = {}
        for a, b in rng.sample([(a, b) for a in range(16)
                                for b in range(16)], N_EXCEPTIONS):
            cells[(a, b)] = rng.choice(
                [c for c in range(N_CONCEPT) if c != ops[ctx](a, b)])
        exceptions.append(cells)
    world = HardWorld(seed=seed, concept=concept, ops=ops,
                      drift_op=drift_op, polysemous=polysemous,
                      homonyms=homonyms, exceptions=exceptions)
    # Partial aliases: skewed frequency by alias rank, and 8 symbols
    # restricted to one input role per context.
    rank = {}
    for c in range(N_CONCEPT):
        for i, s in enumerate(by_concept[c]):
            rank[s] = i
    restricted = {s: rng.randrange(2) for s in rng.sample(
        [s for s in range(N_SYM)
         if s not in polysemous and s not in homonyms], 8)}
    world.restricted = restricted

    def repeats_of(x, y):
        return max(1, 5 - max(rank[x], rank[y]))

    for ctx in range(N_CTX):
        pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)
                 if restricted.get(x) != 1 and restricted.get(y) != 0]
        rng.shuffle(pairs)
        cut = int(len(pairs) * TRAIN_FRAC)
        train, sealed = pairs[:cut], pairs[cut:]
        world.sealed += [(ctx, x, y) for x, y in sealed]
        world.train_pairs += [(ctx, x, y) for x, y in train]
        world.episodes += _hard_episodes(
            world, rng, [(ctx, x, y) for x, y in train], repeats_of)
    rng.shuffle(world.episodes)
    return world


def drift_episodes(world, repeats=3):
    """Phase-B experiences after the silent change, training pairs only."""
    rng = random.Random(60_000 + world.seed)
    pairs = [(ctx, x, y) for ctx, x, y in world.train_pairs if ctx == 1]
    return _hard_episodes(world, rng, pairs, lambda x, y: repeats,
                          drifted=True)


def hard_sealed_triples(world, n=2000):
    """Clean composition problems never presented during learning."""
    rng = random.Random(70_000 + world.seed)
    clean = [s for s in range(N_SYM) if s not in world.homonyms]
    return [(rng.randrange(N_CTX), rng.choice(clean), rng.choice(clean),
             rng.randrange(N_CTX), rng.choice(clean)) for _ in range(n)]


# --- Stage 4: cumulative sequence ---------------------------------------
def make_cumulative_sequence(seed, n_worlds=3):
    """Successive hard worlds over the same 64-symbol surface.

    Each world has its own hidden alias map, laws, polysemy, homonyms
    and exceptions, so later worlds interfere with earlier ones if
    knowledge is merged naively. World identity is given as a token
    (declared); meanings and laws are discovered from experiences.
    """
    return [make_hard_world(seed + 1000 * i) for i in range(n_worlds)]
