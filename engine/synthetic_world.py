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
