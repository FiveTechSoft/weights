"""Apply learned rules to new situations, composing them in code space.

Composition chains the discovered code of an intermediate result into
the second context table. No composition is ever presented during
learning, and no shared-label interface is given: the intermediate
lives in the organism's own discovered codes.
"""


class CompositionalReasoner:
    def __init__(self, inducer):
        self.inducer = inducer
        self.code = inducer.code

    def solve_pair(self, ctx, x, y):
        return self.inducer.predict(ctx, x, y)

    def solve_composition(self, ctx1, x, y, ctx2, z):
        """(x ctx1 y) ctx2 z, as a hypothesis over result codes."""
        mid = self.inducer.predict(ctx1, x, y)
        if mid.abstains:
            return mid
        return self.inducer.predict_code(ctx2, mid.value, self.code[z])
