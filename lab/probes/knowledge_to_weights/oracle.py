"""External exact-lookup upper bound only; never import into a native evaluator."""
from .compile_tables import verify_artifact


class ExternalOracle:
    def __init__(self, artifact):
        verify_artifact(artifact)
        self.forward = {(f["subject"], f["relation"]): f["object"] for f in artifact["facts"]}
        self.reverse = {(f["object"], f["relation"]): f["subject"] for f in artifact["facts"]}

    def answer(self, query):
        if query.kind == "inverse":
            return self.reverse.get((query.subject, query.relation))
        if query.kind in ("direct", "paraphrase"):
            return self.forward.get((query.subject, query.relation))
        if query.kind == "chain":
            mid = self.forward.get((query.subject, query.relation))
            return self.forward.get((mid, query.relation2)) if mid is not None else None
        raise ValueError("unknown query kind")
