"""Consolidate learned knowledge without destroying the previous.

Each world is stored as its own artifact (codes plus context tables).
Learning a second world never overwrites the first: retention is
measured, not assumed. Re-learning the same world with a different
artifact records a contradiction and keeps both versions.
"""
import copy


class KnowledgeMemory:
    def __init__(self):
        self.worlds = {}        # world_id -> artifact
        self.versions = {}      # world_id -> [artifact, ...]
        self.contradictions = []
        self.contradiction_log = []   # stage 4: detail per contradiction

    def consolidate(self, world_id, artifact):
        artifact = copy.deepcopy(artifact)
        previous = self.worlds.get(world_id)
        if previous is not None and previous != artifact:
            self.contradictions.append(world_id)
            self.contradiction_log.append({
                "world_id": world_id,
                "version": len(self.versions.get(world_id, [])),
                "changed_cells": _changed_cells(previous, artifact),
            })
        self.worlds[world_id] = artifact
        self.versions.setdefault(world_id, []).append(artifact)
        return artifact

    def recall(self, world_id):
        artifact = self.worlds.get(world_id)
        return copy.deepcopy(artifact) if artifact is not None else None

    def known_worlds(self):
        return sorted(self.worlds)

    def recall_version(self, world_id, version):
        """Stage 4: recall a specific earlier version, intact."""
        versions = self.versions.get(world_id, [])
        if not 0 <= version < len(versions):
            return None
        return copy.deepcopy(versions[version])

    def n_versions(self, world_id):
        return len(self.versions.get(world_id, []))


def _changed_cells(old, new):
    """Table cells that differ between two artifacts (0 if shapes differ)."""
    try:
        return sum(a != b for ctx_old, ctx_new
                   in zip(old["tables"], new["tables"])
                   for row_old, row_new in zip(ctx_old, ctx_new)
                   for a, b in zip(row_old, row_new))
    except (KeyError, TypeError):
        return 0
