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

    def consolidate(self, world_id, artifact):
        artifact = copy.deepcopy(artifact)
        previous = self.worlds.get(world_id)
        if previous is not None and previous != artifact:
            self.contradictions.append(world_id)
        self.worlds[world_id] = artifact
        self.versions.setdefault(world_id, []).append(artifact)
        return artifact

    def recall(self, world_id):
        artifact = self.worlds.get(world_id)
        return copy.deepcopy(artifact) if artifact is not None else None

    def known_worlds(self):
        return sorted(self.worlds)
