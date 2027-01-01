# 3D world that learns (miniature)

A 12x12 voxel city playable in the browser
(`libro/mundo3d-dinamico.html`, online level D): buildings,
streets, traffic and goals. The pink agent lives through episodes and
after each one rewrites its 6 weights with ridge in closed
form over its own transitions, without gradients or
teacher. You move the yellow avatar with WASD/arrows and
the click sets the goal.

It is not real GTA nor a large LLM: given features (close to the
goal, crash, traffic, street, revisit, edge), values
discovered by living, greedy 1-step.

Measured sealed (60 never-lived episodes): learner 65%
arrives, zero weights 1,7%, shuffled 1,7%, hand-made weights 100%.
Example: `examples/mundo3d_selfplay.py --quick`.

