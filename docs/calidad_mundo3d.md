# Quality ladder of a 3D world that learns

Dynamic example: `docs/libro/calidad-mundo3d.html`.
Code: `examples/calidad_mundo3d.py` (`--quick`).

Four rungs of measurable visual quality (grid, heights,
materials, light/shadow steps, props and dynamic agents)
and an agent that lives episodes in the city of the highest
rung rewriting its 10 weights after each episode with
ridge in closed form, without gradients or teacher.

Detail index (proxy of scene richness, not
photorealism): rung 0 = 300, rung 3 = 21632
(72,1x), monotonically increasing. Sealed never-lived
(80 episodes): learner 100%, zero weights 0%, shuffled
1,25%, hand-made 100%; mean steps 29,5; 0 illegal;
20 bytes that travel, I=4937,5.

Honest limit: toy city, given features with discovered
values, greedy at 1 step. Scaling the visual proxy does not
prove artistic quality of a big production; it proves
that scene richness and learned behavior
can grow together and be measured without cheating.
