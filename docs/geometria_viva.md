# Living geometry: the figure that organizes itself by learning

A shapeless blot becomes, experience by experience,
an organized and complex geometric structure. Not because
someone draws it better, but because its weights learn the law.

## The hidden law

The true figure is a harmonic curve with harmonics
h in {1, 5, 9} and amplitudes 1, 0.45 and 0.18. Since every h is
1 mod 4, the figure has exact rotational symmetry of order 4.
On it live 24 nodes, star chords of step 5 and two
rings scaled 1/sqrt(2) and 1/2.

## The learner

24 given harmonic features (cos/sin up to 12t) and 48 weights,
initially zero: a point. It lives experiences (angle, point
with noise) and after each batch rewrites its weights with ridge in
closed form, without gradients or teacher.

## Measured organization, not decoration

- Sealed deduction: it gets 100% of 200 never-lived
  points right after 160 experiences (0% at the start).
- Order-4 symmetry: 0 -> 0.993.
- Relations: the chord lengths repeat with period
  6 nodes, as symmetry dictates: 0 -> 1.
- Organization index (product of the three): 0 -> 0.993.
- Complexity: from 12 noisy harmonics to exactly the 3
  of the law. Learning turns weights off: intelligence is
  organization, not quantity.

Controls: shuffled weights (same 96 bytes) deduce 0%;
zero weights, 0%. I = 10.4 in 96 bytes.

## Try it

- Online: dynamic page `libro/geometria-viva.html`
  (level D, runs in the browser; click to give experiences).
- Local: `python3 examples/geometria_viva.py --quick`

Honest limit: the features are given; the model discovers the
values, not the harmonic family. It is a miniature with a built-in
law: it reflects the mechanism (emergent organization
measured sealed), not general intelligence.
