# Chess against itself: learning from its own games

Can WSPLang play chess against itself and learn
from its own games? Yes, in verified miniature. And yes:
**it can modify its weights dynamically as it
learns**. On the dynamic page of this book
(`ajedrez-dinamico.html`, online level D: it runs in your
browser) the 8 weights are rewritten after each game.

## The simplest thing

A player with a linear evaluation of 8 given features (count of
P, N, B, R, Q, pawn advance, center, check) and initial
weights zero: at first it moves at random. It plays against
itself, records its positions and the final result, and rewrites
the weights with ridge in closed form (no gradients, no
teacher). Nobody tells it how much a queen is worth: it comes out of its
results.

## Measured (side experiment 2026-12-31, sealed)

After 600 of its own games (3 generations × 200) it discovered
on its own the order Q > R > N > B > P and that pushing pawns wins.
In 40 sealed games per matchup: 100% against random,
75% against its shuffled weights (same 16 bytes), 61,25%
against the given classical material baseline. Artifact: 16 bytes.

## Try it

- Dynamic online: open `ajedrez-dinamico.html` in this book
  and press "Play and learn": you see the game and the weight
  bars move after each game.
- On your machine: `python3 examples/chess_selfplay.py --quick`
  (stdlib only) or without `--quick` for the full measurement.

## Honest limit

Declared simplified rules: no castling or en passant
capture, promotion to queen, cap of 80 half-moves with
adjudication by material. Greedy at 1 move, given feature
form with discovered values. Playground strength, not engine
strength; against a human or an engine nothing is proven. The
dynamic weights are those of this miniature evaluation, not those
of a large LLM: the lesson is the mechanism —play, record,
rewrite weights in closed form, verify sealed— which is
the same pattern as WSPLang.
