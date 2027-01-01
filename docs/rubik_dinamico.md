# 2x2 Rubik's Cube That Learns from Its Turns

Dynamic example from the book (online level D: it runs in the
browser, without a backend): `scripts/rubik_dinamico.html`.

The learner does not know the geometry of the cube. It turns at random,
lives through colour transitions and after each batch of 100 turns
rewrites its weights: the 3 turn permutations (72 bytes)
identified by consistency and 25 heuristic weights per
position fitted by ridge in closed form on its
own exploration. With that model it solves sealed (held-out) scrambles
of 8 turns that it has never lived through: 40/40, versus 0/40 without living through them and
0/40 with the same bytes as a shuffled control.

Honest: the bidirectional search that finds the sequence is a
declared harness; it does not live in the weights; what lives in the
weights is the model of the cube. The linear heuristic alone was not
enough to guide the search (17,5-25% sealed in the previous
pieces); the leap came from the exact model + exact search.
2x2 is not 3x3.

Try it: `python3 examples/rubik_selfplay.py --quick`.
