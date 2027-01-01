# Living music: the model composes and learns

A miniature model creates music and learns from lived phrases.
After each phrase it rewrites its 138 weights with ridge in closed
form, without gradients or teacher: the weights move
live, and on the dynamic page you can see the bars change.

As its validation accuracy crosses the declared threshold,
the melody grows by curriculum: 4 notes, 8 with rests, 16 with
durations and emotion, 32 with a second voice. Complexity grows
by declared curriculum; spontaneous emergence is not claimed.

You can select the emotion (happy, sad, calm, tense),
the target rest density and the target tempo. The model's
preference biases learn dynamically toward your
choice after each phrase.

## Try it

- Dynamic page with audio: `docs/libro/musica-viva.html`
  (runs in the browser, without backend, online level D).
- Example in Python, stdlib only:

```bash
python3 examples/musica_viva.py --quick
```

## Honest limit

Diatonic miniature: the musical law and the features are given, the
values are discovered by living phrases from a simulated and
declared world. Emotion is a condition of the law, not a
feeling. It is not a general composer and taste is not measured.
What is measured: sealed accuracy of next note, rest and duration,
growth by stages and adaptation to target rest and tempo.

