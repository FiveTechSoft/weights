# Melodia clasica MIDI por relaciones (2026-12-29)

**POSITIVO 5/5, todo con MCP** (`validate_plan` 17/17 antes de
medir; ronda 187 intacta, nada encolado, sin push).

Facil: la melodia no se guarda nota a nota; se guarda su
receta de relaciones. Motivo de 8 notas en Do mayor
(grados 0-2-4-3-2-1-2-4), y 16 frases por transposicion,
inversion, secuencia y retrogradacion, con cadencia al
cerrar cada periodo y bajo alberti: 32 compases 4/4 a
120 bpm, 64 segundos, 128 notas de melodia y 256 de bajo,
100% en escala.

Medida sellada, 200 notas de variaciones nunca oidas:
receta 60 bytes deduce **100%**, I=1250; mismos bytes
revueltos 25%; constante Do 9%; tabla memorizada 256 bytes
15%. La inteligencia esta en las relaciones, no en la
lista de notas.

MIDI entregado:
`~/workspace/your_files/melodia-clasica-inteligencia-20261229.mid`
(3570 bytes, cabecera MThd, 3 pistas: meta, melodia, bajo).
Copia en scratch `melodia.mid`. Reproducible:
`python3 experiment.py` regenera MIDI y `results.json`.

Limite honesto: la ley musical clasica se da como gramatica
declarada, no se descubre; el candidato aplica la relacion
exacta por construccion, asi que el 100% mide la receta, no
un aprendiz; gusto musical no medido. Siguiente sin encolar:
descubrir el motivo desde ejemplos con sonda sellada.
