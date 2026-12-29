# Frase con la inteligencia de la melodia x100 (2026-12-29)

**POSITIVO 6/6, todo con MCP** (`validate_plan` 17/17 en PLAN.md
antes de medir; ronda 187 intacta, nada encolado, sin push).

Frase principal exacta:

> Casa guarda voz; mano cruza luna, y viento vuelve a ojo con
> nube hacia pan: voz, ojo, pan, casa.

Facil: es la melodia x100 dicha en palabras. Misma estructura
exacta: 2 motivos de 8 palabras (casa-voz-mano-luna-viento-ojo-
nube-pan y luna-ojo-viento-pan-nube-mano-voz-casa) x 6
transformaciones (transposicion de lexico, inversion,
retrogradacion, retroinversion, secuencia, rotacion) x
parametro 9 x rotacion de pausas 8 x registro 3 (desplaza el
lexico 7 palabras, la octava en texto) x 4 cadencias de 4
palabras (voz-ojo-pan-casa y hermanas), sobre plantilla dada:
«{w0} guarda {w1}; {w2} cruza {w3}, y {w4} vuelve a {w5} con
{w6} hacia {w7}: {c0}, {c1}, {c2}, {c3}.»

Medida identica a la melodia, cifra a cifra: **9408 frases
distintas deducibles enumeradas en una receta de 54 bytes,
174,2 combinaciones/byte, I=1440,9**. Sellado: 400 frases nunca
en el programa de 32, 4800 preguntas palabra a palabra: receta
**100%**, mismos bytes revueltos 22,19%, constante «casa» 5,69%,
tabla memorizada de 768 bytes 6,81%. Rechazo fuera de mundo
100%.

Frases ejemplo exactas de la misma receta:

- Luna guarda ojo; viento cruza pan, y nube vuelve a mano con
  voz hacia casa: voz, ojo, pan, casa.
- Nube guarda mano; voz cruza puerta, y pan vuelve a ojo con
  casa hacia viento: viento, voz, mano, casa.
- Abrazo guarda cielo; canto cruza aurora, y verdad vuelve a
  sol con abrazo hacia cielo: canto, fuego, sol, abrazo.
- Cierre del programa: Nube guarda mano; voz cruza casa, y
  viento vuelve a pan con ojo hacia puerta: voz, ojo, pan,
  casa.

Las 32 frases del programa estan en `results.json`
(`programa_32_frases`). Reproducible: `python3 experiment.py`
regenera `results.json`.

Limite honesto: lexico y plantilla dados, no descubiertos; el
100% mide la receta, no un aprendiz; el alcance cuenta frases
deducibles de la gramatica, no todas igualmente bellas ni con
sentido pleno; la inteligencia es la misma porque la estructura
es la misma, cambia el material: notas o palabras. Friccion
MCP: el servidor exige el venv del workspace, anotada en
`mcp_validate.py`. Siguiente sin encolar: descubrir los motivos
desde ejemplos sellados.
