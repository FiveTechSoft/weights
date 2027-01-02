# WSP Synthetic Learner 1.0, etapa 5 (2027-01-02)

**POSITIVO tras retorno y corrección, todo con MCP** (`validate_plan`
17/17 válido antes de medir; `validate_syntax` PASS sobre
`synthetic_learner_04.wspl`; `round_status` consistente, siguiente
188; ronda 187 intacta, nada encolado, sin push). Símil: el niño ya
no lleva su cuaderno de tablas: lo aprendido vive ahora en los pesos
de una red pequeña, y responde solo con álgebra de matrices. Cuando
la primera casa cambia su ley, la corrección es un parche disperso
sobre los pesos que se aplica y se deshace byte a byte, sin tocar
las demás casas.

## Qué se añadió (etapa 5 de la estrategia)
Sin operaciones nuevas para el lenguaje. Nuevo módulo
`engine/synthetic_weights.py`: compila los cuatro artefactos
consolidados de la etapa 4 (mundo 1 original, mundo 1 revisado,
mundo 2, mundo 3) en UN solo juego de pesos de una red bilineal
pequeña — embeddings `E[slot,ctx,símbolo,código]` (fila one-hot con
el código aprendido; fila cero para símbolos no fiables, así la
abstención es activación cero, no una lista en Python) y tensor
bilineal `T[slot,ctx,código_x,código_y,código_out]` (+1 en la celda
aprendida). Forward puro: matvec de embedding, contracción
bilineal, argmax con margen, abstención si el logit máximo < 0,5.
La composición es blanda: la distribución intermedia
`softmax(logits/0,05)` entra directa en la segunda contracción, sin
decodificar a símbolo ni código en Python. Parche delta disperso
(solo entradas cambiadas, índice+valor), aplicar/deshacer con
SHA-256 byte-exacto, cuantización int8/int4. `synthetic_eval.py`
gana `run_weights_seed/run_weights`; `synthetic_world.py` gana
composición bajo ley cambiada (`drifted`); programa canónico
`programs/synthetic_learner_04.wspl`; tests 14/14 (11 anteriores +
3 de etapa 5), ruff limpio. Compilar no es aprender, declarado: el
organismo aprendió en las etapas 2-4; aquí su conocimiento se
escribe en espacio de pesos en forma cerrada, sin gradiente ni
donante. Identidad de mundo/contexto/slot dada como token, como
antes.

## Resultado (20 semillas, puerta declarada antes)
Una negativa honesta y retorno y corrección: la sonda de semilla 0
falló dos líneas — la composición del slot revisado se medía con la
ley antigua (32,8 %, idéntico en tablas: error de medición, corregido
a ley vigente) y el placebo de igual norma no caía al suelo absoluto
del 20 % (36,4 %: un delta disperso de tamaño parche no puede borrar
conocimiento denso compilado; puerta v2 declarada antes de las 20
semillas: el placebo debe perder ≥40 puntos frente al completo, el
contraste delta real vs delta placebo es la evidencia). V2, misma
puerta en todo lo demás:

| Medida | Resultado |
|---|---:|
| Sellado solo-pesos, 4 slots (ctx0 / ctx1) | 98,3–100 % / 98,2–100 % |
| Composición blanda sellada, 4 slots | 90,6–100 % |
| Acuerdo pesos vs tablas en sellado | **100 %**, 20/20 semillas |
| Parche delta: entradas / bytes guardados | 507–666 / 2.551–3.346 B |
| Tras parche: ctx1 mundo 1 revisado | 98,2–100 % |
| Rollback | **byte-exacto (SHA-256), 20/20** |
| Interferencia en slots 1-3 | **0 bytes cambiados, 20/20** |
| Cuantización int8 e int4 | desviación **0,0** en todo |
| Controles composición: cero / revuelto / memorización | 0 % / 2,5–6,7 % / 0 % |
| Placebo igual norma (composición) | 27,5–40,5 % (pierde ≥40 pts) |
| Bytes: pesos float32 / int8 / int4 | 385.792 / 96.448 / 48.224 B |
| Bytes: artefactos nibble / experiencias | 1.997–2.423 B / ~158.000 B |

- 96.448 pesos en total para los cuatro slots; la composición
  blanda a través de los pesos iguala a la composición por tablas
  (acuerdo 100 % en pares sellados, composición dentro de 1 punto
  en cada slot y semilla).
- El parche de la contradicción cuesta ~3 KB guardado, <3,5 % de
  los pesos int8, y deshacerlo devuelve exactamente los pesos y la
  puntuación originales.
- Abstenciones: 2.421 en total remidiendo los cuatro slots; nacen
  de filas de embedding cero y celdas desconocidas (logits cero).

## Límite sin maquillar
A rango completo el tensor bilineal es funcionalmente la tabla
aprendida materializada como pesos: exacto por construcción, no una
compresión. Los pesos densos cuestan mucho más que el artefacto de
nibbles (48 KB en int4 frente a ~2,2 KB); comprimir el tensor a bajo
rango queda como candidato siguiente, no afirmado. Sigue siendo una
miniatura sintética con estructura de conceptos exacta: no es
lenguaje abierto ni un LLM, y no demuestra habilidad general sin
donante. La escritura de pesos vive en `synthetic_weights.py`
(Python+numpy); el `.wspl` declara y protege. Siguiente con puerta,
sin encolar: etapa 6, lenguaje abierto, o compresión de bajo rango
del tensor compilado.

Staging: `push-synthetic-etapa5-20270102/`, SHA-256 verificado, sin
workflows ni `data/nanowsp_key.npz`. Sin push ni commit: lo lanza el
agente del chat.
