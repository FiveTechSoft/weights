# nanoWSP vectores + símbolos en un solo artefacto (2026-12-27)

Orden de Antonio: «Podemos crear ya un nanowsp que incluya vectores y
simbolos ?» / «Intentalo». Lateral fuera de la cadena, ronda 187
intacta, sin commit ni push, repo weights intacto, nada encolado.
Puerta declarada antes de medir en `PLAN.md`, validada con el MCP
real por stdio `validate_plan kind='lateral'`: 17/17, sin faltantes
(`mcp_validate.json`).

## Veredicto en una frase

**PARCIAL.** Sí se creó un solo artefacto nanoWSP que incluye
vectores y símbolos —`nanowsp.bin`, 3.765 bytes que viajan— y medido
contra texto retenido da **4,498 bpb**, mejor que cada pieza sola y
0,429 bpb mejor que el constante/unigrama; pero no cruza la puerta
declarada (≤4,20 bpb y ≥0,50 sobre constante), y los vectores, tal
como están escritos (dim 4, SVD-PMI), **no pagan**: la mezcla elegida
en validación les dio peso 0,0. Lo que paga es símbolos+copia con
forma de mezcla. No es un LLM de verdad.

Símil: hemos metido en una sola mochila de 3,7 KB el mapa de
parecidos (vectores), el alfabeto de clases (símbolos), la regla de
cuánto fiarse de cada uno (forma con desconfianza) y 96 frases
memorizadas (copia). La mochila camina mejor que cada cosa suelta,
pero el mapa de parecidos, dibujado a dim 4, no añade camino: quien
guía es el alfabeto de clases y la memoria de frases.

## Qué es y qué no es

Es: un modelo de bytes en miniatura, sin backprop, en un único
fichero empaquetado y recargado para evaluar (cuantizado int8):
(a) vectores embedding de byte dim 4 por SVD de PMI byte→siguiente;
(b) símbolos K=16 por intercambiabilidad (k-means sobre los vectores,
K declarado, no descubierto: límite), escalera símbolo→símbolo y
pareja de símbolos→símbolo top-2, emisión byte|símbolo; (c) forma
compilada: mezcla con desconfianza graduada, pesos de la familia
simplex paso 0,1 elegidos solo en validación interna (último 10%
del entrenamiento): copia 0,4 / símbolos 0,6 / vectores 0,0 /
unigrama 0,0, escala vectorial 0,25; (d) copia dentro del
presupuesto: top-96 contextos exactos de 6 bytes con continuación
mayoritaria, viajando en el artefacto (no índice efímero como
copia3). Bytes que viajan contados del fichero: **3.765 B** ≤ 4096;
materializado aprox. 26.624 B.

No es: un LLM. Falta lenguaje general y composición abierta, escala
(dim 4, K=16, 4 KB), herencia en la semilla (elaboración en semilla
NEGATIVO; acción graduada sin probar) y generalización fuera de
dominio (un solo texto, mismo dominio entrenamiento/retenido).

## Medición: texto retenido WSP-LANG.md 80/20, bits/byte

Entrenamiento 230.956 B, retenido 57.739 B, nada ajustado sobre
retenido, semilla 0, una corrida declarada.

| brazo | bpb retenido |
|---|---|
| **completo (artefacto único)** | **4,498** |
| solo_símbolos | 4,739 |
| solo_copia | 4,760 |
| solo_vectores | 4,838 |
| constante/unigrama | 4,927 |
| sin_copia (= solo símbolos renormalizado) | 4,739 |
| sin_símbolos (= solo copia) | 4,760 |
| sin_vectores | 4,498 (idéntico: peso 0 en validación) |
| sin_forma (mezcla uniforme) | 4,579 |
| control revuelto (entrenamiento barajado) | 5,124 |
| pesos aleatorios misma forma | 5,418 |
| referencias citadas: backprop MLP / copia top512 / copia3 índice efímero | 3,67 / 4,35 / 3,335 |

## Puerta, cláusula a cláusula (sin moverla)

1. completo ≤4,20: **no** (4,498).
2. supera mejor solo ≥0,03 (sí, 0,241) y constante ≥0,50: **no**
   (0,429).
3. bytes ≤4096 y materializado ≤65536: **sí** (3.765; 26.624).
4. ablaciones pagan: **no** — sin símbolos +0,262 y sin copia
   +0,241 pagan, pero sin vectores +0,000: los vectores no pagan.
5. controles: revuelto +0,626 y aleatorio +0,919 sobre completo,
   sí; constante 4,927 frente al ancla citada 4,85 difiere 0,077
   (>0,05 declarado): diferencia de protocolo declarada — aquí se
   predice cada byte retenido con contexto que puede cruzar el corte
   y suavizado unigrama distinto al de leer-datos. Cláusula **no**
   tal como se declaró.
PARCIAL por la definición declarada: completo ≤4,60 y ≥0,25 sobre
constante. La forma sí paga algo: mezcla elegida 4,498 frente a
uniforme 4,579. Y unir paga: completo supera a la mejor pieza sola
en 0,241 bpb a igual artefacto.

## Incidente declarado

La primera corrida dio bpb negativos: bug del instrumento en
`component_p` (`np.add.at` sobre la transpuesta sumaba la masa del
nivel 2 en ejes equivocados, p>1). Detectado por la imposibilidad
física del resultado, corregido sin tocar puerta, diseño ni
umbrales, y repetida la corrida completa (2,3 s; la primera tardó
419 s por contención y conteo de contextos sin vectorizar, también
optimizado con desempate lexicográfico del top-96 declarado aquí).
La primera corrida no cuenta como medición.

## Lectura y siguiente pieza propuesta (sin encolar)

El artefacto único existe y la unión símbolos+copia+forma paga
0,241 bpb sobre la mejor pieza; el hueco medido es el vector: dim 4
SVD-PMI solo llega a 4,838 y la mezcla lo apaga. Frente a las
referencias, 4,498 queda lejos del backprop 3,67 y de copia3 3,335
(que no viaja): a 4 KB que viajan, la copia memorizada top-96 es
débil y el símbolo K=16 grueso. Siguiente pieza con puerta, nada
encolado: vectores que paguen —dim mayor con presupuesto reasignado
declarado y/o ridge de rango bajo en forma cerrada contexto→byte—
con la misma puerta (completo ≤4,20, cada ablación paga ≥0,01,
controles), o reasignar bytes de vectores a más copia/símbolos si
el vector sigue sin pagar. Evidencia: `PLAN.md`, `experiment.py`,
`results.json`, `nanowsp.bin` (3.765 B), `mcp_validate.json`,
`MCP-PROPUESTA.md` en este scratch.
