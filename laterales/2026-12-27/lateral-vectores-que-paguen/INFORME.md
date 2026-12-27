# Vectores que paguen en el artefacto único nanoWSP (2026-12-27)

Orden de Antonio: «Usa agentes y exploralo». Lateral fuera de la
cadena, ronda 187 intacta, sin commit ni push, repo weights intacto,
nada encolado. Puerta declarada antes de medir en `PLAN.md`, validada
MCP real por stdio `validate_plan kind='lateral'`: 17/17
(`mcp_validate.json`).

## Veredicto en una frase

**PARCIAL, 4/5 cláusulas — y los vectores por fin pagan, mucho.**
Con dim 8 y factores separados contexto/candidato (A=U·√S, B=V·√S,
SVD-PMI sin backprop), solo_vectores baja de 4,838 a **4,174 bpb**,
la mezcla de validación les da peso **0,8**, quitarlos empeora
**+0,326 bpb**, y el artefacto único de **4.078 B** llega a
**4,1275 bpb**, cruzando la cláusula ≤4,20 que el antecedente no
cruzó (4,498). Falla solo la cláusula 4 completa: la copia, reducida
a top-40 para financiar los vectores, recibió peso 0,0 en validación
y su ablación no empeora (+0,000 < 0,005). No es un LLM de verdad.

Símil: antes el mapa de parecidos usaba la misma cara para quien mira
y para lo mirado, a dim 4, y no guiaba. Ahora quien mira y lo mirado
tienen vectores propios a dim 8: el mapa guía el 80% del camino y la
mochila cruza la puerta de bpb; quien sobra ahora es la memoria de
frases memorizadas, recortada para pagar el mapa.

## Qué cambió (declarado antes de medir)

Dim 4→8; embedding único → factores separados A/B; copia top-96→
top-40 y almacenamiento solo del vocabulario presente (131 bytes)
para financiarlo dentro de ≤4096 B; emisión byte|símbolo derivada
del unigrama; perfil de contexto elegido en validación de familia
declarada: ganó (1,0,0,0), solo el byte previo — el vector es en
esencia un bigrama de rango 8 bien escrito. Mezcla en validación:
vectores 0,8 / símbolos 0,2 / copia 0,0 / unigrama 0,0, escala 1,0.
Nada ajustado sobre retenido.

## Medición: texto retenido WSP-LANG.md 80/20, bits/byte

| brazo | bpb retenido | antecedente |
|---|---|---|
| **completo (4.078 B)** | **4,1275** | 4,498 (3.765 B) |
| solo_vectores | 4,1744 | 4,838 |
| solo_símbolos | 4,4538 | 4,739 |
| solo_copia | 4,8092 | 4,760 (top-96) |
| constante/unigrama | 4,9271 | 4,927 |
| sin_vectores | 4,4538 (+0,326) | 4,498 (+0,000) |
| sin_símbolos | 4,1744 (+0,047) | 4,760 |
| sin_copia | 4,1275 (+0,000) | 4,739 |
| sin_forma uniforme | 4,2960 | 4,579 |
| control revuelto | 4,9451 | 5,124 |
| pesos aleatorios | 7,5732 | 5,418 |
| referencias: backprop MLP / copia3 índice efímero | 3,67 / 3,335 | — |

Materializado aprox. 31.104 B. Validación interna 3,9295 bpb frente
a 4,1275 retenido: deriva dentro del propio fichero, declarada.

## Puerta, cláusula a cláusula (sin moverla)

1. completo ≤4,20: **sí** (4,1275; antecedente no).
2. supera mejor solo ≥0,03 (sí, 0,047) y constante ≥0,50 (sí,
   0,800): **sí**.
3. bytes ≤4096 y materializado ≤65536: **sí** (4.078; 31.104).
4. ablaciones pagan: **no** — vectores +0,326 y símbolos +0,047
   pagan de sobra, copia +0,000 no paga (peso 0,0 en validación).
5. controles: revuelto +0,818 y aleatorio +3,446 sobre completo,
   constante en el ancla 4,927: **sí**.
PARCIAL por la definición declarada. La forma paga: mezcla elegida
4,1275 frente a uniforme 4,2960.

## Lectura y siguiente pieza (sin encolar)

Escribir vectores en miniatura ya no es el hueco: factores separados
de rango bajo sin backprop pagan 0,326 bpb de ablación y cruzan la
puerta de bpb a 4 KB que viajan. El hueco se movió: la copia que
viaja no paga a top-40, y 4,1275 sigue lejos del backprop 3,67 y de
copia3 3,335 (índice que no viaja). Siguiente pieza con puerta, nada
encolado: reasignar los bytes de la copia a vectores dim mayor o a
contexto de dos bytes con factores por posición (trigrama de rango
bajo), misma puerta exigiendo que cada pieza presente pague; o
retirar la copia del artefacto y declarar artefacto de dos piezas.
Evidencia: `PLAN.md`, `experiment.py`, `results.json`, `nanowsp2.bin`
(4.078 B), `mcp_validate.json`, `MCP-PROPUESTA.md` en este scratch.
