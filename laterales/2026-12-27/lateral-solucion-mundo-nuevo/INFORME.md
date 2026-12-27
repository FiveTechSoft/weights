# Lateral solución mundo nuevo (2026-12-27): POSITIVO 7/7 — el cuello era el mundo

Orden de Antonio 2026-12-27 14:36 CET: «Lanza agentes que exploren
posibles soluciones». Pieza 2 de 3: cambiar el mundo, no la acción.
Fuera de la cadena, ronda 187 intacta, sin commit ni push, repo sin
tocar. Puerta declarada en `PLAN.md` antes de medir y validada con el
MCP real por stdio, `validate_plan kind='lateral'` **17/17**
(`mcp_validate.json`). Evidencia: `experiment.py`, `results.json`.
CPU 2,1 s.

## Mundos

W1 alias + contexto observable: 48 símbolos, valor oculto Z12 (4 alias
por valor), contexto z∈{0,1} observable, clase (v(x)+(1+z)·v(y)) mod 12,
ley no dada. Vida 1200 experiencias (75% de parejas, ruido 5%),
retenido OOD 576 parejas nunca vividas × 2 contextos = 1152 encuentros
limpios, 20 semillas, misma vida para todos. Supervivencia derivada:
energía 20, comida +1, dolor −3, muerte si ≤0. W2 diagnóstico: misma
vida y retenido, clase = tabla aleatoria por (pareja,z), sin ley de
alias. Azar 8,3%.

## Resultados W1 (media 20 semillas, retenido nunca vivido)

| brazo | accuracy | dolores/100 | supervivencia | bytes |
|---|---|---|---|---|
| base tabla concreta | 8,1% | 91,9 | 0% | 2170 |
| **candidato elaboración** | **93,9%** (mín 88,5%) | **6,1** | **100%** | **207** |
| ablación sin contexto | 53,1% | 46,9 | 0% | — |
| constante | 8,1% | 91,9 | 0% | — |
| revuelto | 8,1% | — | — | — |
| pieza apagada | = base cifra a cifra | — | — | = base |
| estructura dada | 96,6% | 3,4 | 100% | — |

Candidato descubrió 12,9 códigos de media sin dar el número. En W2:
candidato 8,5%, base 8,4% — sin estructura en el mundo, la elaboración
no inventa información (descubrió 47,3 códigos: casi cada símbolo solo,
no hubo intercambiabilidad que agrupar).

## Puerta literal: POSITIVO, 7/7 cláusulas

Candidato 93,9% ≥90% (mín 88,5% ≥80%); +85,9 puntos sobre base (8,1%
≤25%); supervivencia 100% frente a 0%; bytes 207 ≤4096 y ≤2170/2,
dolores 6,1 ≤10; sin contexto 53,1%, 40,8 puntos menos (el contexto
habla y aporta); W2 candidato/base ≤25%; controles limpios, pieza
apagada exacta, estructura dada 96,6% ≥90%. Sin incidentes; ningún
umbral ajustado tras medir.

## Lectura: el cuello era el mundo, no la pieza

La misma elaboración que en la semilla repricaba el trueque
dolores/supervivencia (vetar, escribir y graduar fallaron) aquí crea
información que la base no tiene y la convierte en vida: 0% → 100% de
supervivencia a igual vida y 10× menos bytes. La diferencia no es la
acción, es que W1 contiene alias observables y contexto que desambigua;
la semilla actual (lado×clase) ya había elaborado lo elaborable, y W2
demuestra el otro extremo: sin estructura, nada que elaborar. La
solución explorada: no otra acción sobre la misma información, sino
subir el mundo de la semilla a uno con alias+contexto observables
(kind con alias, estación observable) donde la elaboración pague, con
la puerta entera como no-regresión.

## Límites honestos

- El sesgo de arquitectura (intercambiable = mismo código, forma
  código-pareja×z) encaja con W1 por diseño: se probó que si el mundo
  contiene alias+contexto la pieza paga, no que el lenguaje los traiga
  así de limpios.
- Supervivencia derivada de accuracy con energía declarada, no
  organismo completo: sin herencia, deriva ni hambre real.
- W2 es extremo sin estructura; la semilla real está entre W1 y W2.
- Estructura dada 96,6% (no ~100%): tabla código×código×z aprendida
  de vida ruidosa y escasa por celda; el candidato a 2,7 puntos de
  recibir el símbolo.

## Siguiente pieza propuesta (sin encolar, cadena elige)

Mundo semilla con alias: kind presentado con alias observables y
contexto/estación observable dentro del protocolo del organismo
(herencia y deriva incluidas), elaboración como capa, puerta entera
como no-regresión y cuello dolores/supervivencia medido ahí. Nada
encolado.
