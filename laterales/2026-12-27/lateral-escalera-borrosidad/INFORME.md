# Lateral escalera nivel 2 con borrosidad y contexto observable — informe (2026-12-27)

Orden de Antonio: «Lanza las tres en paralelo» (pieza 3 de 3). Fuera de
la cadena, ronda 187 intacta, sin commit ni push, nada encolado. Puerta
declarada en `PLAN.md` antes de medir y validada con el MCP real por
stdio, `validate_plan kind='lateral'`: **17/17** (`mcp_validate.json`).
Checkpoint: `results.json`. CPU 1414 s (contención con las otras dos
laterales en paralelo; declarado, puerta sin mover).

## Veredicto: PARCIAL

Cláusulas: 1 ancla L0 ✓, 2 contexto observable ✓, 3 ambigüedad
invisible ✗, 4 bytes/dolores ✗ (solo por dolores Q25), 5 controles ✓.
PARCIAL por la definición declarada: L0 ≥ 90%, controles en verde y
C2 ≥ 70% (de hecho 97,4%).

## Cifras (media 20 semillas, nivel 2 retenido OOD, 2000 cuádruplas)

| Nivel | Candidato C | mín | Nivel 1 de C | Techo/dada | Sin contexto | Dura H | Sin nivel 1 E | Tabla A |
|---|---|---|---|---|---|---|---|---|
| L0 exacto | **99,2%** | 97,9 | 99,7% | 100,0 | — | 99,4% | 18,3% | 8,3% |
| Q10 invisible | 51,4% | 46,9 | 77,0% | 67,6 | — | 35,8% | 11,6% | 8,5% |
| Q25 invisible | 15,6% | 14,0 | 44,8% | 35,9 | — | 9,3% | 9,2% | 8,3% |
| Q40 invisible | 9,1% | 8,3 | 17,7% | 21,3 | — | 8,7% | 8,7% | 8,3% |
| C1 contexto mitad | **98,2%** | 95,6 | 99,3% | 99,3 | 30,7% | 15,6% | 10,9% | 8,5% |
| C2 remapeo total | **97,4%** | 78,7 | 98,9% | 99,5 | 13,0% | 10,3% | 10,0% | 8,3% |

Bytes que viajan: C 912 B (L0/Q) y 1008 B (C1/C2) = nivel 1 top-2
(624/720 B) + tabla nivel 2 top-2 (288 B); tabla A ≈4215 B. Dolores
C: L0 0,8, C1 1,8, C2 2,6 por 100; Q10 48,6 (techo 32,4), Q25 84,4
(techo 64,1), Q40 90,9 (techo 78,7). Controles: constante 8,3–8,5%,
revuelto C 8,4% en C2 y 8,3% en Q25, pieza apagada = tabla cifra a
cifra en los 6 niveles y 20 semillas, estructura dada 99,3/99,5% en
C1/C2. Vida: 1200 + 1200 experiencias para todos los brazos.

## Lectura

- **Con contexto observable, el segundo peldaño sobrevive casi entero**:
  C1 98,2% y C2 97,4% frente a estructura dada 99,3/99,5%. El contexto
  aporta +67,5 puntos en C1 y +84,4 en C2 frente a la misma escalera
  sin contexto; anotar duda aporta +82,6/+87,1 frente a la escalera
  dura, que colapsa (15,6/10,3%) porque el símbolo duro fragmenta
  (34–45 códigos descubiertos frente a 12,1 en L0). Componer no
  destruye lo que el nivel 1 elaboró si la duda viaja como
  distribución: nivel 1 98,9% → nivel 2 97,4% en C2.
- **Con ambigüedad invisible, el error se compone y colapsa antes que
  el techo**: Q10 candidato 51,4% frente a techo 67,6% (hueco 16,2
  puntos; la puerta pedía ≤10), Q25 15,6% frente a 35,9% (hueco 20,3;
  pedía ≤15), Q40 9,1% ≈ azar frente a techo 21,3%. El nivel 1 solo ya
  estaba a 4,1/12,0 puntos de su techo en Q10/Q25 (anotar duda); al
  componer dos reducciones por encuentro el hueco se multiplica, no se
  suma. Aun así el candidato supera con mucho a dura (35,8/9,3%),
  sin-nivel-1 y tabla en Q10/Q25: degrada, no desaparece, hasta Q25;
  en Q40 ya no queda señal aprovechable a esta vida.
- Ancla L0 reproduce la escalera exacta: 99,2%/912 B (antes
  99,8%/185 B con símbolo duro; aquí se pagan los bytes de anotar duda,
  624 B de nivel 1, que en L0 no hacen falta y en C2 lo son todo).
- Mínimo por semilla en C2: 78,7% (una semilla con óptimo local EM en
  nivel 1, cuyo mínimo fue 90,5%): la media esconde ese riesgo, se
  reporta.

## Límites honestos

Forma factorizada dada en ambos niveles (sesgo de arquitectura que
encaja con el mundo); contexto como bit limpio compartido por el
encuentro completo y un único secundario por símbolo, lejos del
lenguaje; inferencia fuerte B5 con coste CPU no cobrado en
experiencias; bytes de nivel 2 top-2 truncan parte de la duda anotada;
una sola vida (1200+1200), no se midió si más vida cierra el hueco Q10
como hizo en nivel 1. No demuestra lenguaje, escala ni tercer peldaño.

## Siguiente pieza propuesta (sin encolar)

Curva vida × ambigüedad en la escalera: Q10/Q25 con fase 1 de
4800/19200 experiencias (la inferencia fuerte ya sustituyó vida en
nivel 1; ¿cierra el hueco compuesto de 16,2/20,3 puntos o el techo
compuesto exige otra representación?), misma puerta de hueco frente a
techo, y tercer peldaño en C2 para ver si la supervivencia con contexto
se mantiene al componer otra vez. Nada encolado en la cadena; la cadena
elige.
