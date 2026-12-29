# Veracidad y geometría: muchas pruebas (2026-12-29)

Antonio: «haz pruebas, muchas. Comprobemos empíricamente lo que
dices». Lo dicho: la veracidad no es encontrar correlación en
una estructura geométrica compleja (pareidolia); es estructura
que predice lo no visto (sellado) y sobrevive al barajado.

**Veredicto: principal NEGATIVO 6/8 honesto; POSITIVO 8/8 tras
retorno y corrección** (puerta de corrección declarada antes en
PLAN-CORRECCION.md, MCP `validate_plan` 17/17 en ambas puertas,
antes de medir; ronda 187 intacta, nada encolado, sin push;
determinismo repetido idéntico salvo cpu_seconds).

## Cuántas pruebas

20 semillas × 9 pretendientes = 180 juicios, más 20.000
estructuras geométricas aleatorias puntuadas (500 × 2 mundos ×
20 semillas), 20 dibujos sin ley y 40 ajustes numéricos
elaborados. Cada pretendiente juzgado por criterio A
(correlación/complejidad en vida) y criterio B (veracidad:
sellado ≥ 90% y caída al barajar ≥ 50 puntos).

## Cifras (medias 20 semillas, azar 8,33%)

| Pretendiente | Vida | Sellado |
|---|---|---|
| Símbolo ley simple (32 B) | 98,2% | **100,0%** |
| Su barajado | — | 8,9% |
| Constante | — | 7,7% |
| Forma compleja verdadera | 98,1% | **100,0%** |
| Forma simple equivocada sobre ley compleja | 34,1% | 27,2% |
| Tabla memorizada sin ley (4608 B) | **99,5%** | 8,3% |
| Símbolo elaborado sin ley (168 B) | 18,1% | 8,5% |
| Mejor de 500 aleatorias sin ley | 10,4% | 8,1% |
| Mejor de 500 aleatorias con ley | 12,9% | 12,6% |
| Marca espuria (sesgo muestreo) | 80,0% | 8,5% |
| Símbolo sobre vida sesgada | — | **100,0%** |
| Fourier 15 armónicos sobre ruido | corr 0,886 | R² −0,81 |
| Fourier sobre sin(2πx) | corr 0,999 | R² 0,991 |
| Dibujo receta con ley | — | error 0,0 mm |
| Dibujo receta sin ley | error vida 13,7 mm | error sellado 15,9 mm |

Rechazo fuera de mundo 100%.

## Falsa veracidad

- Criterio A (correlación/complejidad): declara 120, de ellos
  **40 falsos** (tabla sin ley y Fourier ruido, 2 por semilla),
  falsa veracidad 33,3%.
- Criterio B (sellado + barajado): declara 80, **0 falsos**,
  falsa veracidad 0%; declara el símbolo verdadero 20/20.

## Lectura fácil

La correlación compleja miente de tres maneras medidas:
memorizar (99,5% en vida, azar en sellado), sesgo de muestreo
(80% → 8,5%) y ajuste elaborado sobre ruido (corr 0,886,
R² sellado negativo). La complejidad solo paga cuando es la
ley: forma compleja verdadera 100%, forma equivocada 27,2%.
Buscar entre 500 estructuras no fabrica veracidad: la mejor en
vida sella al azar. Lo que distingue verdadero de pareidolia
no es lo elaborada que sea la estructura ni lo bien que encaje
lo visto: es predecir lo sellado y caer al barajar.

## Honestidad y límites

Principal NEGATIVO 6/8: cláusula 7 falló por diseño de medida
(Fourier con puntos aleatorios mal condicionado, R² sellado
catastrófico incluso con ley) y la 8 porque el porcentaje de
falsa veracidad de A (38,4%) depende de la mezcla de
pretendientes; corrección declarada antes: rejilla uniforme y
falsos por semilla. Mundos con ley discreta construida por
nosotros; veracidad operativa de predicción, no verdad
filosófica; forma compleja dentro de familia conocida; dibujo
con ley error 0 por construcción de la receta en rejilla.
Extrapolar a LLM real es hipótesis: siguiente pieza sin
encolar, aplicar criterio B como puerta con sonda sellada en
artefacto real.

Fricción MCP: ninguna nueva; validate_plan exigió las frases
literales de bytes/sin_push/nada_encolado en la corrección,
añadidas antes de medir.
