# Lenguaje abierto, pieza 2: primitivas descubiertas desde residuos

Antonio, 2026-12-30 04:46 CET: plan para mejorar el lenguaje
abierto. Todo con MCP (`validate_plan` 17/17 antes de medir,
más `server_info` y `round_status` de solo lectura; ronda 187
intacta, nada encolado, sin push ni commit).

## Fácil

Ayer el aprendiz inventaba la forma, pero las piezas
—min, max, productos— se las dábamos nosotros en una
gramática. Hoy ni eso: la ley esconde una primitiva que no
está en la gramática, y el aprendiz la descubre mirando los
residuos de las frases vividas. Símil: nadie le dice «hay
tres familias de palabras»; él ve que ciertas palabras se
comportan igual frente a todas las demás y les pone el mismo
color. Ese color nuevo es la primitiva descubierta.

## Cómo

120 palabras españolas con código oculto 0..12 permutado por
semilla (el significado no ayuda), 800 frases vividas
«a con b en contexto z da y», 1,5% de pares excepción.
Dos leyes con primitivas fuera de la gramática declarada:

- L1: `y = xa + 2*xb + 2*z + 6*I(xa mod 3 == xb mod 3)`
  (igualdad de clase módulo 3).
- L2: `y = 2*xa + xb + 3*z + 8*I(xa>=7 y xb>=7) - 4*I(xa<3)`
  (umbrales con conjunción).

Descubridor: ajusta la base lineal entera que más frases
exactas explica, construye la matriz de residuos por celda
de códigos, agrupa valores con el mismo perfil de residuo
(partición nueva) en filas y columnas, y guarda la tabla de
bloques grupo×grupo. Anota las excepciones vividas.
Puerta declarada antes en `PLAN.md`, sin moverla; no hizo
falta retorno y corrección: cruzó a la primera.

## Resultados (medias de 10 semillas por ley, sellado)

| Ley | Gramática dada | Descubridor | Revuelto | Tabla/constante | Primitiva exacta | Bytes | I |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 módulo 3 | 29,56% | **98,49%** | 3,80% | 3,86% | 90% semillas | 116,1 | 825,2 |
| L2 umbrales | 29,74% | **98,53%** | 3,08% | 3,75% | 100% semillas | 113,6 | 848,2 |

- **POSITIVO 5/5**: gramática dada ≤70 (29,6/29,7, el muro
  es real), descubridor ≥95 en el techo ~98,5 que dejan las
  excepciones nunca vividas, primitiva coincidente con la
  verdadera salvo renombrar grupos en ≥80% de semillas
  (90/100), excepciones re-preguntadas con z nuevo 100%,
  composición nunca vivida profundidad 2: 99,98/100%,
  profundidad 3: 99,79/100%, controles ≤20.
- Lo descubierto, literal: en L1 la partición
  `[0,1,2,0,1,2,0,1,2,0,1,2,0]` en filas y columnas con
  bloques +6 en la diagonal —la igualdad módulo 3, sin que
  nadie la nombrara—; en L2 filas `{<3, 3-6, >=7}` y
  columnas `{<7, >=7}` con bloques -4/0/+8 —los umbrales—.
- Honesto en el fallo: en 1 de 10 semillas de L1 el código 5
  quedó como grupo propio (perfil ruidoso); aun así la tabla
  de bloques dedujo 98,5% sellado. La primitiva salió
  partida, no falsa.
- Alcance nivel 1: ~251/256 preguntas deducibles por byte;
  profundidad 2: ~1,44e7 combinaciones/byte. Determinismo
  repetido idéntico salvo CPU (~22 s).

## Límite honesto

El aprendiz sí recibe los códigos numéricos atados por sondas
de una palabra y la idea genérica de agrupar por perfiles
iguales: descubre *qué* partición, no que existen
particiones. Frases plantilla sobre 120 palabras con
significado permutado: no es español abierto todavía.
Siguiente pieza del plan, sin encolar: códigos atados desde
frases reales sin sondas (pieza 1 en curso en paralelo) y
primitivas sobre rasgos de palabra, no sobre códigos dados.

Ficheros: `PLAN.md`, `experiment.py`, `results.json`,
`mcp_validate.py`, `mcp_validate.json`.
