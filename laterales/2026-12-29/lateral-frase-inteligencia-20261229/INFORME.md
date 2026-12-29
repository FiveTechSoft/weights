# Frase e inteligencia, en paralelo en el nano (2026-12-29)

Antonio: escribe una frase, mide su inteligencia, elabórala
aumentándola, en paralelo en el LLM con nuestro MCP.
**POSITIVO 6/6**, todo con MCP (`validate_plan` 17/17 antes
de medir, más `server_info` y `round_status`; ronda 187
intacta, nada encolado, sin push). I = (OOD sellado% −
revuelto%) / bytes × 1000, 10 semillas, determinismo exacto.

## La frase, peldaño a peldaño (semilla 0, exactas)

- **F0** (42 B): «Dos símbolos y un contexto dan una clase.»
- **F1** (168 B): F0 + «Valores de s0 a s47:
  0,8,9,0,5,5,3,3,1,7,11,11,11,1,10,2,5,6,3,2,11,0,2,1,9,7,
  9,4,8,10,10,1,8,4,2,10,3,9,5,7,4,6,7,8,4,0,6,6.»
- **F2** (210 B): F1 + «La relación es clase=(v[x]+v[y]) mod 12.»
- **F3** (215 B): F1 + «La relación es
  clase=(v[x]+(1+z)v[y]) mod 12.»
- **F4** (266 B): F3 + «Y componiendo dos parejas,
  clase2=(c1+2c2) mod 12.»
- **F5** (540 B): F4 + adorno poético redundante.
- **Contraejemplo** (976 B): poesía elaborada sobre símbolos
  y clases, sin valores ni ley.

| Peldaño | Bytes | OOD sellado | Revuelto | I |
|---|---:|---:|---:|---:|
| F0 simple | 42 | 8,12% | 8,12% | 0 |
| F1 datos sin relación | 168 | 8,12% | 8,12% | 0 |
| F2 relación sin contexto | 210 | 36,98% | 8,31% | 136,5 |
| F3 relación con contexto | 215 | **100,0%** | 8,93% | **423,6** |
| F4 + composición (nivel 2) | 266 | **100,0%** | 8,71% | 343,2 |
| F5 elaborada redundante | 540 | 100,0% | 8,23% | 169,9 |
| Contraejemplo sin ley | 976 | 8,12% | 8,12% | 0 |

Fácil: la frase no se vuelve inteligente por crecer ni por
adornarse —F1 cuadruplica bytes y sigue en azar; el poema
de 976 B, azar—. Salta cuando cada elaboración añade una
relación que implica lo no preguntado: relación parcial
36,98%, con contexto 100%, composición abre el nivel 2
(F3 ahí: 8,13%). Elaborar sin relación nueva (F5) no gana
nada y parte I por la mitad. Rechazo fuera de mundo 100%.

## En paralelo, el nano (misma escalera, misma I)

| Peldaño | Bytes | OOD sellado | Revuelto | I |
|---|---:|---:|---:|---:|
| N0 tabla memorizada | 4608 | 8,14% | 8,14% | 0 |
| N1 símbolo sin contexto | 28 | 31,26% | 8,35% | 818,2 |
| N2 símbolo + contexto | 32 | **100,0%** | 9,09% | **2840,9** |
| N3 + composición (nivel 2) | 104 | 98,19% | 6,90% | 877,8 |

El paralelo es exacto en forma: datos/tabla I=0, relación
parcial ~31-37%, relación con contexto 100%, composición
abre el nivel 2. La diferencia honesta: el nano descubre
los valores desde 2400 experiencias y los guarda en 32 B;
la frase los lleva escritos en 215 B y la ley se la dimos
nosotros. Por eso I del nano es 6,7× la de la frase: misma
inteligencia deducida, menos bytes que viajan.

## Límites

Inteligencia definida por nosotros para este mundo con ley,
no de una frase en general; lector con formato dado; la ley
de la frase escrita por nosotros, no descubierta por ella;
contraejemplo más largo que F3 por construcción del poema
base (976 B), declarado. Siguiente sin encolar: que el
propio nano elabore la frase y se juzgue sellada.

Ficheros: PLAN.md, experiment.py, mcp_validate.py/.json,
results.json (con las frases exactas de la semilla 0).
