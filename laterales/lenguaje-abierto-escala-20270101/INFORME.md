# Lenguaje abierto y escala: plan por barrios + primera pieza (2027-01-01)

**POSITIVO tras retorno y corrección, todo con MCP** (`validate_plan`
17/17 antes de medir y tras la corrección; `round_status` consistente,
siguiente 188; ronda 187 intacta, nada encolado, sin push ni commit).

## Plan (en PLAN.md)
Ciudad por barrios, cada uno con puerta antes de crecer: 0 leyes en
bytes, 1 hechos en tablas mínimas con abstención, 2 composición entre
barrios (lookup tipado), 3 escala repitiendo el patrón, 4 generación
abierta con juicio ciego. Ningún barrio encolado; entra solo si Antonio
lo lanza.

## Primera pieza implementada y probada (barrio 0 + escala)
Ley verbal española regular descubierta de episodios: el aprendiz extrae
terminaciones por clave tipada (conjugación, persona, tiempo) y compone
raíz + terminación en combinaciones selladas nunca vistas.

- V1 negativa honesta: 100 % sellado a 6/12/24 verbos, 0 % a 3 verbos
  (1 por conjugación: claves selladas nunca vividas, se abstiene).
  Puerta sin mover; diagnóstico: barrio mínimo 2 verbos/conjugación.
- V2 positiva, puerta declarada antes de medir: sellado **100 %** en
  24/48/96/192 combinaciones selladas a 6/12/24/48 verbos; revuelto
  5,2 %, sitio aleatorio 3,1 %, constante 8,3 %, tabla memorizada 0 %.
- Segundo barrio (concordancia adjetivo género x número): 100 % en 22
  sellados; retención verbal 100 % tras añadirlo.
- Escala: bytes del modelo 721 → 1.132 al pasar de 6 a 48 verbos,
  frente a tabla 1.855 → 15.793; ratio 38,9 % → 7,2 %, decreciente.
  La ley casi no crece; la tabla crece lineal. Ahí está la escala.

## Límites honestos
Verbos regulares solamente (irregulares fuera, declarado); estructura
de claves tipadas dada por el diseñador y cargada en bytes;
terminaciones descubiertas de episodios. Es ley en miniatura, no LLM
general ni lenguaje abierto todavía: faltan barrios 1-4.
Siguiente paso con puerta, sin encolar: barrio 1, hechos en tabla
mínima + abstención, compuesto con esta ley.

Staging: `push-lenguaje-abierto-escala-20270101/`, trozo único,
SHA-256 verificado, sin workflows ni `data/nanowsp_key.npz`.
