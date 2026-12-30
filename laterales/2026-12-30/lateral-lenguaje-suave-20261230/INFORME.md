# Lenguaje suave: lectura posterior sobre familias (2026-12-30)

Antonio siguiente, objetivo WSP-Lang+MCP 1.0, retorno y
correccion desde integrado real PARCIAL. Todo con MCP
(`validate_plan` 17/17 antes de medir en plan y en cada
correccion, mas `server_info` y `round_status`; ronda 187
intacta, nada encolado, sin push ni commit). Puerta en
PLAN.md, la misma del integrado real, nunca movida.

## Facil

Leer suave ayuda un poco, no resucita la ley. En vez de
meter cada palabra en una sola familia, el motor reparte
su duda entre las 12 y responde la salida mas probable
integrando la duda de las dos palabras. Con la
temperatura calibrada solo viviendo, sube sobre el corte
duro: nivel1 37,64 -> 38,21%, profundidad3 38,10 ->
39,43%, I 41,1 -> 42,0. Pero la puerta pide 55% y 45%:
veredicto PARCIAL, no positivo. La duda bien repartida
no crea la informacion que la compresion ya perdio.

## Serie retorno y correccion (misma puerta siempre)

| Pieza | Nivel1 | Prof2 | Prof3 | Revuelto prof3 | Frec. prof3 | I | Veredicto |
|---|---:|---:|---:|---:|---:|---:|---|
| duro previo (parcial) | 37,64 | 37,92 | 38,10 | 11,42 | 17,20 | 41,1 | PARCIAL |
| principal tau mediana | 36,77 | 37,84 | 37,76 | 12,42 | 17,20 | 39,0 | NEGATIVO |
| c1 tau calibrado vida | 36,77 | 37,84 | 37,76 | 12,10 | 17,20 | 39,5 | NEGATIVO, con defecto |
| c2 familias EM suaves | 31,74 | 31,05 | 30,27 | 12,71 | 17,26 | 26,7 | NEGATIVO |
| c3 descubrimiento suave | 34,33 | 35,10 | 34,93 | 13,31 | 16,82 | 33,3 | NEGATIVO |
| c4 c1 defecto arreglado | **38,21** | **39,01** | **39,43** | 12,10 | 17,20 | **42,0** | **PARCIAL** |

Enmascarada sellada 40,25% contra revuelto 15,35%,
frecuencia 12,80%, constante 11,70% en la mejor pieza;
pureza MAP 66,81%, masa posterior en familia verdadera
48,14%, coste 3,09 B/palabra, bytes enteros 650,2,
hechos vividos, excepciones y abstencion 100%,
determinismo identico, 10 semillas, 945 frases reales.

Defecto declarado: en c1 el brazo B leia la posterior
sin calibrar por un valor por defecto ligado en Python;
su cifra queda como medida con defecto anotado. C4 es
c1 con solo ese arreglo y es la primera lectura suave
calibrada de verdad.

## Lo aprendido, medido

1. Tau por mediana es demasiado caliente: masa en
   familia verdadera 32,95% y la ley cae bajo el duro.
2. Calibrar tau en vida (multiplicador medio 0,514 de
   la rejilla declarada) sube masa a 48,14% y, leida de
   verdad, gana +0,57 nivel1 y +1,33 profundidad3 sobre
   el duro, con 1 byte mas.
3. Familias EM suaves afilan la masa a 66,36% pero el
   descubrimiento empeora (vida 37,84 -> 32,83%) y la
   ley cae a 31,74%: posterior afilada no es posterior
   verdadera.
4. Descubrir maximizando masa esperada empeora el
   argmax sellado (34,33%): masa y acierto no son lo
   mismo.
5. Cuello confirmado: informacion de familia perdida al
   comprimir el codigo real (pureza 66,81%). Repartir la
   duda recupera ~1 punto; no cruza 55/45. Siguiente sin
   encolar: corpus mayor, o anotar familia descubierta
   por palabra pagando sus bytes, o ley que no dependa
   de familia dura; la cadena elige.

## Limite honesto

Ley depende del grupo del codigo real sin comprimir,
forma declarada; corpus real pero pequeno y tecnico;
hecho tipo capital sin contexto; palabra nueva sin vida
se rechaza. No es espanol abierto todavia.

Ficheros: PLAN.md y PLAN-CORRECCION*.md, experiment*.py,
results*.json, mcp_validate*.py/.json, MCP-PROPUESTA.md.
