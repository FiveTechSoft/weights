# Lateral códigos por capas en pesos reales (2026-12-26): NEGATIVO en la puerta literal

Aprobada por Antonio («Ok, adelante con las tres»). Fuera de la cadena,
ronda 187 intacta, sin commit ni push, repo weights intacto. Puerta
declarada en `PLAN.md` antes de medir y validada con el MCP real por
stdio, `validate_plan kind='lateral'` **17/17** (`mcp_validate.json`);
también `model_summary` y `model_diff` ejercitados sobre el modelo
real. Evidencia: `experiment.py`, `results.json`. CPU 232 s (máquina
compartida con los otros dos agentes).

## Diseño

Qwen2.5-0.5B local (24 capas, hidden 896, 494.032.768 parámetros según
`model_summary` del MCP; embedding 27,6% de los parámetros), solo
lectura/inferencia CPU float32, sin entrenar ni descargar nada. Alias
definidos por sinonimia humana escrita a mano en el plan, sin mirar
activaciones ni salidas del modelo (sin circularidad): 12 grupos × 3
adjetivos sinónimos, 6 prefijos neutros, 216 secuencias; ningún
contexto se usó para definir los alias. 35/36 palabras son un solo
token; `gloomy`, dos (último subtoken, como se declaró).

Métrica primaria: recuperación 12-vías de vecino alias entre prefijos
distintos, candidatos emparejados por contexto (una ocurrencia por
grupo, todas en el mismo prefijo candidato), representaciones
centradas por prefijo; 1080 ensayos por capa; azar 8,3%. Curva
completa embedding (0) a capa 24.

## Curva por capa (accuracy %, centrada)

| capa | 0 emb | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 86,1 | 80,9 | 82,8 | 82,7 | 88,0 | 89,3 | 88,9 | 89,4 | 89,6 | 89,4 | 90,3 | **90,4** | 89,9 |

| capa | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 88,8 | 89,1 | 86,7 | 84,1 | 83,2 | 83,8 | 84,1 | 81,9 | 78,1 | 74,5 | 73,9 | 57,8 |

Sin centrar (secundaria): embedding 84,3%, pico 86,9% en capas 8–9,
capa 24: 36,4%. Brecha de similitud alias−no-alias (secundaria):
0,355 en embedding, pico 0,463 en capa 8, media alta 0,359 — supera
el umbral secundario declarado (≥0,10) pero apenas crece sobre el
embedding.

Controles: pesos aleatorios misma arquitectura, capa alta 9,0%
(azar; embedding aleatorio 18,1% por identidad de token en el
centrado); constante 8,3%; revuelto capa alta 12,2%; pieza apagada
reproduce el embedding cifra a cifra; `model_diff` del modelo contra
sí mismo: 0 tensores cambiados de 290.

## Puerta literal: NEGATIVO (4/6 cláusulas)

1. Capa alta (media 20–24) 73,3% ≥ 90%: **no**.
2. Crecimiento sobre embedding −12,9 puntos ≥ 20: **no**.
3. Real − aleatorio en capa alta +64,3 puntos ≥ 30: sí.
4. Constante 8,3% ≤ 10% y revuelto 12,2% ≤ 15%: sí.
5. Pieza apagada cifra a cifra: sí.
6. Tabla nominal 36 B ≤ 4096: sí (referencia, no artefacto usable).

No es PARCIAL según lo declarado: la capa alta no llega a 90% y el
crecimiento es negativo. Puerta no movida tras medir; sin incidentes.

## Lectura honesta

El símbolo no nace subiendo capas en este modelo, al menos no el de
sinonimia: **ya viene en el diccionario**. El embedding solo recupera
el alias el 86,1% de las veces; las capas medias elaboran un poco más
(pico 90,4% en la capa 11, brecha de similitud máxima en la 8) y las
capas altas lo deshacen (57,8% en la 24): arriba la representación se
especializa en predecir el siguiente token concreto en ese contexto,
no en guardar la clase intercambiable. La equivalencia simple
«elaboración = subir capas» se debilita donde importa, tal como la
puerta preveía: en el LLM real la elaboración del alias ocurrió
durante el entrenamiento y quedó anotada sobre todo en el embedding
(27,6% de los parámetros) y en las capas medias; el residual conserva
lo concreto y lo simbólico mezclados, y la cima vuelve a lo concreto
(logits contra el diccionario).

Esto no refuta nuestra elaboración viviendo (99,8%, 113 B): nuestro
organismo parte de símbolos sin significado y debe elaborar el
código; el LLM parte de un diccionario ya elaborado por entrenamiento
caro. La diferencia es dónde se pagó la elaboración. Para wsplang la
lección es precisa: si el símbolo ya está en el embedding, compilar
forma + elaborar residuo tiene que producir también ese diccionario
elaborado, no darlo por supuesto; y las capas medias, no la cima,
son el peldaño simbólico a imitar.

## Límites

Un modelo pequeño (0,5B), alias de sinonimia definidos por nosotros
(polisemia: hard, bright, tough), prefijos neutros que no encajan
igual con todos los adjetivos, longitud/frecuencia no emparejadas,
correlación representacional, no mecanismo causal; centrado por
prefijo es elección de análisis declarada (sin centrar, la forma de
la curva es la misma y más baja). No demuestra nada sobre nanoWSP ni
sobre modelos grandes, donde el reparto embedding/capas puede diferir.

## MCP

Uso real por stdio: `validate_plan` 17/17 tras añadir checkpoint y
umbral secundario que el propio MCP exigió; `model_summary` reveló
290 tensores BF16, 494 M parámetros, embedding 27,6% y normas que
crecen con la profundidad; `model_diff` contra sí mismo, 0 cambiados
(pieza apagada de pesos). Lo que reveló el uso: `validate_plan` no
exige declarar anti-circularidad (alias definidos sin mirar el
modelo), control de forma sin contenido (pesos aleatorios misma
arquitectura) ni curva por capa frente a punto único en laterales
sobre modelos reales. Propuesta en `MCP-PROPUESTA.md`, servidor no
tocado.

## Siguiente pieza propuesta (sin encolar)

Medir dónde vive la elaboración que falta: alias definidos por
intercambiabilidad en continuaciones (no sinonimia de diccionario) y
representación en la posición siguiente al objetivo, o ablación
causal por capas (sustituir la representación del alias por la de su
sinónimo en capa k y medir si la continuación se conserva). Nada
encolado en la cadena.
