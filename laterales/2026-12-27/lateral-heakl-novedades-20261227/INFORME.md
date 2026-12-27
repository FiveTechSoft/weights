# Heakl en X, 2026-12-27: novedades frente a Looped WSP ya revisado

Enlace traido por Antonio: https://x.com/AhmedHeaklAI/status/2137200914809114957?s=20
El ID (snowflake) fecha el post el 2026-12-27 14:56 UTC / 15:56 CET, dos dias despues del hilo original del 2025-12-25 14:53 UTC revisado a fondo el 26.

## Bloqueo declarado
X no se pudo leer: browser.open rechazo el dominio por politica y no se reintento por otra via. Busqueda web por ID exacto, autor y fecha: sin espejo indexado todavia del post de hoy. No se inventa su contenido. Para leerlo hace falta el navegador en vivo del agente principal o que Antonio pegue el texto/captura.

## Lo verificado por vias independientes (sin novedad de los autores)
- arXiv:2612.41432 sigue en v1 (enviado 24 dic 2026); sin v2.
- Repo mbzuai-oryx/LoopedWSP: commit actual faa5fa4f7fc5c0d82a7a47895ad7521d9cbc40dd, el mismo revisado el 26; licencia MIT, 0 releases. Sin codigo ni pesos nuevos.
- Hugging Face ahmedheakl/LoopedWSP: creado 2026-12-25, MIT; es la misma liberacion ya conocida, no novedad de hoy.
- Por tanto, si el post anuncia algo, aun no tiene respaldo en paper/codigo/pesos nuevos verificables a esta hora; puede ser difusion, respuesta a criticas o anuncio sin artefacto.

## Novedad real alrededor (terceros, 26 dic, no de Heakl)
1. Issue #4 (ahrazzle, 26 dic 05:30 UTC): la atencion del laberinto en FP32 puede ordenar mal el vecino a coordenadas grandes. Posicion (r,c,r2+c2): el hueco de -100 se borra por redondeo; primer empate s=1388, huecos cero s=1648, vecino por encima s=2049. Las tablas liberadas cubren lado <=128. Es decir: la generalizacion a 100.000x100.000 exige float64 o coordenadas relativas; en FP32 el circuito escrito se rompe por precision, no por ley. Cifras del issue, sin replicar aqui; formula y script publicos en el issue.
2. Issue #6 (ChannelMinusOne, 26 dic 13:47 UTC): red del laberinto sin tocar resuelve 127x127 cuyo camino escribe una palabra, 717 pasos/1.435 bucles, exacto celda a celda con su run_grid.py. Confirmacion independiente pequena, ya en la linea de nuestra reproduccion propia 100% 15-121.

## Valoracion para WSP-Lang
- Nada nuevo que cambiar en lo informado el 26: mecanismo positivo, ley escrita no aprendida, tareas duras de autores sin verificar por nosotros.
- El issue FP32 si aporta una leccion medible: un circuito escrito exacto en float64 puede morir en FP32 a escala; la precision es parte de la ley que viaja. Conecta con nuestro pico estrecho (mezcla 0,0001 -> 0%) y con BA-WSC (cuantizacion rompe ediciones dispersas).
- Candidato con puerta, sin encolar: auditoria de precision de bloque escrito. Mismo bloque looped de composicion (160 B, OOD L16-256 exacto) en float64 vs FP32 vs FP16/int8 a escala creciente; puerta: exactitud OOD >=99% y punto fijo identico en la precision declarada, degradacion medida y declarada antes; si FP32 rompe a escala, la descripcion que viaja debe declarar precision minima. Controles constante/barajado/ablacion como en la lateral looped.
- Cadena y ronda 187 intactas, sin commit ni push, nada encolado.

## Actualizacion 2026-12-27 18:34 CET: enlace t.co aportado por Antonio
Antonio pego https://t.co/VuSaktPoLl. Resuelto por fetch siguiendo redireccion: lleva a la pagina alphaXiv de "Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning", publicada 2026-12-25. Es decir, el post de hoy enlaza una resena/resumen alphaXiv del mismo paper arXiv:2612.41432v1 ya revisado a fondo el 26, no un paper, codigo o pesos nuevos. No se afirma el texto del post, que sigue sin leerse directamente.

Contenido alphaXiv, deduplicado: mismas cifras de autores ya conocidas (19.936 pesos, 1.000/1.000 Maze-Hard, entrenado misma arquitectura 0% y 16x mas ancho 0%, mezcla 0,01% aleatoria 100->0, coste 18,71 USD precio lista API / 39 min). Matices editoriales utiles, marcados como de alphaXiv/autores sin replicar aqui:
- LDT 99,8% con ~90x pesos; su mejor checkpoint fue seleccionado en test segun su propio paper.
- Escalera de entrenamiento: 0% desde cero, 45,4% dando Q/K escritos, 97,7% dando toda la atencion, 100% escrito; el 97,7% depende de redondear ocultos cada bucle, sin redondeo 0%. Interpretacion de autores: entrenar aprende la regla de actualizacion si se le da la vecindad correcta, le cuesta la atencion exacta.
- 100.000x100.000: un solo laberinto generado, camino 119.395 pasos, aritmetica 64 bits y atajos computacionales; no es inferencia ordinaria de atencion completa. Prueba formal condicional: embedding de posicion extendido, aritmetica exacta y bucles suficientes, laberintos alcanzables <10^40 celdas. Esto encaja con el issue FP32 de terceros ya anotado.
- Ocho benchmarks mas al 100% son construcciones por tarea con algoritmo conocido, no razonador general.

Valoracion WSP-Lang sin cambio: no hay novedad de autores que incorporar; si acaso, la escalera Q/K->atencion->escrito refuerza nuestra frontera medida hoy (compilar forma conocida paga; escribir sin ley no) y el candidato con puerta ya propuesto de auditoria de precision. Nada encolado, cadena y ronda 187 intactas, sin commit ni push.
