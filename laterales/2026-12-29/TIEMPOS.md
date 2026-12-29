# Tiempos de construcción de los LLM miniatura (2026-12-29)

Pedido por Antonio el 2026-12-29 10:32 CET: «publica tiempos en los
que tardamos en construir los llms».

## Qué se mide, sin maquillar

Dos tiempos verificables, ninguno inventado:

1. **Reloj de construcción**: desde la marca de tiempo (mtime, hora
   Europe/Madrid) del primer artefacto de la carpeta
   `lateral-*-20261229/` hasta la del `INFORME.md` final. Incluye
   declarar la puerta con MCP, escribir el experimento, ejecutarlo,
   retorno y corrección si lo hubo, y redactar el informe. No incluye
   el pensamiento previo al primer fichero ni el push posterior, así
   que es una cota inferior honesta del trabajo del agente.
2. **CPU del experimento**: suma de los `cpu_seconds` registrados en
   los `results*.json` de la carpeta (principal + corrección cuando
   existen). Es solo el cálculo, sin diseño ni redacción. Donde no se
   registró, se pone «—», no se estima.

Las piezas corrieron a veces en paralelo, así que la suma de relojes
no es el tiempo transcurrido del día.

## Tabla

| # | Pieza (LLM miniatura) | Inicio (CET) | Informe (CET) | Reloj construcción | CPU experimento |
|---:|---|---|---|---:|---:|
| 1 | inteligencia-geometrica | 07:38:11 | 07:39:00 | 0,8 min | 0,48 s |
| 2 | limite-inteligencia | 07:42:51 | 07:43:44 | 0,9 min | 4,91 s |
| 3 | veracidad-geometria | 07:45:31 | 07:47:11 | 1,7 min | 15,04 s |
| 4 | escalera-inteligencia | 07:47:29 | 07:48:08 | 0,6 min | 1,29 s |
| 5 | frase-inteligencia | 07:49:34 | 07:50:25 | 0,9 min | 8,83 s |
| 6 | frases-relaciones | 08:09:49 | 08:10:26 | 0,6 min | 0,09 s |
| 7 | frases-lapida | 08:10:51 | 08:11:38 | 0,8 min | 0,01 s |
| 8 | frases-construyen | 08:14:34 | 08:15:19 | 0,7 min | 0,27 s |
| 9 | inteligencia-areas | 08:17:31 | 08:19:21 | 1,8 min | 19,11 s |
| 10 | hasta-donde | 08:20:36 | 08:22:56 | 2,3 min | 46,71 s |
| 11 | melodia | 08:23:54 | 08:24:24 | 0,5 min | — |
| 12 | melodia-x100 | 08:30:19 | 08:31:00 | 0,7 min | — |
| 13 | frase-melodia | 08:36:13 | 08:36:39 | 0,4 min | — |
| 14 | puente-palabras | 08:56:27 | 08:57:54 | 1,4 min | 0,45 s |
| 15 | puente-grande | 09:52:22 | 09:53:36 | 1,2 min | 1,10 s |
| 16 | puente-arreglo | 09:56:11 | 09:57:44 | 1,5 min | 2,01 s |
| 17 | puente-geometria | 10:05:37 | 10:07:15 | 1,6 min | 0,55 s |
| 18 | geometria-compleja | 10:07:58 | 10:10:52 | 2,9 min | 99,52 s |
| 19 | anadir-forma | 10:14:12 | 10:15:07 | 0,9 min | 0,41 s |
| 20 | areas-nuevas | 10:16:22 | 10:16:59 | 0,6 min | 21,53 s |
| 21 | c-vs-modelo | 10:20:06 | 10:21:32 | 1,4 min | 41,94 s |
| 22 | hacia-c | 10:27:25 | 10:28:55 | 1,5 min | — |
| 23 | geometria-descubre | 10:29:48 | 10:30:24 | 0,6 min | — |
| 24 | go-inteligencia | 10:30:48 | 10:31:43 | 0,9 min | — |
| 25 | rubik-inteligencia | 10:31:53 | 10:32:17 | 0,4 min | — |
| 26 | sudoku-inteligencia | 10:31:58 | 10:32:36 | 0,6 min | — |

## Resumen

- Piezas con informe al corte: **26**.
- Reloj de construcción: mediana **0,9 min**, mínimo **0,4 min** (rubik-inteligencia), máximo **2,9 min** (geometria-compleja).
- Suma de relojes (con solapes en paralelo): **28,5 min**.
- CPU registrada en 18 de 26 piezas: suma **264,3 s**, mediana por pieza **1,65 s**.
- Lectura fácil: construir cada LLM miniatura con puerta declarada,
  MCP, controles sellados y veredicto honesto llevó del orden de
  **un minuto de reloj**; el cálculo en sí, segundos o fracciones.
  Lo que tarda no es computar: es declarar bien la puerta y no
  hacer trampas.

## Límites

- Son LLM miniatura en mundos con ley, no LLM de lenguaje abierto;
  el tiempo no es comparable con entrenar un modelo general.
- El reloj depende de las marcas de fichero de esta máquina; otra
  máquina u otro día darían cifras distintas.
- En curso al corte, sin `INFORME.md`, no incluidos: ajedrez-inteligencia, laberinto-inteligencia.
- Ronda 187 intacta; este fichero no toca tests ni workflows.
