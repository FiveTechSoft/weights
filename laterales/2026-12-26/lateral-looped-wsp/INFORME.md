# Looped Weight-Space Programming: revision a fondo (2026-12-26)

Fuentes: paper arXiv:2612.41432 (Elsayed, Heakl, Shaker, Khan, Khan; enviado 24 dic 2026, CC BY), blog mbzuai-oryx.github.io/LoopedWSP, repo github.com/mbzuai-oryx/LoopedWSP commit faa5fa4, licencia MIT en repo y blog (codigo, pesos, texto y figuras). Procedencia: pesos y prompts publicos, 10 redes en weights/networks y mas en weights/more_networks. No se ejecuto codigo ni se cargaron pesos de terceros; la reproduccion es implementacion propia desde las formulas publicadas. Cadena y ronda 187 intactas, sin commit ni push, nada encolado. Puerta declarada en PLAN.md y validada con MCP validate_plan kind='lateral' 17/17 antes de medir.

## Que afirman los autores (no medido por nosotros salvo donde se dice)
- Un LLM (Claude Opus 5.5 en sesiones Claude Code, con briefs y reglas: sin gradientes, TEST una sola vez, DEV limitado) escribe analiticamente todos los pesos de un bloque transformer looped; cada bucle es un paso del algoritmo.
- Maze-Hard 30x30: 19.936 pesos, 100% test, 39 min, ~19 USD tokens; entrenado misma arquitectura desde aleatorio 0% en todas las corridas (con RMSNorm, curriculum, perdida balanceada y supervision de estados; ~5 PFLOPs por corrida frente a 1.160-10.122 de los modelos entrenados fuertes, limite declarado por ellos: no prueba imposibilidad).
- Con tope de pesos: 928 a 8.876 pesos, todos 100% Maze-Hard. Generaliza a 60x60, 100x100, 1.024x1.024 y un 100.000x100.000 (10^10 celdas, camino 119.395, 82 min y ~25 GB en GPU con actualizacion dispersa por celdas cambiadas).
- Ocho tareas mas al 100%: Sudoku-Extreme 141.040/141.040 (40.000 bucles, ~50x aritmetica de TRM por puzzle), Hanoi 20 discos 1.048.575 movimientos sin error (3.686 pesos), GraphWalks 256k-1M tokens 200/200 F1, BIG-Bench Boolean/Dyck/Web of Lies/Shuffled Objects, y ademas CLRS (SCC, Prim 99,2% con empates, LCS), SATLIB 2.700/2.700, PlanBench, ajedrez alpha-beta escrito (~2.970 Elo a 1,46 s/movimiento segun programa C equivalente, no el transformer en CPU).
- Costes de escritura 1,19-37,06 USD por red, mediana ~4 USD, 18 sesiones; son equivalentes a precio de lista API, no gasto real (suscripcion), e incluyen lecturas de cache; el tiempo incluye esperas de runs.
- Interpretabilidad: cada numero del residual tiene significado asignado antes de fijar pesos; ablacion de una cabeza deja la ola en 8,2-8,6% de celdas y 0% resueltos; tres sesiones ciegas recuperaron el diseno 11/11 desde los pesos.
- Hilo X (no en blog): mezcla 0,0001 de pesos aleatorios 100%->0%, pico estrecho. En el blog no aparece esa cifra; queda como afirmacion del hilo.

## Mecanismo del laberinto (leido en el blog)
d=35 por celda: constante, fila, columna, r2+c2, tipo, distancia mod 3 en tres bits, puntero 4 bits, en-camino, y 20 de scratch copiados de vecinos. Cuatro cabezas, una por direccion, con score -100*distancia2 al vecino buscado: softmax concentra 1-O(e^-100). MLP con tau(z)=ReLU(z)-ReLU(z-1): ola BFS desde la meta, puntero al vecino un paso mas cerca (mod 3 basta por paridad), cadena del camino desde la salida, limpieza del scratch. Punto fijo: bucles extra no deshacen. Distancia mod 3 es la clave de que el tamano no dependa del laberinto.

## Reproduccion propia (medido por nosotros, CPU)
Implementacion propia del bloque d=35 con matrices analiticas (atencion QKVO, MLP 86 neuronas tau/reset/limpieza, embedding por formula, readout lineal). Laberintos propios DFS, oraculo BFS propio. Incidente declarado: tamanos pares dejaban la meta en pared; corregido a 15/31/61/121 sin mover la puerta.
- Atencion completa vs gather de vecino: diferencia maxima 3,7e-44. Actualizacion dispersa vs matrices: 0,0.
- Escrito: 15x15 20/20, 31x31 20/20, 61x61 8/8, 121x121 3/3 (100% en cada tamano, caminos medios 50/179/629/2.013). Generalizacion de tamano reproducida en miniatura.
- Punto fijo: estado identico tras el doble de bucles (diferencia 0,0).
- Controles en 31x31 (10 laberintos): constante/copia 0%, direcciones revueltas 0%, ablacion cabeza 0%, MLP aleatorio 0%.
- Mezcla escrito+aleatorio (ruido normal con desviacion de cada matriz, sesgos N(0,1)): alfa 0,0001, 0,001, 0,01 y 0,1 todos 0% resueltos, con overflow en la dinamica. El pico estrecho del hilo se reproduce en nuestro bloque, con la salvedad de que la escala del ruido no esta declarada en el hilo.
- Pesos de nuestro bloque: 9.641 totales contando matrices densas y readout, 400 no nulos. Los autores cuentan 19.936 incluyendo tablas de embedding; no es la misma contabilidad.
- Paridad: toggle escrito exacto a cualquier longitud por construccion; MLP entrenado de ancho fijo 20 solo 76,4% dentro de rango y no acepta longitudes mayores sin cambiar arquitectura. Contraste debil, no es su experimento.
- Coste CPU propio: 31x31 ~0,34 s/laberinto, 61x61 ~4,3 s, 121x121 ~53 s con actualizacion dispersa float64 sin optimizar. Escribir es barato; ejecutar bucles largos no es gratis.

## Veredicto
POSITIVO en la puerta declarada: mecanismo reproducido, 100% en tamanos retenidos, punto fijo exacto, controles a 0 y mezcla 0,0001 a 0. PARCIAL como verificacion del trabajo completo: no ejecutamos sus pesos ni Maze-Hard oficial, ni Sudoku/Hanoi/GraphWalks, ni entrenamos su arquitectura a igual computo; esas cifras siguen siendo de los autores, aunque con codigo, pesos, prompts y protocolo publicos y licencia MIT, que es mas verificable que la mayoria.

## Limites y lectura honesta
- El algoritmo se conoce de antemano: BFS, backtracking, alpha-beta. Los autores lo declaran: sirve a tareas con procedimiento conocido, no a lenguaje abierto. El LLM no descubre la ley desde datos; la escribe porque ya la sabe.
- Hay seleccion humana del marco: briefs con reglas, arquitectura looped, limites de bucles/pesos, DEV para comprobar. No es cero informacion: es conocimiento previo del LLM mas ingenieria del prompt.
- Entrenado 0% es bajo sus recetas y computo (~5 PFLOPs); LDT entrenado llega a 99,8% con 1.303 PFLOPs. La afirmacion fuerte no es imposibilidad, es que escribir gana en exactitud, tamano y generalizacion de tamano.
- Coste total honesto: tokens de escritura mas inferencia por bucles (Sudoku 50x TRM, Hanoi 9e13 operaciones, laberinto gigante 82 min GPU). Barato de construir no es barato de ejecutar siempre.
- Para nanoWSP LLM: esto no resuelve lenguaje, pero demuestra en tareas duras nuestra tesis de fase 8: si la representacion contiene la ley de composicion, los pesos se escriben, generalizan fuera de tamano y el gradiente no encuentra ese pico.

## Que entra a WSP-Lang (candidatos con puerta, ninguno encolado)
1. Bloque looped escrito como pieza de composicion: un paso de algoritmo en pesos, bucle hasta punto fijo, en mundo de la semilla. Puerta: 100% en tamano retenido mayor que el comprobado, controles aleatorio/revuelto/constante <=10%, punto fijo identico a 2x/4x bucles, bytes que viajan declarados.
2. Distancia/estado mod k y estado binario explicito en el almacen: representar lo que compone con pocos bits en vez de contar. Puerta a bytes iguales en deriva larga: heredero y fresco >=90%, dolores <=10, frente a control sin modulo.
3. Pico estrecho como auditoria: toda solucion escrita se prueba con mezcla alfa 1e-4 y ablaciones por cabeza/pieza. Puerta: degradacion y ablacion declaradas antes de medir; si no degrada, no es el circuito que creemos.
4. Router de modulos escritos: varias leyes pequenas en un bloque con router escrito, hacia composicion multitarea. Puerta: cada tarea 100% en retenido y sin interferencia al anadir modulos, a bytes iguales.
La cadena elige; nada de esto se encola sin aprobacion.

Evidencia: PLAN.md, experiment.py, results.json, mcp_validate.json, MCP-PROPUESTA.md en esta carpeta.
