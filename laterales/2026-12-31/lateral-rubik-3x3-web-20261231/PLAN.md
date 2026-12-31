# Lateral: Rubik 3x3 web (2026-12-31)

Antonio el 2026-12-31: «el cubo de rubik ha de ser de 3 x 3»,
tras la web profesional. La pagina actual es 2x2 (declarado);
este lateral la sustituye por un cubo 3x3 real: 54 pegatinas,
6 caras de 9, giros U D L R F B y primos, modelo por cubies
(posicion+normal), pesos de heuristica aprendidos de lotes
vividos por regresion cerrada (sin gradientes, sin
entrenamiento costoso) que predicen distancia a resuelto, y
resolucion exacta bidireccional declarada como arnes de
busqueda (como el MRV del sudoku). Evaluacion en retenido ood
fuera de distribucion: mezclas selladas con semillas nunca
vividas. Slogan «Tecnologia para mejorar la vida de todos»,
modelo vivo frente a estatico, vista previa privada
actualizada, web publica aun antigua declarada.

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push, sin commit ni push, nada encolado, la cadena elige.
Licencia y procedencia primero: todo propio, sin codigo ni
pesos de terceros, sin referencias externas ni red. MCP real
del repo (engine/wsplang_mcp_server.py) por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint: results.json
reanudable por bloques (nucleo, aprendizaje, pagina, vista
previa, verificacion). Presupuesto de bytes: pagina
<= 61440 bytes; igual presupuesto para controles (mismos 36
pesos, mismo numero de estados sellados). Riesgos: resolver
usando la secuencia de mezcla (trampa), inflar cifras,
romper las 10 paginas embebidas de la vista previa, declarar
publicada la web cuando es vista previa privada. Parada
declarada: si el sellado no resuelve o un control gana, se
declara parcial/negativo y no se maquilla. Retorno y
correccion: si una clausula no cruza, volver al ultimo
positivo, cambiar una cosa con puerta nueva declarada antes
y repetir sin mover esta puerta.

## Piezas

1. Nucleo 3x3 (core-rubik3.js): cubies, permutaciones por
   giro, mezcla sellada de 10 giros cuarto, solucion exacta
   bidireccional sin usar la secuencia de mezcla, pesos 36
   (color x cara) aprendidos por regresion cerrada de lotes
   vividos, controles cero/revuelto/constante.
2. Pagina 3D (parche/docs/libro/rubik-3d.html): canvas con
   proyeccion propia, camara arrastrable yaw/pitch, cubo 3x3
   con pegatinas y sombras, reproducir/pausa, mezcla y
   resolucion animadas giro a giro, barras de pesos que se
   reescriben y distancia predicha en vivo, sin red.
3. Vista previa privada actualizada: sustituir la pagina
   rubik embebida por la 3x3 y la tarjeta por «Rubik 3x3»,
   manteniendo las 10 paginas y el resto intacto.
4. Verificacion en node con el nucleo identico al de la
   pagina (hash), determinismo y regeneracion byte-identica.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de medir;
(b) 54 pegatinas, 9 por cara, permutaciones biyectivas y
giro+inverso = identidad; (c) sellado: 20/20 mezclas de 10
giros resueltas exactas sin usar la secuencia de mezcla,
solucion <= 10 giros y estado final resuelto; (d) pesos
aprendidos predicen distancia en estados sellados con error
medio menor que cero, revuelto y constante, y distancia de
pesos desde cero > 1; (e) pagina 3D <= 61440 bytes, sin red,
canvas+yaw/pitch+reproducir/pausa+pesos visibles, nucleo
identico al verificado en node por hash; (f) vista previa
actualizada con rubik 3x3, 10/10 paginas embebidas
decodifican, slogan nuevo; (g) determinismo 2/2 y
regeneracion byte-identica; (h) sin tocar ronda 187, tests
hash ni workflows, y sin data/nanowsp_key.npz. PARCIAL si
falta una clausula de (b)-(g). NEGATIVO si (c) y (d) fallan
a la vez. Control revuelto y constante obligatorios.
Metrica secundaria: bytes de pagina <= 61440.
Umbral de metrica secundaria declarado: <= 61440 bytes.
