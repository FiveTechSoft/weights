# Lateral: web mejora total (2026-12-31)

Antonio el 2026-12-31: «tienes que mejorarlo mucho mas» y
«graficos mas profesionales web», tras ver la vista previa
privada de la web nueva. Este lateral rehace la vista previa
(menu, libro, pilotos, juegos 3D, paridad) con calidad
profesional, vistosa e intuitiva, graficos profesionales
(canvas vivo de pesos, graficas SVG de evidencia sellada en retenido ood fuera de distribucion,
tablas comparativas, tarjetas con mini-graficos), sin inventar
cifras: solo cifras ya verificadas en laterales previos
(pilotos R2 0,986/0,990/0,983/0,981, paridad R2 0,9942,
rubik y sudoku 20/20), datos simulados declarados, web
publica aun antigua declarada, slogan «Tecnologia para
mejorar la vida de todos», modelo vivo frente a estatico.

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push, sin commit ni push, nada encolado, la cadena elige.
Licencia y procedencia primero: todo propio, sin codigo ni
pesos de terceros, sin referencias externas ni red. MCP real
del repo (engine/wsplang_mcp_server.py) por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint: results.json
reanudable por bloques (shell, graficos, visor, verificacion).
Presupuesto de bytes: artefacto <= 1048576 bytes de pagina;
igual presupuesto para controles. Riesgos: inflar cifras,
romper las 10 paginas embebidas, enlaces rotos internos,
contraste insuficiente, no responsive, declarar publicada la
web cuando es vista previa privada. Parada declarada: si una
pagina embebida no abre o un grafico no cuadra con su cifra,
se declara parcial y no se maquilla. Retorno y correccion: si
una clausula no cruza, volver al ultimo positivo, cambiar una
cosa con puerta nueva declarada antes y repetir sin mover esta
puerta.

## Piezas

1. Shell profesional: hero con canvas vivo de pesos que se
   reescriben, menu fijo intuitivo, buscador/filtro de
   ejemplos, tema claro/oscuro, tarjetas grandes con
   mini-graficos, libro por capitulos, tablas comparativas
   estatico vs vivo, graficas SVG de evidencia, visor con
   pestanas para las 10 paginas en vivo embebidas, FAQ,
   pie honesto con limites.
2. Verificacion: verify.py comprueba tamano, 10 paginas
   embebidas decodificables, sin referencias externas salvo
   GitHub, slogan, cifras clave, contraste declarado,
   determinismo al regenerar.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de construir;
(b) 10/10 paginas embebidas decodifican y contienen su titulo;
(c) graficas SVG presentes para pilotos y paridad con cifras
exactas verificadas y controles revuelto/placebo peores;
(d) menu alcanza libro, pilotos, juegos, paridad y GitHub en
un clic, buscador filtra tarjetas; (e) sin referencias
externas de red salvo enlace GitHub, responsive y tema
claro/oscuro; (f) slogan nuevo y aviso honesto de vista previa
y datos simulados; (g) tamano <= 1048576 bytes y regeneracion
byte-identica; (h) sin tocar ronda 187, tests hash ni
workflows, y sin data/nanowsp_key.npz. PARCIAL si falta una
clausula de (b)-(g). NEGATIVO si (b) y (c) fallan a la vez.
Control revuelto y constante obligatorios en graficas de
evidencia. Metrica secundaria: bytes de pagina <= 1048576.
Umbral de metrica secundaria declarado: <= 1048576 bytes.
