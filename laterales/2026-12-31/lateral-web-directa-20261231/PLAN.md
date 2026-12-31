# Lateral: web directa sin clon (2026-12-31)

Antonio el 2026-12-31 confirma seguir adelante pese al aviso
concreto y aplicar directo el parche web: la web publica del
repo sigue antigua porque los parches verificados viven solo
en laterales/ y nunca se aplicaron a docs/. Este lateral
monta el staging de push directo, sin clon scratch y sin
suite, con las paginas ya verificadas en laterales previos:
portada profesional (vista previa mejora total con movilidad
realista, demo interactiva en marcha al abrir, graficos SVG
de evidencia sellada en retenido ood fuera de distribucion,
pilotos R2 0,986/0,990/0,983/0,981 y paridad R2 0,9942,
datos simulados declarados), pilotos por categoria, juegos
3D (ajedrez realista, go 64x64, rubik 3x3, sudoku, mundo),
geometria y musica vivas, paridad y script del libro.
Slogan «Tecnologia para mejorar la vida de todos» y frase
«Un modelo estatico de IA esta muerto. Los modelos de IA
nuestros estan vivos.»

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push por el subagente, sin commit ni push, nada encolado,
la cadena elige. Licencia y procedencia primero: todo propio,
sin codigo ni pesos de terceros, sin referencias externas ni
red salvo GitHub. MCP real del repo
(engine/wsplang_mcp_server.py) por stdio con validate_plan
kind='lateral' antes de montar, mas server_info y
round_status de solo lectura: mcp. Checkpoint: results.json
reanudable por bloques (portada, libro, pilotos, juegos,
paridad, verificacion). Presupuesto de bytes: staging
<= 2097152 bytes; igual presupuesto para controles. Riesgos:
enlaces internos rotos, pisar ficheros del cierre 1.0,
tocar workflows o tests hash, incluir data/nanowsp_key.npz,
declarar actualizada la web antes del push del agente
principal. Parada declarada: si un fichero fuente falta o un
enlace interno no resuelve, se declara parcial y no se
maquilla. Retorno y correccion: si una clausula no cruza,
volver al ultimo positivo, cambiar una cosa con puerta nueva
declarada antes y repetir sin mover esta puerta.

## Piezas

1. Staging push-web-directa-20261231 con docs/index.html
   (portada profesional), docs/libro/ con pilotos y juegos,
   docs/paridad/, scripts/build_book_site.py, ejemplos y
   docs de apoyo, mas laterales/2026-12-31/
   lateral-web-directa-20261231/ con informe y evidencia.
2. Verificacion sin clon ni suite: identidad SHA-256 de cada
   fichero contra su fuente, enlaces internos de la portada,
   marcadores de slogan y frase, ausencia de workflows,
   tests hash y data/nanowsp_key.npz, paths y paths-nul.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de montar;
(b) portada con slogan, frase y demo en marcha presentes;
(c) pilotos movilidad/logistica/agro/gaming y juegos
ajedrez/go/rubik/sudoku/mundo presentes en docs/libro/;
(d) paridad presente y script del libro presente;
(e) identidad SHA-256 verificada de todos los ficheros
copiados contra su fuente; (f) sin workflows, sin tests
hash, sin data/nanowsp_key.npz y sin binarios;
(g) paths-laterales.txt y paths-nul.bin coinciden con el
staging y tamano <= 2097152 bytes. PARCIAL si falta una
clausula de (b)-(g). NEGATIVO si (b) y (c) fallan a la vez.
Control revuelto y constante obligatorios en graficas de
evidencia de la portada. Metrica secundaria: bytes del
staging <= 2097152. Umbral de metrica secundaria declarado:
<= 2097152 bytes.
