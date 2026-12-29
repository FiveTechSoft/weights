# Lateral puzles grandes inteligencia (2026-12-29)

Antonio el 2026-12-29 10:58 CET: «sigue construyendo mas
y mas complejas», «lo mas complejas que puedas». Escala
comun de hoy: **I = (retenido_ood% - control_revuelto%) /
bytes que viajan x 1000**, mas alcance = combinaciones
deducibles / bytes. Compleja 3, un escalon sobre las
miniaturas de hoy: Rubik 3x3 completo (no 2x2), Sudoku
9x9 duro de pocas pistas con solucion unica (no 4x4) y
laberinto con ciclos (no arbol perfecto: la restriccion
que forzaba muros ya no existe). Pregunta: la
organizacion sigue deduciendo lo nunca vivido al crecer
el puzle, y donde rompe.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas por
puzle, declarado en results.json. Parada declarada: no se
ajustan semillas ni umbrales tras ver resultados;
veredicto honesto. Retorno y correccion: si una clausula
no cruza, volver al ultimo positivo, cambiar una cosa con
puerta nueva declarada antes en PLAN-CORRECCION.md y
repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

### 1. Rubik 3x3
54 pegatinas, 6 colores, giros U, R, F, D, L, B y sus
inversos. Oraculo del mundo aplica la geometria 3D; el
aprendiz NO la conoce: vive transiciones (estado de
colores, giro, estado resultante) de paseos aleatorios y
solo anota eso. Sin trampas: no ve coordenadas, cubitos,
orientaciones ni permutaciones verdaderas. Aprendiz: para
cada giro y posicion destino, posiciones origen cuyo color
coincide siempre con el destino tras el giro en lo vivido;
elige la primera consistente y declara cuantas quedaron
unicas. Inversos invirtiendo lo aprendido. Familia dada
—cada giro es una permutacion—, valores descubiertos;
limite declarado. Artefacto: 6 permutaciones x 54 x 1 byte
= 324 bytes que viajan. Sellado: mezclas de 20 giros desde
resuelto, semillas distintas, nunca vividas como
secuencia; predecir las 54 pegatinas (acierto por pegatina
y estado exacto).

### 2. Sudoku 9x9 duro
Receta de la ley (filas+columnas+cajas 3x3) codificada en
6 bytes que viajan, como la pieza sudoku de hoy escalada;
forma dada, limite declarado. Puzles sellados generados
quitando celdas de una solucion valida manteniendo
solucion unica verificada por conteo exacto, hasta no
poder quitar mas en el orden intentado o llegar a 24
pistas; duro declarado: media de pistas <= 30 y nodos de
busqueda del resolutor reportados. El brazo resuelve con
sus unidades por busqueda con propagacion (MRV); acierto
por celda vacia contra la solucion unica. Sellado: puzles
de semillas distintas, nunca vividos.

### 3. Laberinto con ciclos
12x12, 144 celdas, 264 adyacencias. Pasillos = arbol
generador aleatorio (Kruskal) mas 30 muros extra abiertos
al azar: hay ciclos, varios caminos entre celdas, la
restriccion de arbol perfecto ya no fuerza nada. Brazos:
- Receta: semilla y parametros en 8 bytes que viajan;
  regenera el laberinto exacto y responde por BFS. Forma
  de familia dada, limite declarado.
- Aprendiz: vive el estado (abierto/muro) del 85% de las
  adyacencias al azar; artefacto = 2 bits por adyacencia
  (vivido/abierto) = 66 bytes que viajan. Deduce lo no
  vivido muestreando 200 completaciones compatibles con
  lo vivido, con probabilidad de abierto estimada de su
  propia vida, y responde la distancia modal por BFS.
  Valores descubiertos; familia dada, limite declarado.
Sellado: 300 pares de celdas al azar nunca preguntados;
acierto = distancia de camino exacta.

Controles identicos en los tres puzles, mismas preguntas
selladas por semilla: control_revuelto con los mismos
bytes que viajan barajados al azar por semilla
(permutaciones barajadas en Rubik, geometria de celdas
permutada en Sudoku, bits de lo vivido permutados en
laberinto); constante: respuesta mayoritaria/mediana
vivida; Tabla que memoriza: guarda lo vivido empaquetado
y ante lo no visto responde la constante, bytes declarados
a igual contabilidad. Presupuesto de bytes: revuelto y
artefacto declaran los mismos bytes que viajan.
metrica_secundaria: alcance = estados del 3x3
(43.252.003.274.489.856.000) / 324, rejillas validas 9x9
(6.670.903.752.021.072.936.960) / 6, pares de celdas
(10.296) / bytes en laberinto; coste de vida en
transiciones, pistas/nodos y adyacencias vividas; umbral
de metrica secundaria declarado: se reporta con valores
> 0, sin cruce en la puerta salvo clausula 7.
Umbral_numerico en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. Rubik retenido_ood por pegatina >= 95% y estado
   exacto sellado >= 90%.
2. Sudoku retenido_ood digitos forzados >= 95% con media
   de pistas <= 30.
3. Laberinto retenido_ood receta >= 99% y aprendiz
   >= 80% distancia exacta sellada.
4. control_revuelto y constante <= 65% en Rubik y Sudoku,
   <= 40% en laberinto.
5. tabla que memoriza <= 65% en Rubik y Sudoku y <= 40%
   en laberinto, pese a viajar con mas bytes que el
   artefacto en los tres.
6. I por puzle declarada con bytes que viajan.
7. alcance/byte, vida y posiciones unicas/pistas/nodos
   declarados por puzle.
PARCIAL si cruzan 1, 2 y la receta de 3. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: familias
dadas en los tres (permutacion, unidades, generador con
ciclos), deducir estado no es resolver el Rubik en pocos
giros, Sudoku mide deducir la ley no tecnicas humanas,
laberinto aprendiz con 85% de muros vividos (vida
abundante declarada) y distancia exacta no navegacion con
sensores. Siguiente pieza sin encolar: proponer las
familias desde residuos sin declararlas, vida escasa en
laberinto con ciclos y resolver Rubik sellado buscando
secuencia con lo aprendido.
