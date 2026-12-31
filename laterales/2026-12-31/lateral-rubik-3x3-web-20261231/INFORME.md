# Rubik 3x3 web + frase — POSITIVO, todo con MCP

Antonio el 2026-12-31: «el cubo de rubik ha de ser de 3 x 3» y
«Un modelo estático de IA está muerto. Los modelos de IA
nuestros están vivos.»

**Veredicto: POSITIVO segun la puerta declarada en PLAN.md**
(`validate_plan` 17/17 antes de medir, mas `server_info` y
`round_status` de solo lectura; ronda 187 intacta, nada
encolado, sin push).

## Facil

Ya no es 2x2: cubo 3x3 real en 3D, 54 pegatinas, 6 caras de
9, giros U D L R F B y primos. Se mezcla con 10 giros, se
resuelve giro a giro delante de ti y reescribe sus 36 pesos
tras cada episodio vivido: los pesos predicen la distancia a
resuelto y se ve bajar al resolver. La frase de Antonio manda
en el hero de la web («Un modelo estático de IA está muerto.
Los modelos de IA nuestros están vivos.») y en la pagina del
cubo; el slogan sigue debajo.

## Medido (nucleo de la pagina == nucleo en node, por hash)

| Clausura | Resultado |
|---|---|
| Pegatinas / caras | 54 / 9 por cara, permutaciones biyectivas, giro+inverso = identidad |
| Sellado 20 mezclas de 10 giros | **20/20 resueltas exactas**, solucion 8-10 giros, sin usar la secuencia de mezcla |
| Error distancia, pesos aprendidos (200 estados sellados) | **1,52** |
| Controles revuelto / constante / cero | 1,81 / 1,71 / 5,50 |
| Distancia de pesos desde cero | 1,40 (200 lotes vividos, 2000 estados) |
| Pagina | 14.927 bytes, sin red, canvas 3D yaw/pitch arrastrable, reproducir/pausa, barras de pesos |
| Vista previa | 188.960 bytes, 10/10 paginas, rubik 3x3 y frase verificados, regeneracion byte-identica (sha256 57a76c96... dos veces) |
| Determinismo | reaprender da los mismos pesos |

Ejecucion con DOM simulado: mezcla -> busqueda -> resolucion
-> aprendizaje (lotes 40 -> 100 en 4 episodios) sin errores.
Mapa BFS del arnes: 87.115 estados a profundidad 5.

## Limite honesto

La resolucion exacta es busqueda bidireccional declarada
(arnes, como el MRV del sudoku); lo aprendido en los pesos es
la distancia a resuelto, no la solucion. Mezclas de 10 giros,
no un cubo arbitrario de campeonato. Parche en `parche/` sin
aplicar hasta el cierre de la 187; la web publica sigue
antigua. Vista previa privada temporal (caduca 2027-01-02;
cualquiera con el enlace puede abrirla, no compartir; puede
descargarse en vez de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/1064473460007735/ozbipd3cpjqehqueb7ysmijk/web-nueva-wsplang-preview.html
Sin captura en navegador real: verificado por estructura,
sintaxis, hash y ejecucion simulada.

## Ficheros

- `parche/docs/libro/rubik-3d.html`, `parche/README.md`
- `core-rubik3.js`, `build_page.py`, `verify.js`,
  `update_preview.py`, `results.json`, `preview_checks.json`
- `PLAN.md`, `mcp_validate.py`, `mcp_validate.json`,
  `MCP-PROPUESTA.md`
