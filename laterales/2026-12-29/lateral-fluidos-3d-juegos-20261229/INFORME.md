# Fluidos, mundos 3D y videojuegos (2026-12-29)

Antonio 2026-12-29 11:09 CET: «fluidos, mundos 3D,
video juegos». **POSITIVO tras retorno y corrección, todo
con MCP** (`validate_plan` 17/17 en PLAN.md y 17/17 en
PLAN-CORRECCION.md, antes de medir; ronda 187 intacta,
nada encolado, sin push). I = (sellado − revuelto) /
bytes × 1000, medias de 10 semillas por dominio,
determinismo repetido idéntico salvo `cpu_seconds`
(≈17 s).

Fácil: la misma organización asimila tres inteligencias
nuevas. El fluido es un gas en rejilla: partículas que
chocan y rotan; con la receta de 8 bytes se predice el
estado exacto nunca vivido, y el aprendiz descubre la
regla de colisión viviendo 80 transiciones. El mundo 3D
es una caja de voxels con esfera, pilares y losa: el
aprendiz palpa celdas y deduce caminos exactos entre
puntos que nunca consultó. El videojuego es plataformas
con gravedad, salto, enemigos que patrullan, monedas,
llave y puerta: el aprendiz descubre los seis parámetros
de la ley viviendo 600 transiciones y predice la tupla
exacta siguiente en niveles nunca vividos.

| Dominio | Bytes | Receta | Aprendiz | Revuelto | Tabla/const. | I | Alcance |
|---|---:|---:|---:|---:|---:|---:|---|
| Fluido HPP 16×16 | 8 | 100% | 100% | 16,08% | 31,9% | 10490 | 10^308,3 estados |
| Mundo 3D 8×8×8 | 12 | 100% | 100% | 54,65% | 54,9% | 3779,2 | 13020,9 pares/B |
| Videojuego 24×8 | 12 | 100% | 100% | 49,9% | 17,7% | 4175 | 12000 tuplas/B |

Sellado: fluido, estado exacto por celda a 1 y 5 pasos en
configuraciones nunca vividas (20 por semilla); 3D,
alcanzable y longitud exacta BFS en 200 parejas
inicio-meta nunca consultadas (156.251 pares deducibles
de media); videojuego, tupla exacta (posición, vida,
puntuación, terminal) en 600 estado-acción de niveles
nunca vividos. Rechazo fuera de mundo 100%, 0 solapes
vividos/sellados. Experiencia del aprendiz: 80
transiciones (fluido, regla única en 10/10 semillas), 81
palpados de media (3D, tras la corrección), 600
transiciones (videojuego, parámetros únicos en 10/10).

Principal PARCIAL honesto: el aprendiz 3D palpando al
azar el 45% de celdas (230 palpados) quedaba en 87,55%,
bajo la puerta de 90, con 2,2 mundos candidatos de media
votando mal las longitudes. Corrección de una cosa,
misma puerta y mismo presupuesto: palpado activo —60 al
azar y después la celda donde los candidatos más
discrepan—. Resultado: 100% sellado usando solo 81
palpados de media (para en cuanto queda un candidato;
media 1,1 restantes). Mirar donde duele vale más que
mirar mucho: el mismo hambre, mejor organización.

Límite honesto: familias de hipótesis declaradas (reglas
de colisión candidatas, fórmulas de obstáculos, rangos
de parámetros del juego) y codificación en bytes dada;
los valores los descubre el aprendiz viviendo y la
receta los recibe. Es un gas reticular, no
Navier-Stokes; navegación en caja 8×8×8 con ley, no 3D
abierto; plataformas miniatura, no un videojuego
comercial ni jugar bien: deduce la ley, no la estrategia.
Otra codificación cambia I.

Ficheros: PLAN.md, PLAN-CORRECCION.md, experiment.py,
mcp_validate.py/.json, mcp_validate_correccion.py/.json,
results-principal.json, results.json.
