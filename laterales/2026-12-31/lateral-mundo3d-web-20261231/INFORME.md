# Mundo 3D web que autoaprende (2026-12-31)

**POSITIVO en puerta, todo con MCP** (`validate_plan`
17/17 antes de medir; ronda 187 intacta, nada encolado,
sin push).

Facil: si, en miniatura. Ciudad voxel 12x12 jugable en el
navegador (isometrico, edificios, calles, trafico, metas;
WASD mueve tu avatar, clic pone la meta). El agente rosa
vive episodios y tras cada uno reescribe sus 6 pesos con
ridge en formula cerrada sobre sus propias transiciones,
sin gradientes ni maestro: en la pagina se ven las barras
de pesos moverse episodio a episodio.

Sellado, 60 episodios nunca vividos (semillas 9000..):

| Pesos | Llega a la meta | Pasos medios |
|---|---:|---:|
| Aprendiz (300 episodios vividos) | **65%** | 40,3 |
| Cero (azar) | 1,7% | 79,2 |
| Revueltos (mismos 12 B) | 1,7% | 79,5 |
| A mano (base dada) | 100% | 17,6 |

JS en node, mismo nucleo que la pagina: aprendiz 65%,
cero 6,7%, revuelto 3,3%. Pesos finales Python:
cerca_meta 3,50, choque -0,63, trafico 0,15, calle 1,97,
revisita 1,43, borde -0,31; cambian en cada generacion.
0 movimientos ilegales, I=5277,5 en 12 bytes, --quick
determinista 2/2 (salvo cpu_seconds), pagina 8.989 B sin
red, nucleo incrustado identico al verificado,
regeneracion byte-identica.

Limite honesto: no es GTA 6 ni un LLM grande. Ciudad de
juguete, rasgos dados con valores descubiertos, voraz a
1 paso, trafico simple, y el peso de calle aprendido le
hace dar rodeos (por eso 65% y no el 100% a mano).
Parche en `parche/` sin aplicar, entra con el web-libro
al cierre de la 187; la web publica aun no lo presenta.
