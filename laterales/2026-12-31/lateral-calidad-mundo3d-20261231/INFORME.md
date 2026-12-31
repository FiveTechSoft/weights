# Calidad de mundo 3D que aprende (2026-12-31)

**POSITIVO en puerta, todo con MCP** (`validate_plan`
17/17 antes de medir; ronda 187 intacta, nada encolado,
sin push). El referente externo de calidad no se nombra
en ningun artefacto del parche (verificado por grep).

Facil: la miniatura escala en dos ejes a la vez. Visual:
escalera de 4 peldanos con indice de detalle declarado
antes (caras renderizables x materiales x luz x props):
300 -> 1818 -> 6722 -> 21632, monotono, 72,1x del primero
al ultimo; rejilla 12->24, alturas 1->8, materiales
6->24, luz/sombra 1->4 pasos, props 0->496, agentes
dinamicos 5->24. Comportamiento: en la ciudad 24x24 el
agente vive 600 episodios y reescribe sus 10 pesos tras
cada uno (ridge cerrado, sin gradientes ni maestro); en
la pagina se ven las barras moverse al vivir episodios y
el selector de peldano redibuja la ciudad con mas detalle.

Sellado nunca vivido, 80 episodios:

| Pesos | Llega a la meta | Pasos medios |
|---|---:|---:|
| Aprendiz (600 vividos) | **100%** | 29,5 |
| Cero (azar) | 0% | 160 |
| Revueltos (mismos 20 B) | 1,25% | 158,4 |
| A mano (base dada) | 100% | 29,0 |

JS en node, mismo nucleo que la pagina: aprendiz 100%,
cero 0%, revuelto 1,25%; indices visuales identicos a
Python. Pesos finales: cerca_meta 9,82, calle 7,74,
acera_parque 7,99, revisita 3,67, progreso 0,49,
trafico_cerca -0,59; cambian entre generaciones.
0 ilegales, I=4937,5 en 20 bytes, --quick determinista
2/2 (salvo cpu_seconds), pagina 9935 B sin red.

Limite honesto: el indice visual es un proxy de riqueza
de escena, NO fotorrealismo ni calidad artistica de gran
produccion; calle y acera_parque son colineales (suman 1)
y actuan como intercepto compartido. Ciudad de juguete,
rasgos dados, voraz a 1 paso. Lo demostrado: riqueza de
escena y comportamiento aprendido crecen juntos y se
miden sin trampas; la distancia a un mundo abierto de
gran produccion sigue siendo enorme y no se maquilla.
Parche en `parche/` sin aplicar, entra con el web-libro
al cierre de la 187; la web publica aun no lo presenta.
