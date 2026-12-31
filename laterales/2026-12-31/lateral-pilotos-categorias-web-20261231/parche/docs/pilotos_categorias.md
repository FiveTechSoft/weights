# Pilotos por categoría: modelos que nacen y aprenden

**Tecnología para mejorar la vida de todos.**

Cuatro pilotos dinámicos en la web del libro, uno por sector de
Misión Andalucía. No es una IA local genérica: WSP-Lang genera un
modelo pequeño para cada caso, el modelo vive episodios y reescribe
sus pesos con una fórmula cerrada (ridge), sin paso de gradiente y
sin hardware costoso.

| Piloto | Página en vivo | Qué aprende |
|---|---|---|
| Movilidad | `piloto-movilidad.html` | Congestión del corredor |
| Logística Portuaria | `piloto-logistica.html` | Cuello de botella del puerto |
| Agrotech | `piloto-agro.html` | Necesidad de riego |
| Gaming | `piloto-gaming.html` | Presión del NPC adaptativo |

Hechos (datos simulados declarados, 240 episodios vividos, 120
sellados nunca vividos, modelo de 14 bytes): R² sellado 0,981–0,990
y error medio 0,014–0,016 en las cuatro categorías; con los pesos
revueltos (mismos bytes) el R² cae a 0,54 / −0,67 / −1,33 / −0,12.
Reproducible con `python3 examples/pilotos_categorias.py --quick`;
el núcleo JS de cada página da las mismas cifras en node.

Límites honestos: datos simulados, ley lineal construida y rasgos
dados. No afirma resultados reales de calle, puerto, invernadero ni
jugadores: eso es el piloto real con Misión Andalucía, medido con
la misma puerta sellada antes de cualquier automatización.
