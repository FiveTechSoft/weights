# Mundo 3D que aprende (miniatura)

Ciudad voxel 12x12 jugable en el navegador
(`libro/mundo3d-dinamico.html`, nivel online D): edificios,
calles, trafico y metas. El agente rosa vive episodios y
tras cada uno reescribe sus 6 pesos con ridge en formula
cerrada sobre sus propias transiciones, sin gradientes ni
maestro. Tu mueves el avatar amarillo con WASD/flechas y
el clic pone la meta.

No es GTA real ni un LLM grande: rasgos dados (cerca de la
meta, choque, trafico, calle, revisita, borde), valores
descubiertos viviendo, voraz a 1 paso.

Medido sellado (60 episodios nunca vividos): aprendiz 65%
llega, pesos cero 1,7%, revueltos 1,7%, pesos a mano 100%.
Ejemplo: `examples/mundo3d_selfplay.py --quick`.
