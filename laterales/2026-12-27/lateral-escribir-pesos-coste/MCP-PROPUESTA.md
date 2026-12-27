# Propuesta MCP desde lateral-escribir-pesos-coste (2026-12-27)

Sin tocar el servidor del repo; aplicar al cerrar la ronda 187 junto al
parche verificado, si encaja.

Lo que el uso reveló: `validate_plan kind='lateral'` validó 17/17 un plan
cuya afirmación central es de coste, sin exigir declarar el coste del
escritor. La lección de arXiv:2612.29121 es que en WSP el coste se
desplaza al escritor (tokens/tiempo/energía) y una puerta sin ese coste
puede declarar positivo lo que es caro.

Propuesta: perfil opt-in `escritor` (o checks en perfil `edicion`) que
exija declarar:
1. coste del escritor: tokens/tiempo CPU/energía estimada, con proxy
   declarado si no se mide energía (nada de kWh inventados);
2. brazo de comparación entrenar estándar y entrenar con fracción
   pequeña de datos (p. ej. 10%), a igual presupuesto;
3. consultas de feedback y equivalentes de etiqueta consumidos por el
   bucle de escritura, separados de las experiencias de vida;
4. qué conoce el escritor de la ley (forma dada vs contenido
   descubierto), para no llamar "escribir sin entrenar" a compilar una
   ley ya conocida.
