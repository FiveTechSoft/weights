# Propuesta de mejora del MCP desde lateral-llamacpp-nanowsp (2026-12-27)

Uso real: `validate_plan kind='lateral'` por stdio sobre `PLAN.md`
antes de medir; 17/17 presente, válido (`mcp_validate.json`).
Servidor del repo no tocado; propuesta para aplicar al cerrar la
ronda 187 junto al parche MCP ya verificado, si encaja.

## Lo que el uso reveló

1. **Carrera de stdin al cerrar.** Enviar `initialize`,
   `notifications/initialized` y `tools/call` de golpe y cerrar stdin
   hizo que el servidor respondiera solo a `initialize` (id 1) y
   terminara antes de contestar `validate_plan` (id 2), sin error.
   Un cliente que no compruebe el id creería que la primera respuesta
   es la validación. Sugerencia: documentar en la guía de uso por
   stdio que hay que mantener stdin abierto hasta recibir la
   respuesta con el id pedido, o que el servidor drene las
   peticiones ya leídas antes de salir por EOF. En esta lateral se
   resolvió en el cliente (`mcp_validate.py` espera el id 2).

2. **Perfil `forma` para laterales de arquitectura.** El plan tuvo
   que declarar a mano, sin que `validate_plan` lo exigiera: qué es
   forma dada y qué es contenido descubierto, bytes de descripción
   frente a bytes materializados de los pesos, y ablaciones por
   etapa que localicen dónde vive el símbolo. Es la misma familia
   que las propuestas de ayer (forma/contenido en llama.cpp-camino y
   especificación parcial, perfil `forma`). Sugerencia: perfil
   opt-in `forma` en `validate_plan` que exija esas tres
   declaraciones y una ablación por etapa afirmada en la traza.

3. **Capacidad declarada del artefacto.** El control revuelto
   descubrió más códigos que la capacidad de las ranuras y la
   corrida cayó con `IndexError` antes de medir. Un plan que declara
   capacidad máxima del artefacto (p. ej. códigos ≤48) y qué pasa si
   un control la supera habría cazado el incidente en el plan.
   Sugerencia: comprobación opt-in de capacidad/límites del
   artefacto frente a controles que fragmentan.
