# MCP: uso y propuesta (lateral compilar la forma, 2026-12-26)

Uso real por stdio: validate_plan kind='lateral' sobre PLAN.md dio
17/17 antes de medir (mcp_validate.json). Servidor no tocado (árbol
ocupado por la ronda 187); propuesta para aplicar al cerrar, junto al
parche ya verificado.

Lo que el uso reveló: validate_plan no exige declarar
- qué parte de lo escrito es forma y qué parte contenido, ni si lo
  escrito contiene la ley entera o solo su estructura;
- que el control alterado no sea un renombrado (aquí coeficiente 6
  colapsa información; en la lateral anterior permutar códigos sí era
  renombrado y el control no probaba nada);
- mínimo por semilla cuando la inferencia es no convexa (aquí media
  94,4% con mínimo 43,8% a 1200: la puerta de medias lo esconde);
- coste y familia de la desconfianza en lo escrito (penalidad, tamaño
  de la familia, si contiene la verdad).

Propuesta: perfil opt-in `forma` en validate_plan lateral que exija
declarar forma vs contenido escrito, argumento de no-renombrado del
control alterado, mínimo por semilla y familia/penalidad de
desconfianza, con tests. Sin tocar veredictos existentes sin perfil.
