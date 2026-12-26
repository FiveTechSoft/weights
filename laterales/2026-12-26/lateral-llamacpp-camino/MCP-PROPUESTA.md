# Propuesta MCP desde la lateral llama.cpp (2026-12-26)

Uso real: `validate_plan kind='lateral'` por stdio sobre el candidato
«códigos elaborados por capas en un modelo real pequeño» (`mcp_validate.py`).
Resultado 10/17: presentes controles, revuelto, bytes, MCP, umbral numérico,
brazos, retenido OOD, constante, checkpoint, métrica secundaria; ausentes
puerta, riesgos, parada, veredicto, sin push, nada encolado, sin tocar la
cadena.

Lo que el uso reveló y hoy no se exige, para laterales sobre modelos reales o
código externo:

1. Declarar qué parte es forma dada (arquitectura/código) y qué parte es
   contenido leído (pesos), para no atribuir a la elaboración lo que trae la
   forma ni al revés.
2. Declarar si el artefacto externo se ejecuta o solo se lee, y su licencia,
   antes de medir (licencia primero, como en KDBF/ELEBEN).
3. En planes-candidato dentro de un informe, distinguir candidato con puerta
   de plan ejecutable: el MCP ya lo separa de hecho (10/17), pero el mensaje
   podría nombrar esa diferencia.

Servidor no tocado (árbol ocupado por la ronda 187); aplicar con tests al
cerrar la ronda, junto al parche MCP ya verificado.
