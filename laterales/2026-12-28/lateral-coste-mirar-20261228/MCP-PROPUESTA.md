# Propuesta MCP desde uso real (lateral coste de mirar)

validate_plan kind='lateral' dio 17/17 sobre PLAN.md, pero
es presencia de palabras clave: no detecta que la regla de
selección admitía el mínimo trivial N=0 (la predicción lo
declaraba, pero la puerta no exigía comparador de coste
por unidad). Mejora propuesta para cuando la cadena toque
el MCP: validate_plan debería avisar si un plan declara
costes (miradas/etiquetas/bytes/vida) sin comparador a
igual coste total, o si el barrido incluye el brazo nulo
sin cláusula que lo distinga del candidato. Sin tocar el
repo en esta lateral; ronda 187 intacta.
