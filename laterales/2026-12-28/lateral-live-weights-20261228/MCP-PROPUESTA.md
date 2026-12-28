# Propuesta MCP desde live-weights (sin tocar el repo)

Herramientas para engine/wsplang_mcp_server.py, idea
reimplementada propia, sin código AGPL:

- live_session_open(modelo): solo lectura; mapa de
  tensores alcanzables, editados frente a disco.
- edit_propose(hipotesis, prevision, desisto_si, banda,
  fuerza): registra propuesta, no escribe.
- edit_trial(propuesta): aplica en copia/memoria, mide
  antes/después temperatura 0, restaura siempre al salir.
- random_control(propuesta, n=10): direcciones aleatorias
  distintas de la candidata, mismas capas y fuerza;
  cuenta aciertos, no solo ganancia.
- sealed_validate(edicion): preguntas retenidas, una sola
  pasada, McNemar exacto; veredicto de código, no del modelo.
- rollback_check(): bytes iguales al fichero, sí/no.
- fragility_probe(caso): regla 16, 10 perturbaciones
  aleatorias antes de trabajar; si alguna ya acierta, el
  caso no prueba nada.
- diary(n): diario de ediciones y medidas.

Reglas: fuera de sandbox todo lectura/medida y ediciones
rechazadas, como su MCP; dentro, hipótesis y pronóstico
obligatorios, presupuesto de acciones, fuerza acotada,
nada queda encendido sin validación sellada aprobada.
Fricción anotada al usar nuestro MCP: validate_plan exige
frases exactas («nada encolado a la cadena; la cadena
elige», «riesgos declarados»); un mensaje con la frase
esperada por check ahorraría un ciclo.
