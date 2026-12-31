# Informe lateral — movilidad sin colisiones (2026-12-31)

**Veredicto: POSITIVO, todo con MCP** (`validate_plan` 17/17
antes de construir; ronda 187 intacta, nada encolado, sin push).

Antonio: «en la demo de mobilidad no puede haber colisiones !!!».

## Qué fallaba

- Coches de la avenida colocados al azar, sin distancia de
  seguridad ni seguimiento del de delante: se alcanzaban y se
  solapaban en el mismo carril.
- Los coches «inactivos» según la congestión se movían sin
  dibujarse y aparecían encima de otros al subir la congestión.
- Las transversales solo cedían en un sentido; las paralelas
  cruzaban las transversales sin ceder: colisiones en cruces.
- Conos y barrera de obras dentro del carril: los coches los
  atravesaban. El bus podía rozar al ciclista.

## Qué se hizo

Sistema de tráfico nuevo en la página
(`parche/docs/libro/piloto-movilidad-3d.html`, generada por
`build_page.py` desde la página de ángulo aéreo diagonal):

- **Semáforos por fases**: norte-sur (avenida y paralelas) y
  este-oeste (transversales) alternan verde con ámbar y tiempo
  de despeje; nunca tienen verde a la vez.
- **Distancia de seguridad**: cada vehículo sigue al de delante
  en su carril, también al volver al principio de la calle
  (distancia circular), frenando con antelación.
- **Cruces protegidos**: ningún vehículo entra en un cruce si
  está ocupado por tráfico transversal o si no hay hueco para
  salir de él (no se bloquea la caja del cruce).
- El avance de cada vehículo se recorta siempre a esos límites,
  así que no puede alcanzar al de delante ni cruzar una línea
  de parada activa.
- 80 vehículos siempre visibles (28 avenida con bus solo en
  carriles interiores, 20 paralelas, 32 transversales), colocados
  al inicio fuera de los cruces y con hueco.
- Conos y barrera de obras en la acera, fuera de la calzada;
  ciclista con margen frente al bus y parada en los cruces;
  peatones esperan antes de cruzar una transversal con tráfico.
- Nombre WSPLang en toda la página (sin menciones WSP-Lang).

## Verificación (verify.js, puerta declarada en PLAN.md)

- **Cero colisiones**: 20.000 pasos de tráfico (dt=1/60, unos
  333 s simulados) con congestión 0,05 / 0,5 / 1,0 / 0,85,
  comprobando solapes par a par de las cajas envolventes de los
  80 vehículos en cada paso (margen 0,05): **0 colisiones**,
  distancia mínima en el mismo carril **1,10**.
- El tráfico fluye: recorrido medio por vehículo **740,8**
  unidades, velocidad media **2,22** unidades/s (sin atasco
  permanente ni bloqueo de cruces).
- Núcleo de aprendizaje idéntico salvo el nombre en un
  comentario (WSP-Lang → WSPLang; hash nuevo 2662c7ee…,
  comprobado byte a byte contra el anterior): sellado R²
  **0,986**, error 0,015, revuelto 0,538, 14 bytes,
  determinismo 2/2.
- 52 rasgos de calidad, 7 calles, ángulo aéreo diagonal por
  defecto, demo en marcha al abrir, 30 frames sin errores,
  488.652 vértices/frame, mediana 9 ms/frame en node, página
  66.515 B sin red, regeneración byte-idéntica (sha256
  ee12b38b… dos veces).
- Vista previa privada actualizada (tarjeta «Piloto Movilidad
  sin colisiones 3D», página embebida idéntica por relectura;
  la demo de portada carga de la misma página, así que también
  queda sin colisiones).

## Límites honestos

Datos simulados declarados; tráfico procedural con carriles
rectos y sin giros en los cruces; verificación por simulación
en node y runtime DOM/WebGL simulados, sin captura en
navegador real en esta VM; parche sin aplicar (sin push), la
web pública sigue con la versión anterior hasta aplicarlo.
