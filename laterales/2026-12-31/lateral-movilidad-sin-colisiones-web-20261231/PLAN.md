# Plan lateral — movilidad sin colisiones (2026-12-31)

Antonio: «en la demo de mobilidad no puede haber colisiones !!!».

Diagnóstico del estado anterior: los coches de la avenida se
colocaban al azar sin distancia de seguridad ni seguimiento del
de delante (y los inactivos se movían sin dibujarse, apareciendo
encima de otros al subir la congestión); las transversales solo
cedían en un sentido y las paralelas cruzaban las transversales
sin ceder; los conos y la barrera de obras estaban dentro del
carril y los coches los atravesaban; el bus podía rozar al
ciclista.

## Objetivo

Tráfico garantizado sin colisiones en toda la red (avenida,
4 transversales, 2 paralelas), sin perder calidad ni el núcleo
de aprendizaje: semáforos por fases (norte-sur / este-oeste con
ámbar y despeje), distancia de seguridad con seguimiento del
vehículo de delante en cada carril (incluido el retorno al
principio de la calle), prohibición de entrar en un cruce si
está ocupado por tráfico transversal o si no hay hueco para
salir de él, conos y barrera fuera de la calzada, ciclista con
margen frente al bus. Todos los vehículos se dibujan siempre.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/piloto-movilidad-3d.html generado desde
  build_page.py del lateral de ángulo (POSITIVO), cambiando
  solo el sistema de tráfico y textos que lo describen.
- Núcleo de aprendizaje idéntico byte a byte (hash
  de92f54e…); cifras selladas intactas; nombre WSPLang.
- Verificación por simulación en verify.js: gancho de prueba
  en la página para avanzar solo el tráfico (sin render) y
  leer las cajas envolventes de todos los vehículos;
  comprobación de solapes par a par en cada paso.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.
- Vista previa privada actualizada releyendo la vigente justo
  antes de escribir (otros laterales la actualizan).

## Puerta (declarada antes de medir)

1. Cero colisiones: en 20.000 pasos de tráfico (dt=1/60,
   unos 333 s simulados) repartidos entre congestión baja,
   media y máxima y lluvia, ningún par de vehículos solapa su
   caja envolvente (con margen de 0,05) en ningún paso, ni al
   inicio; distancia mínima entre vehículos del mismo carril
   siempre >= 0,8.
2. El tráfico fluye: en esos pasos cada vehículo recorre de
   media al menos 120 unidades (no hay atasco permanente ni
   bloqueo de cruces) y la velocidad media en movimiento es
   > 1,5 unidades/s.
3. Semáforos por fases y distancia de seguridad presentes en
   el código (marcadores calidad:sin-colisiones,
   calidad:distancia-seguridad, calidad:fases-semaforo) y
   texto «sin colisiones» visible en la página.
4. Red y calidad previas conservadas: 7 calles, ángulo aéreo
   diagonal por defecto, al menos 52 rasgos calidad:*,
   WebGL antialias, demo en marcha al abrir, sin red,
   nombre WSPLang sin menciones WSP-Lang.
5. Núcleo idéntico página==node==anterior y sellado (120
   nunca vividos): aprendiz R² >= 0,80, MAE <= 0,08;
   revuelto al menos 0,30 por debajo; constante <= 0,10.
6. Pesos cambian entre lotes > 0,01; determinismo 2/2.
7. Página < 170 KB, regeneración byte-idéntica, bytes=14.
8. Runtime DOM/WebGL simulados: 30 frames sin errores,
   vértices/frame >= 20.000.
9. Vista previa privada actualizada: tarjeta movilidad sin
   colisiones, página embebida idéntica por relectura.

## Límites honestos previstos

Datos simulados declarados; tráfico procedural con carriles
rectos y sin giros (los vehículos no giran en los cruces);
verificación por simulación en node y runtime simulado, sin
captura en navegador real en esta VM; parche sin aplicar
(sin push), la web pública sigue con la versión anterior
hasta aplicarlo.

## Declaraciones MCP

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json, reanudacion desde results.json y la pagina
generada. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; si no cruza, parada y veredicto honesto.
Riesgos declarados antes de medir: las fases pueden crear
colas que bloqueen cruces o atasco permanente; el retorno al
inicio de la calle puede reaparecer sobre otro vehiculo; la
congestion maxima puede frenar el flujo bajo la puerta; la
vista previa puede cambiar por laterales en paralelo.
Metrica secundaria: ms mediana por frame en node <= 60 y
vertices/frame >= 20.000, umbral declarado.
Brazos de comparacion declarados a igual coste: aprendiz
vivo, control_revuelto (pesos permutados), constante (pesos
cero) y base (media estatica). Presupuesto de bytes a igual
coste: 14 B en todos los brazos, bytes contados.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
120 episodios nunca vividos, fuera de distribucion de la
vida del aprendiz. Veredicto POSITIVO solo si cruza toda la
puerta; si no, PARCIAL o NEGATIVO honesto.
