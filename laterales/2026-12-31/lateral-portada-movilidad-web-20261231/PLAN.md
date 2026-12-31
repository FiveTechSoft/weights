# Plan lateral — portada con movilidad en vez de pesos vivos (2026-12-31)

Antonio, con captura del bloque «PESOS VIVOS,
REESCRIBIÉNDOSE AHORA» (red rosa + barras peso 1..6):
«en vez de esto, muestra ahi el ejemplo de movilidad».

## Objetivo

En la portada (hero) de la web, sustituir el canvas de red
de pesos y las barras peso 1..6 por el ejemplo de movilidad
en vivo ya en marcha al abrir: la demo Piloto Movilidad 3D
(red de 7 calles WebGL, ángulo aéreo diagonal por defecto,
avenida principal enfocada, congestión predicha y «Demo en
marcha»), embebida en el mismo hueco de la derecha del hero.
Título del bloque: «Movilidad viva, aprendiendo ahora».
Debajo, una línea breve con la métrica sellada
(R² 0,986 · 14 bytes) y enlace/botón para abrirla a pantalla
completa en el visor. Sin tocar el resto de la portada:
frase de Antonio, slogan, KPIs, tarjetas y demás ejemplos
intactos. La tarjeta de movilidad sigue existiendo abajo.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/index.html generado por build_page.py desde la
  vista previa vigente (portada) con solo ese bloque cambiado,
  para que el agente principal lo aplique; la demo embebida
  reutiliza la página piloto-movilidad ya embebida en la
  vista previa (PAGES), sin duplicar sus 61 KB.
- Núcleo de movilidad idéntico al ya medido (página
  piloto-movilidad sin cambios): cifras selladas intactas.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.
- Vista previa privada actualizada releyendo la vigente justo
  antes de escribir (otros laterales la actualizan en
  paralelo) y tocando solo el bloque del hero y su script.

## Puerta (declarada antes de medir)

1. Hero sin pesos vivos: no quedan «Pesos vivos,
   reescribiéndose ahora», canvas id=live ni barras wbars/
   peso 1..6 en la portada; sí «Movilidad viva, aprendiendo
   ahora» y marcador portada:movilidad-en-vez-de-pesos.
2. Movilidad en marcha al abrir: iframe del hero se rellena
   al cargar con la página piloto-movilidad embebida
   (srcdoc desde PAGES), sin clic previo; altura >= 360px.
3. Página piloto-movilidad embebida idéntica por relectura a
   la anterior (hash igual) y con ángulo aéreo diagonal,
   7 calles y demo en marcha: núcleo y cifras intactos
   (R² sellado 0,986, 14 bytes en el texto del bloque).
4. Resto de portada intacto: frase modelo estático/vivo,
   slogan, KPIs y tarjetas presentes; openPage sigue
   funcionando para todas las tarjetas.
5. Sin red externa nueva: ningún http/https nuevo en el
   bloque; regeneración byte-idéntica del parche.
6. Runtime simulado en node: el script de arranque del hero
   rellena el iframe con la página de movilidad sin errores.
7. Vista previa privada actualizada y verificada por
   relectura (bloque nuevo presente, pesos ausentes).

## Límites honestos previstos

Datos simulados declarados en la propia demo; WebGL propio
sin texturas fotográficas; verificado por relectura y runtime
simulado, sin captura en navegador real en esta VM; parche
sin aplicar (sin push), la web pública sigue con pesos vivos
hasta que el agente principal lo aplique.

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
Riesgos declarados antes de medir: el iframe del hero puede
quedar vacio si PAGES aun no existe al ejecutar; la demo
WebGL puede pesar en la portada; la vista previa puede
cambiar por laterales en paralelo.
Metrica secundaria: altura del iframe >= 360px y bytes
anadidos a la portada <= 3000, umbral declarado.
Brazos de comparacion declarados a igual coste: aprendiz
vivo de movilidad, control_revuelto (pesos permutados),
constante (pesos cero) y base (media estatica), ya medidos
en el piloto y citados sin cambiar.
Presupuesto de bytes a igual coste: 14 B en todos los brazos,
bytes contados.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
120 episodios nunca vividos, fuera de distribucion de la
vida del aprendiz. Veredicto POSITIVO solo si cruza toda la
puerta; si no, PARCIAL o NEGATIVO honesto.
