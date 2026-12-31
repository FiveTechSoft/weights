# Plan lateral — flechas ejemplos portada (2026-12-31)

Antonio: «una flecha a cada lado del ejemplo de movilidad
para pasar al siguiente o previo ejemplo».

## Objetivo

En el recuadro grande de la portada (hoy movilidad viva),
una flecha a cada lado (‹ izquierda, › derecha) para pasar
al ejemplo anterior o siguiente sin salir de la portada.
Carrusel circular con los 12 ejemplos embebidos ya medidos
(movilidad, logística, agro, gaming, ajedrez, Go, Rubik,
Sudoku, mundo 3D, paridad, foto animada, forma geométrica):
al pulsar, cambian animación en marcha, título, descripción,
contador n/12 y botón a pantalla completa del ejemplo
mostrado. Teclas ←/→ también. Por defecto sigue movilidad,
en marcha al abrir, ángulo y sin colisiones intactos.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/index.html con la instrucción exacta para
  aplicar sobre el main vigente; vista previa privada
  actualizada releyendo la vigente justo antes de escribir
  (otros laterales la actualizan en paralelo) y tocando solo
  el recuadro hero y su script de arranque.
- Las 12 páginas embebidas no se tocan: mismo hash conjunto;
  el carrusel solo elige cuál se muestra en el iframe hero,
  con la misma limpieza «solo animación» generalizada.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Flechas: botones anterior ≥ 1 y siguiente ≥ 1 (umbral
   numérico: exactamente 1 de cada),
   uno a cada lado del iframe hero, con aria-label; contador
   inicial «1 / 12» y movilidad por defecto.
2. Carrusel correcto en node con DOM simulado: siguiente
   recorre los 12 en orden y vuelve a movilidad; anterior
   desde movilidad va al último (forma geométrica); título,
   descripción y destino a pantalla completa cambian con
   cada ejemplo; 0 errores en 30 pulsaciones.
3. Identidad salvo el recuadro: quitando el bloque nuevo se
   recupera el recuadro anterior; 12 páginas embebidas con
   hash conjunto intacto; titular, lead y tarjetas intactos.
4. Parche regenerable byte-idéntico y sin red externa nueva.
5. Vista previa privada actualizada y verificada por
   relectura; enlace nuevo entregado.

## Límites honestos previstos

La web pública sigue sin flechas hasta que el agente
principal aplique el parche sobre el main vigente y empuje.
Verificado por relectura y node con DOM simulado, sin
captura en navegador real en esta VM. En ejemplos con
varios lienzos (foto, paridad) el hero muestra el panel
principal; la página completa sigue a un clic.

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
Riesgos declarados antes de medir: la vista previa puede
cambiar por laterales en paralelo; el recuadro puede diferir
si la portada cambia.
Metrica secundaria: pulsaciones sin error = 30 y ejemplos
alcanzables = 12, umbral declarado.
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
