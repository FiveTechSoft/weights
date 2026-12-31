# Plan lateral — proporciones del cubo de Rubik (2026-12-31)

Antonio: «el cubo de rubik no esta bien proporcionado,
revisalo».

## Diagnóstico (medido en el código vigente)

La geometría 3D del cubo es cúbica (paso entre cubies 0,64,
caras a ±0,955), pero en el carrusel de portada la función
`heroSolo` fuerza todo canvas a `aspect-ratio:16/8.6` con
`width:100%`, y el lienzo del Rubik es 640x520 (ratio 1,23).
Resultado: el navegador estira el bitmap un factor
520*(16/8.6)/640 = 1,51 a lo ancho. El cubo se ve un 51 %
más ancho que alto: desproporcionado. Además la pegatina
ocupa 0,524/0,64 = 82 % del paso, con marco negro grueso
frente a un Rubik real (~89 %).

## Objetivo

Corregir las proporciones sin tocar el núcleo medido:
lienzo 960x516 (ratio 16/8.6 exacto, el mismo que fuerza el
carrusel, distorsión 1,00), escala de proyección 148 para
que el cubo llene el alto sin salirse en ningún ángulo
(yaw libre, pitch ±1,3), pegatina semilado 0,285 (89 % del
paso) y base oscura semilado 0,312. Solo cambian esas
constantes de dibujo en la página rubik-3d embebida y en el
parche; núcleo, pesos, controles y cifras selladas intactos.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/rubik-3d.html regenerable desde la
  página vigente de la vista previa; vista previa privada
  actualizada releyendo la vigente justo antes de escribir
  (otros laterales la actualizan en paralelo) y tocando solo
  la página rubik-3d embebida: las otras 11, mismo hash.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Distorsión: ratio del lienzo = 16/8.6 con error < 0,1 %;
   factor de estirado en el carrusel = 1,00 (antes 1,51).
2. Encuadre: caja proyectada del cubo (esquinas ±0,955,
   perspectiva vigente) dentro de 960x516 con margen >= 8 px
   en toda la rejilla yaw 0..2pi x pitch -1,3..1,3; en el
   ángulo inicial el cubo ocupa >= 80 % del alto.
3. Pegatina: ancho/paso entre 87 % y 91 %; hueco entre
   pegatinas <= 0,08 y margen exterior coherente (diferencia
   con medio hueco <= 0,01).
4. Núcleo intacto: script de la página byte-idéntico salvo
   las constantes de dibujo declaradas; sellado repetido en
   node: 20/20 mezclas resueltas exactas y error de distancia
   del aprendiz < revuelto, constante y cero (cifras ya
   medidas: 1,52 frente a 1,81 / 1,71 / 5,50).
5. Vista previa: solo cambia rubik-3d; otras 11 páginas con
   hash intacto, portada fuera de PAGES byte-idéntica,
   regeneración byte-idéntica, sin red externa nueva.

## Límites honestos previstos

La web pública sigue con el cubo estirado hasta que el
agente principal aplique el parche sobre el main vigente y
empuje. Verificado por geometría calculada y ejecución en
node con DOM simulado, sin captura en navegador real en
esta VM. La resolución exacta sigue siendo búsqueda
declarada; lo aprendido en pesos es la distancia.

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
cambiar por laterales en paralelo; la pagina rubik puede
diferir si otro lateral la toca (se relee antes de escribir
y la transformacion es idempotente).
Metrica secundaria: distorsion = 1,00 y paginas embebidas
intactas = 11, umbral declarado.
Brazos de comparacion declarados a igual coste: aprendiz
vivo del rubik, control_revuelto (pesos permutados),
constante (pesos cero) y base (media estatica), ya medidos
y citados sin cambiar.
Presupuesto de bytes a igual coste: 36 pesos en todos los
brazos, bytes contados.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
20 mezclas nunca vividas, fuera de distribucion de la vida
del aprendiz. Veredicto POSITIVO solo si cruza toda la
puerta; si no, PARCIAL o NEGATIVO honesto.
