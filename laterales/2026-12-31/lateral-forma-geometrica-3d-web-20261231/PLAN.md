# Plan lateral — demo forma geométrica que evoluciona y gana complejidad (3D) (2026-12-31)

Antonio: «añade la demo de forma geometrica que evoluciona y
gana complejidad (3D)».

## Objetivo

Nueva página demo en la web: una forma geométrica 3D que al
abrir ya está en marcha, empieza casi sin forma (esfera
lisa) y, viviendo experiencias, sus pesos se reescriben en
fórmula cerrada (ridge, sin gradientes) y la forma gana
organización y complejidad visible: un sólido con simetría
que deduce direcciones nunca vividas. Tarjeta nueva en la
portada de la vista previa y parche de página para aplicar
sobre el main vigente. Nombre WSPLang sin guion, slogan
«Tecnología para mejorar la vida de todos» y frase «Un
modelo de IA está vivo si cambia y mejora por su uso en
tiempo real» en la página.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/forma-geometrica-3d.html; vista previa
  privada actualizada releyendo la vigente justo antes de
  escribir (otros laterales la actualizan en paralelo),
  añadiendo solo la página embebida y su tarjeta, sin tocar
  las demás páginas.
- Núcleo idéntico en página y en node (core.js incrustado
  verbatim): ley oculta radial sobre la esfera con pocos
  armónicos esféricos reales; aprendiz con rasgos armónicos
  dados y pesos reescritos por ridge cerrado tras cada lote
  vivido; deducción medida en direcciones selladas nunca
  vividas; complejidad = armónicos efectivos y organización
  medidas, no decoración.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Deducción sellada: tras ≤160 experiencias, R² ≥ 0,95 en
   200 direcciones selladas nunca vividas; control revuelto
   con los mismos bytes R² ≤ 0,2; constante (cero) peor.
2. Complejidad que crece: organización final ≥ 0,9 y mayor
   que a las 20 experiencias y que a 0; armónicos efectivos
   finales cerca de los de la ley (≤ ley + 2).
3. Página 3D en marcha al abrir, sin red, determinismo 2/2,
   regeneración byte-idéntica, 150 frames sin errores en
   node con el núcleo incrustado.
4. Vista previa actualizada: tarjeta y página nuevas
   presentes, hash de las demás páginas embebidas intacto,
   verificado por relectura; enlace nuevo entregado.

## Límites honestos previstos

Rasgos armónicos dados (descubre valores, no la familia),
ley construida en miniatura, datos simulados declarados;
refleja el mecanismo de organización emergente medida
sellada, no inteligencia general. La web pública no tendrá
la demo hasta que el agente principal aplique el parche
sobre el main vigente y empuje. Sin captura en navegador
real en esta VM.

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
cambiar por laterales en paralelo; la ley puede no ser
representable con los rasgos dados.
Metrica secundaria: organizacion final, umbral declarado
≥ 0,9.
Brazos de comparacion declarados a igual coste: aprendiz
vivo, control_revuelto (pesos permutados), constante
(pesos cero) y base (media estatica de la ley).
Presupuesto de bytes a igual coste: pesos contados en
float32, mismos bytes en todos los brazos.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
200 direcciones nunca vividas, fuera de distribucion de la
vida del aprendiz. Veredicto POSITIVO solo si cruza toda la
puerta; si no, PARCIAL o NEGATIVO honesto.
