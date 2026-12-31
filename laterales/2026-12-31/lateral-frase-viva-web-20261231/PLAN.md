# Plan lateral — frase IA viva (2026-12-31)

Antonio: «cambiemos "Un modelo estático de IA está muerto.
Los modelos de IA nuestros están vivos." por "Un modelo de
IA está vivo si cambia y mejora por su uso en tiempo real"».

## Objetivo

En el titular principal (h1) de la portada de la web, la
frase antigua pasará a ser exactamente, como texto visible:
«Un modelo de IA está vivo si cambia y mejora por su uso en
tiempo real». Se conserva el degradado en la segunda mitad
(«cambia y mejora por su uso en tiempo real»). No se cambia
ningún otro texto, enlace, demo, cifra ni página embebida;
la tabla «Modelo estático de IA / Modelo vivo WSPLang» es
comparativa, no la frase, y queda intacta.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/index.html con el fragmento h1 exacto para
  aplicar sobre el main vigente; vista previa privada
  actualizada releyendo la vigente justo antes de escribir
  (otros laterales la actualizan en paralelo) y tocando solo
  ese titular.
- Sustitución exacta y solo esa: revirtiendo el h1 nuevo al
  antiguo se recupera byte a byte la vista previa anterior;
  páginas embebidas intactas.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Titular exacto: aparece una vez el h1 nuevo y su texto
   visible es la frase nueva exacta; cero veces «está
   muerto» (umbral numérico: h1 nuevo ≥ 1 y frase antigua ≤ 0) y «están vivos» en toda la vista previa.
2. Identidad salvo el titular: revirtiendo solo ese h1 se
   recupera byte a byte el contenido anterior; número y
   hash de páginas embebidas intactos.
3. Resto de portada intacto: slogan, botón «Explícamelo»,
   hero de movilidad, tarjetas y openPage presentes;
   «WSPLang» sin guion se mantiene.
4. Parche regenerable byte-idéntico con el fragmento h1
   nuevo y sin red externa nueva.
5. Vista previa privada actualizada y verificada por
   relectura; enlace nuevo entregado.

## Límites honestos previstos

La web pública sigue con la frase antigua hasta que el
agente principal aplique el parche sobre el main vigente y
empuje. Verificado por relectura y conteo exacto, sin
captura en navegador real en esta VM.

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
cambiar por laterales en paralelo; la frase puede aparecer
en otro sitio si la portada cambia.
Metrica secundaria: menciones «está muerto» restantes = 0
y frase nueva visible en el h1 = 1, umbral declarado.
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
