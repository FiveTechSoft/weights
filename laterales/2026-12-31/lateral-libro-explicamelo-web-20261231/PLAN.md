# Plan lateral — «Libro» arriba por «Explícamelo» (2026-12-31)

Antonio: «cambia la opcion "Libro" arriba por "Explicamelo"».

## Objetivo

En el menú superior de la portada de la web, la opción que
hoy dice «Libro» y enlaza a `#libro` pasará a decir
«Explícamelo», conservando el mismo destino `#libro`, posición
y el resto del menú (Evidencia, Pilotos, Juegos 3D, Paridad,
Probar online, GitHub). No se cambia ninguna otra mención,
texto, enlace, demo o cifra.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/index.html con el fragmento de menú exacto para
  aplicar sobre el main vigente; vista previa privada
  actualizada releyendo la vigente justo antes de escribir
  (otros laterales la actualizan en paralelo) y tocando solo
  esa etiqueta.
- Sustitución exacta y solo esa: revirtiendo «Explícamelo» a
  «Libro» en el menú se recupera byte a byte la vista previa
  anterior; páginas embebidas intactas.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Menú exacto: aparece una vez
   `<a href="#libro">Explícamelo</a>` y cero veces
   `<a href="#libro">Libro</a>` en la portada.
2. Identidad salvo la etiqueta: revirtiendo solo ese enlace
   se recupera byte a byte el contenido anterior; número y
   hash de páginas embebidas intactos.
3. Resto de portada intacto: titular «Mejoran cuanto más se
   usan», slogan, hero de movilidad, menú completo y
   openPage presentes; «WSPLang» sin guion se mantiene.
4. Parche regenerable byte-idéntico con el fragmento de menú
   nuevo y sin red externa nueva.
5. Vista previa privada actualizada y verificada por
   relectura; enlace nuevo entregado.

## Límites honestos previstos

La web pública sigue diciendo «Libro» arriba hasta que el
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
cambiar por laterales en paralelo; la etiqueta puede
aparecer en otro sitio si la portada cambia.
Metrica secundaria: menciones «Libro» en el menu restantes
= 0 y «Explícamelo» en el menu = 1, umbral declarado.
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
