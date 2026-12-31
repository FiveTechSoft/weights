# Plan lateral — nombre WSPLang sin guion (2026-12-31)

Antonio: «cambia todas las menciones a WSP-Lang a WSPLang».

## Objetivo

Que en la web no quede ninguna mencion visible «WSP-Lang»:
portada de la vista previa y las 11 paginas embebidas
(pilotos, juegos, paridad, foto animada) pasan a «WSPLang».
Para el repo, parche con script de renombrado exacto
«WSP-Lang» -> «WSPLang» en ficheros de texto, listo para
aplicar sobre el main vigente y reverificar con la suite,
con inventario de ficheros afectados en el checkout local.

No se tocan identificadores de codigo ni nombres de fichero
(wsplang, .wspl, wsplang_mcp_server.py): son API/rutas, no
menciones; cambiarlos romperia imports y enlaces.

## Metodo

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, mas server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela friccion.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en parche/
  (script aplicar_nombre.py + inventario), vista previa
  privada actualizada releyendo la vigente justo antes de
  escribir (otros laterales la actualizan en paralelo).
- Sustitucion exacta y solo esa: cada pagina embebida y la
  portada deben ser byte-identicas a las anteriores salvo
  «WSP-Lang» -> «WSPLang» (probado revirtiendo).
- Retorno y correccion si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Vista previa: 0 menciones «WSP-Lang» en portada y en las
   11 paginas embebidas decodificadas; «WSPLang» aparece
   tantas veces como «WSP-Lang» habia antes (conteo previo).
2. Identidad salvo el nombre: revirtiendo «WSPLang» ->
   «WSP-Lang» en portada y embebidas se recupera byte a byte
   el contenido anterior; numero de paginas intacto.
3. Script del parche: en copia de prueba sustituye todas las
   menciones en texto, es idempotente (segunda pasada 0),
   no toca binarios ni data/nanowsp_key.npz, y no altera
   identificadores wsplang/.wspl.
4. Portada intacta salvo el nombre: frase modelo
   estatico/vivo, slogan, movilidad en hero y tarjetas
   presentes; openPage sigue presente.
5. Vista previa privada actualizada y verificada por
   relectura; enlace nuevo entregado.

## Limites honestos previstos

El repo publico sigue diciendo WSP-Lang hasta que el agente
principal aplique el script sobre el main vigente, corra la
suite (algun test puede esperar el nombre viejo en cadenas)
y empuje. El checkout local esta desincronizado, asi que el
inventario es orientativo. Verificado por relectura, sin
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
cambiar por laterales en paralelo; tests del repo pueden
esperar el nombre viejo; menciones historicas en laterales/
quedarian renombradas si el script se aplica a todo el arbol.
Metrica secundaria: menciones restantes = 0, umbral declarado.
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
