# Lateral web-libro sincronizado 2026-12-31

Antonio el 2026-12-31: «convirtamos la web del repo en el
libro, correctamente organizado y siempre sincronizado con
el contenido del repo». Diagnostico a verificar: docs/index.html
es HTML escrito a mano (98 KB), hay 55 docs/*.md y solo 10
docs/*.html; scripts/build_docs_site.py solo genera 2 paginas
y scripts/update_docs_and_web.py reescribe a mano spec,
findings, index y README: nada garantiza sincronia.

Objetivo: disenar y preparar en scratch un parche verificable
que convierta la web en libro organizado de lo simple a lo
complejo, generado desde las fuentes del repo, con chequeo
que falla si la web queda desincronizada. Escala comun:
cobertura % de fuentes incluidas, enlaces rotos, y deteccion
de desincronia; presupuesto de bytes a igual coste entre brazos: bytes que viajan del parche contados enteros, bytes leidos/contados por fuente. Medida retenido_ood: mutacion sellada fuera de distribucion del generador (fuente cambiada tras generar) debe ser detectada.
metrica_secundaria: determinismo byte-exacto, tiempo de
generacion, paginas generadas; umbral de metrica secundaria
en la puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto
(todo vive en scratch; el parche se prueba sobre una copia
scratch de las fuentes y no se aplica al repo), sin tocar
roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio antes de
medir: validate_plan kind='lateral' sobre este plan antes
de medir, mas server_info y round_status de solo lectura:
mcp. Checkpoint: results.json y evidencia MCP en
mcp_validate.json. Presupuesto CPU segundos: semillas
declaradas no aplican (generador determinista), sellado =
mutacion de fuente no vista por el generador,
determinismo repetido. Parada declarada: no se ajustan
umbrales tras ver resultados; veredicto honesto. Retorno y
correccion: si una clausula no cruza, volver al ultimo
positivo, cambiar una cosa con puerta nueva declarada antes
en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Diseno

Manifiesto del libro (orden simple a complejo, capitulos):
portada/indice, empezar, crear NanoWSP, programas canonicos,
spec WSP-Lang, MCP, modelos grandes, laterales/informes,
roadmap y limites. Generador scripts/build_book_site.py
(stdlib solo): lee manifiesto + fuentes .md/.wspl del repo,
emite docs/libro/*.html con indice y navegacion anterior/
siguiente, cada pagina con fuente y sha256 de la fuente;
modo --check regenera en memoria y falla (exit 1) si algun
html difiere o falta: eso es la sincronia siempre. Control:
web actual a mano (sin chequeo, desincronia invisible) y
control_revuelto: manifiesto con orden revuelto debe dar
indice distinto y --check contra el bueno debe fallar.
Constante: pagina vacia no cubre fuentes.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. MCP validate_plan valido antes de medir, evidencia
   guardada.
2. Cobertura: >= 95% de docs/*.md + README/WSP-LANG/roadmap
   incluidos como capitulo o excluidos con motivo declarado
   en el manifiesto; 0 fuentes sin clasificar.
3. Sincronia: --check pasa tras generar (exit 0), falla
   (exit 1) tras mutar 1 fuente sellada, y vuelve a pasar
   tras regenerar; control_revuelto falla el --check.
4. Enlaces internos rotos = 0; navegacion anterior/
   siguiente completa en >= 95% de paginas.
5. Determinismo identico: dos generaciones byte-identicas;
   tiempo de generacion <= 60 s CPU; veredicto honesto
   (veredicto) con limites: parche preparado en scratch,
   no aplicado ni pusheado, workflows intactos (el chequeo
   en CI queda propuesto, no tocado).

PARCIAL si cruzan cobertura y sincronia pero falla otra
clausula. NEGATIVO en otro caso. Riesgos: el conversor
markdown stdlib es limitado frente a tablas/enlaces
complejos; las cifras de laterales viven fuera de docs/ y
entran como indice, no copiadas; aplicar el parche y el
chequeo en CI esperan cierre 187 y permiso workflows.
Siguiente pieza sin encolar: aplicar parche al cierre 187
y anadir --check a CI solo si Antonio lo lanza.
