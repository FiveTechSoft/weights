# Lateral menú web profesional 2026-12-31

Antonio el 2026-12-31: «desde el menu de la web del repo se
ha de poder acceder a todos estos ejemplos de forma muy
intuitiva. Gran calidad visual en la web del repo. Muy
profesional y avanzado». Sin nombrar en el repo el juego
comercial usado como referencia de calidad en otra pieza.

Diagnóstico: el parche web-libro genera docs/libro/*.html
con CSS mínimo (una línea, sin menú, sin viewport, sin
modo oscuro, sin tarjetas) y solo enlaza ajedrez dinámico
desde el índice; go/rubik/sudoku/mundo3d/calidad viven en
parches sueltos sin entrada común. Objetivo: parche en
scratch sobre el generador del libro (versión ajedrez) con
menú superior fijo intuitivo (Libro, Ejemplos en vivo,
Probar online, GitHub), página hub «ejemplos en vivo» con
tarjetas para los 6 ejemplos dinámicos (ajedrez, go,
rubik, sudoku, mundo 3D, calidad mundo 3D), estilo
profesional (tema claro/oscuro, responsive, foco visible,
skip-link, aria-current, tarjetas con hover), y registro
de plantillas dinámicas como fuentes sincronizadas por
--check. Escala común: enlaces internos rotos, ejemplos
alcanzables en <=2 clics desde cualquier página,
cobertura de menú en páginas generadas; presupuesto de
bytes a igual coste entre brazos: bytes del parche
contados enteros. Medida retenido_ood: mutación sellada
fuera de distribución (plantilla dinámica cambiada sin
regenerar) debe hacer fallar --check. metrica_secundaria:
determinismo byte-exacto, tiempo de generación, contraste
de texto >= 4.5; umbral de metrica secundaria en la puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto
(todo vive en scratch; el parche se prueba sobre copia
scratch de fuentes + plantillas dinámicas de los parches
hermanos, no se aplica al repo), sin tocar roadmap,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio antes de
medir: validate_plan kind='lateral' sobre este plan antes
de medir, mas server_info y round_status de solo lectura:
mcp. Checkpoint: results.json y evidencia MCP en
mcp_validate.json. Presupuesto CPU segundos: semillas
declaradas no aplican (generador determinista), sellado =
mutación de plantilla no vista por el generador,
determinismo repetido. Control: generador actual sin menú
(menu en 0% de páginas, 1/6 ejemplos enlazados).
control_revuelto: menú con destinos revueltos debe dar
enlaces rotos > 0 y fallar la puerta. Constante: página
vacía no enlaza ejemplos. Parada declarada: no se ajustan
umbrales tras ver resultados; veredicto honesto. Retorno y
correccion: si una cláusula no cruza, volver al último
positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. MCP validate_plan válido antes de medir, evidencia
   guardada.
2. Menú en el 100% de páginas generadas (índice, hub,
   ejemplos online y capítulos); hub enlaza 6/6 ejemplos
   dinámicos; cada ejemplo alcanzable en <=2 clics desde
   cualquier página (menú -> hub -> ejemplo).
3. Enlaces internos rotos = 0 en todo el sitio generado
   (incluidas plantillas dinámicas copiadas).
4. Sincronía: --check pasa tras generar (exit 0), falla
   (exit 1) tras mutar 1 plantilla dinámica sellada, y
   vuelve a pasar tras regenerar; control_revuelto da
   enlaces rotos > 0.
5. Calidad verificable: viewport + lang + skip-link +
   aria-current + foco visible + prefers-color-scheme en
   el 100% de páginas del generador; contraste texto/
   fondo >= 4.5 en claro y oscuro; sin la palabra del
   juego comercial de referencia en el parche (0 hits);
   determinismo idéntico dos generaciones; tiempo
   <= 60 s CPU; veredicto honesto (veredicto) con límites:
   parche en scratch, no aplicado ni pusheado, web pública
   sigue antigua hasta cierre 187, workflows intactos.

PARCIAL si cruzan menú y enlaces pero falla otra cláusula.
NEGATIVO en otro caso. Riesgos: las plantillas dinámicas
hermanas tienen rutas de parche distintas (scripts/ vs
docs/libro/ vs parche/); el parche unifica destino
docs/libro/*.html y declara la fuente de cada una.
Siguiente pieza sin encolar: aplicar al cierre 187 junto
al parche web-libro si Antonio lo lanza.
