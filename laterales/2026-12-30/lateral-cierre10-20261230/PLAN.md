# Lateral auditoria cierre WSP-Lang 1.0 + MCP (2026-12-30)

Antonio el 2026-12-30: objetivo completar WSP-Lang 1.0 y
MCP; siguiente pieza. Pregunta: que falta exacto para
declarar 1.0 cerrado en runtime, spec, MCP, tests y e2e,
con candidato con puerta falsable para cerrarlo. No es
medir inteligencia: es inventario de cierre verificado
contra el remoto main actual, no contra el local
desincronizado de la ronda 187.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos y bytes leidos del
clon somero remoto; sin modelos ni pesos. Parada declarada:
no se ajustan umbrales tras ver resultados; veredicto
honesto. Retorno y correccion: si una clausula no cruza,
volver al ultimo positivo, cambiar una cosa con puerta
nueva declarada antes en PLAN-CORRECCION.md y repetir sin
mover esta puerta.

## Mundo y brazos (declarado antes)

Mundo: clon somero del remoto main (HEAD verificado por
ls-remote) en scratch, lectura estatica con lineas exactas
mas reproduccion ejecutable minima sin modelos: programa
.wspl valido (constante: debe seguir exito), programa
invalido y op inventada (control_revuelto: no debe cruzar
como exito), stub declarado, --plan/--check CLI y API, y
herramientas MCP listadas por stdio (tools/list) contra
docs/mcp_server.md y WSP-MCP-SETUP.md. Inventarios
automaticos deterministas: ops permitidas/implementadas/
handlers/esquemas/stubs/skipped, version en spec, runtime,
pyproject y docs, tests recogidos por area (runtime, MCP,
spec, e2e) y fallos conocidos declarados, programas .wspl
en matriz --check. retenido_ood: variantes propias de
programa invalido no vistas en la auditoria del 2026-12-28
para no ajustar a sus ejemplos. Brazos: (A) lo declarado
1.0.0 en spec/docs; (B) lo medido en codigo y ejecucion;
controles todos declarados arriba. Presupuesto de bytes a
igual coste: bytes del clon leidos, sin artefacto viajero;
metrica_secundaria: fraccion de huecos de cierre con
evidencia de linea o salida y tamano estimado del parche
minimo en ficheros; umbral de metrica secundaria declarado:
reportada, sin clausula de cruce propia. Umbral_numerico
en cada clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. Las 5 areas (runtime, spec, MCP, tests, e2e)
   inventariadas contra remoto actual con cifras exactas:
   100% de areas con conteo y evidencia.
2. Cada hueco que impide declarar 1.0 cerrado clasificado
   bloqueante o no bloqueante con linea/salida: >= 90% de
   huecos con evidencia ejecutable o de linea.
3. Candidato de cierre con puerta falsable declarada
   (que se aplica, en que orden, que suite y que e2e deben
   quedar verdes, que falsos exitos deben caer a 0) y
   coste estimado en ficheros: candidato presente, 1.
4. Determinismo: repetir inventarios da cifras identicas,
   2 de 2 corridas.
PARCIAL si inventario completo sin candidato con puerta.
NEGATIVO si no se puede verificar contra remoto.
Veredicto honesto (veredicto). Riesgos: clon somero sin
historia; local desincronizado no es fuente, manda remoto;
ejecutar CLI del clon es codigo propio sin modelos; la
suite completa no se corre aqui (ronda 187 viva, coste),
se inventaria y se declara como paso del candidato; e2e
con modelos locales gitignoreados no reproducible en clon
limpio se marca como hueco, no se maquilla. Siguiente
pieza sin encolar segun veredicto: aplicar candidato al
cerrar 187 si la cadena lo elige.
