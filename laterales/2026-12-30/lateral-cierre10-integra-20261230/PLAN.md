# Lateral integra cierre WSP-Lang 1.0 + MCP (2026-12-30)

Antonio: siguiente objetivo completar WSP-Lang y MCP 1.0. Pieza:
aplicar en scratch autorizado (clon weights) el parche cierre
1.0 ya positivo, el parche MCP verificado 2026-12-26
(perfiles opt-in, wsp_stats glob error limpio, 39 tests) y la
nota roadmap §28 elaboracion actualizada con veredictos
2026-12-26/27/28/29, suite completa, ruff y e2e humo, listo
para aplicar al cerrar la ronda 187 trasplantado sobre el main
de entonces. No se aplica al repo vivo ni se declara 1.0 hoy
(timeout CI sigue bloqueado por permiso app).

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado, repo weights intacto,
sin tocar tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) por stdio con validate_plan
kind='lateral' antes de medir, mas server_info y round_status
de solo lectura: mcp. Checkpoint: results.json. Trabajo sobre
clon somero del remoto main en scratch (borrable, regenerable;
el parche integrado .patch es el artefacto). Presupuesto: bytes
del parche y segundos CPU de suite declarados. Parada: no se
mueven umbrales tras ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo, brazos y controles (declarado antes)

Mundo: clon somero remoto main HEAD verificado por ls-remote.
Brazos: (A) antes, codigo remoto tal cual; (B) despues, con
los tres parches aplicados solo en el clon scratch. Controles:
programa valido (constante: debe seguir exit 0), programa
invalido y stub sin autorizar (control_revuelto: no debe
cruzar como exito), stub autorizado explicito permitido,
validate_plan lateral base sigue 17/17 sin perfil y con
warnings, perfil desconocido error limpio, wsp_stats('*')
error limpio sin traceback. retenido_ood: sondas propias no
usadas al construir los parches (op inventada distinta, perfil
combinado, glob blk.*). Presupuesto de bytes a igual coste:
bytes del parche integrado y de cada fichero tocado; metrica
secundaria: tests MCP y segundos de suite, umbral declarado
reportada sin clausula propia salvo en puerta. Umbral_numerico
en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. Falsos exitos 3->0 se mantiene integrado: --plan invalido
   exit!=0, --plan stub sin autorizar exit!=0, MCP
   compile_program invalido ok=false; control valido exit 0.
2. MCP verificado integrado: validate_plan lateral base
   17/17 con warnings, profile externo/formula exigen y se
   cumplen, perfil desconocido error limpio, wsp_stats glob
   error limpio; tests MCP >=39 passed.
3. Roadmap §28 presente tras §27 con veredictos 26-29 y
   limites, historia previa intacta (diff solo anade).
4. pyproject 1.0.0 == engine == spec y esquemas 109/109.
5. Suite completa verde en el clon integrado (pytest, sin
   contar fallos preexistentes declarados por artefactos
   gitignoreados/historia ausente, listados uno a uno) y
   ruff limpio segun puerta repo (scripts tests): exit 0.
6. E2E humo: CLI --check/--plan valido, MCP stdio
   initialize+tools/list+validate_plan+compile_program,
   todo exit/ok esperado; parche integrado .patch aplicable
   git apply --check sobre clon limpio y sondas 2 de 2
   identicas.
PARCIAL si integra pero suite/e2e incompletos.
NEGATIVO si algun falso exito vuelve o control valido cae.
Veredicto honesto (veredicto). Riesgos: parche MCP de 26 dic
puede no aplicar sobre main de hoy (trasplantar a mano sin
cambiar semantica y declarar), suite larga, tests MCP
adaptados al import del repo.
