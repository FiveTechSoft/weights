# Lateral parche cierre WSP-Lang 1.0 + MCP (2026-12-30)

Antonio: continua objetivo WSP-Lang 1.0 y MCP. Pieza: preparar
en scratch el parche de cierre (falsos exitos 3->0 en CLI/MCP,
stubs, esquemas de las 39 ops, pyproject 1.0.0), suite verde y
ruff limpio, listo para aplicar al cerrar la ronda 187
trasplantado sobre el main de entonces. No se aplica al repo
vivo ni se declara 1.0 hoy.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado, repo weights intacto,
sin tocar tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) por stdio con validate_plan
kind='lateral' antes de medir, mas server_info y round_status
de solo lectura: mcp. Checkpoint: results.json. Trabajo sobre
clon somero del remoto main en scratch (borrable, regenerable;
el parche .patch es el artefacto). Presupuesto: bytes del
parche y segundos CPU de suite declarados. Parada: no se
mueven umbrales tras ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo, brazos y controles (declarado antes)

Mundo: clon somero remoto main HEAD verificado por ls-remote.
Brazos: (A) antes, codigo remoto tal cual; (B) despues, con
parche aplicado solo en el clon scratch. Controles: programa
valido (constante: debe seguir exit 0 en --plan/--check),
programa invalido y stub sin autorizar (control_revuelto: no
debe cruzar como exito), stub autorizado explicito (debe
seguir permitido y registrado), skipped de protocolo sin
autorizar. retenido_ood: sondas propias no usadas en la
auditoria 2026-12-28 (op inventada distinta, stub leace_erase,
skipped confirm) para no ajustar a sus ejemplos. Presupuesto de bytes a igual coste: bytes del parche y de cada fichero tocado;
metrica secundaria: ops con esquema sobre implementadas y
segundos de suite, umbral declarado reportada sin clausula
propia salvo esquemas en puerta. Umbral_numerico en cada
clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. Falsos exitos 3->0: --plan invalido exit!=0 con errors en
   JSON, --plan stub sin autorizar exit!=0, run_exit_code con
   stub_result/skipped sin autorizar !=0; y MCP
   compile_program sobre invalido ya no certifica (ok=false o
   exit!=0). 3 de 3 a 0.
2. Control valido constante sigue exit 0 en --plan y stub
   autorizado explicito sigue permitido: 2 de 2.
3. Esquemas: 109/109 ops implementadas con esquema de
   argumentos (antes 70/109), validacion de args desconocidos
   no vacia para las 39 nuevas.
4. pyproject version == 1.0.0 == engine == spec: 3 de 3.
5. Suite completa verde en el clon con parche (pytest, sin
   contar fallos preexistentes declarados por falta de
   artefactos gitignoreados, listados uno a uno si aparecen)
   y ruff limpio en ficheros tocados: exit 0 y 0.
6. Parche .patch generado aplicable (git apply --check sobre
   clon limpio) y determinismo: sondas repetidas 2 de 2
   identicas.
PARCIAL si falsos exitos a 0 pero suite/esquemas incompletos.
NEGATIVO si algun falso exito sigue o el control valido cae.
Veredicto honesto (veredicto). Riesgos: suite larga o fallos
por artefactos ausentes en clon limpio (declarar, no
maquillar); tests que esperaban stub=0 se actualizan con la
decision explicita en el parche; esquemas generados minimos
pueden rechazar args validos si las claves leidas por handler
no se extraen bien (guarda: suite + AST de claves).
