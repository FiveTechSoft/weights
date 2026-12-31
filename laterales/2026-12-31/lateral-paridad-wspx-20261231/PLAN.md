# Lateral: paridad wspx ya (2026-12-31)

Antonio el 2026-12-31: «paridad wspx ya», tras la comparativa
weights vs wspx vs wsp-toolkit: perdemos en empaquetado pip, UI,
CLI para agentes, versionado de pesos y demos lado a lado;
ganamos en operadores con veredicto y validacion sellada con
placebo. Este lateral cierra los cinco huecos de interfaz sin
copiar codigo de wspx (Apache-2.0, leido como fuente; todo es
reimplementacion propia) y sin fingir lo que no tenemos: nada de
serving vLLM en vivo, nada de 1T parametros, nada de difusion GPU.

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push, sin commit ni push, nada encolado, la cadena elige.
Licencia y procedencia primero: wspx y wsp-toolkit se leen como
referencia de interfaz; no se copia codigo ni se descargan pesos
de terceros. MCP real del repo (engine/wsplang_mcp_server.py) por
stdio con validate_plan kind='lateral' antes de medir, mas
server_info y round_status de solo lectura: mcp. Checkpoint:
results.json reanudable por bloques (pip, cli, vcs, ui, demo).
Presupuesto de bytes: artefacto demo <= 262144 bytes de pagina +
datos; igual presupuesto para controles. Riesgos: declarar
paridad total cuando solo es de interfaz/empaquetado, romper
imports al anadir engine/__init__.py, entry points que exigen
dependencias pesadas para --help, VCS que pierde bytes al
restaurar, merge silencioso que pisa cambios. Parada declarada:
si el wheel no instala limpio o el VCS no restaura byte-exacto,
se declara parcial y no se maquilla. Retorno y correccion: si
una clausula no cruza, volver al ultimo positivo, cambiar una
cosa con puerta nueva declarada antes y repetir sin mover esta
puerta.

## Piezas del parche (parche/, espejo de rutas del repo)

1. pip: pyproject.toml con dependencias ligeras (numpy,
   safetensors), extras [full] y [mcp], entry points
   wsplang / wsp / wsplang-mcp / wsp-vcs, paquetes engine;
   engine/__init__.py con __version__; engine/cli.py con
   wrappers perezosos (--version/--help sin torch ni gguf).
2. CLI agente (leccion wsp-toolkit: CLI Unix > MCP para
   agentes): engine/agent_tools.py con grep/info/diff sobre
   safetensors, salida JSON, sin forward pass.
3. Versionado de pesos: engine/weight_vcs.py, almacen por
   contenido (SHA-256 por tensor, deduplicacion), commit, log,
   branch, checkout byte-exacto, diff con normas, merge a tres
   bandas con conflicto declarado (nunca pisa en silencio),
   bisect con comando de prueba.
4. UI + demo lado a lado: docs/paridad/index.html autonoma sin
   red, base vs editado vs placebo sincronizados, pesos
   reescribiendose, grafo VCS, instrucciones pip/CLI, slogan
   «Tecnologia para mejorar la vida de todos».
5. Demo pareada sellada: scripts/demo_paridad.py genera
   demo-data.json y mide base/editado/placebo misma norma en
   sellado ood; tests/test_paridad_wspx.py cubre vcs, cli
   agente, entry points y pyproject. docs/PARIDAD-WSPX.md
   declara paridad de interfaz y huecos honestos restantes.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de construir;
(b) wheel construye e instala en venv limpio (--no-deps) y los
cuatro entry points responden --version/--help con exit 0 sin
torch/gguf; (c) VCS: deduplicacion de tensor intacto entre
commits, checkout restaura tensores byte-exactos, diff exacto,
merge limpio une y merge en conflicto se declara sin pisar,
bisect encuentra el primer commit malo; (d) CLI agente
grep/info/diff JSON correcto sobre fixture safetensors;
(e) demo sellada: editado supera a base y a placebo misma norma
en la metrica declarada, controles revuelto y constante peores
que editado; (f) UI sin referencias externas, con paneles lado
a lado y slogan, demo-data.json identico al recalcular;
(g) tests nuevos en verde y ruff limpio en ficheros nuevos;
(h) parche sin tocar ronda 187, tests hash ni workflows, y sin
data/nanowsp_key.npz. PARCIAL si falta una clausula de (b)-(g).
NEGATIVO si (b) y (c) fallan a la vez. Control revuelto y
constante obligatorios en la demo. Metrica secundaria: bytes
de pagina+datos <= 262144. Umbral de metrica secundaria
declarado: <= 262144 bytes.
