# Paridad wspx ya (2026-12-31)

**POSITIVO, todo con MCP** (`validate_plan` 17/17 antes de
construir; `server_info`, `round_status`: ronda 187 intacta,
nada encolado, sin push).

Fácil: wspx nos ganaba en envoltorio, no en corazón. Ya tenemos
el envoltorio: se instala con pip, se usa desde terminal, los
pesos se versionan como código y la demo se ve lado a lado.
Tecnología para mejorar la vida de todos.

## Las cinco piezas, verificadas

1. **pip**: `pyproject.toml` 0.9.0 (no se declara 1.0 antes de
   su puerta), dependencias ligeras numpy+safetensors, extras
   `[mcp]` y `[full]`. Wheel construido (77.172 B) e instalado
   en venv limpio `--no-deps`; los cuatro comandos responden
   `--version`/`--help` sin torch ni gguf:
   `wsplang`, `wsp`, `wsplang-mcp`, `wsp-vcs`.
2. **CLI agente**: `wsplang agent grep|info|diff` sobre
   safetensors, JSON estable, sin forward pass. La lección de
   wsp-toolkit: a los agentes les va mejor con CLI Unix
   (92,6 %) que con MCP (71,4 %); ahora tenemos ambas.
   Probado extremo a extremo en el venv limpio.
3. **Versionado de pesos** (`engine/weight_vcs.py`): almacén
   por contenido SHA-256 con deduplicación (tensor intacto =
   un solo blob entre commits), commit/log/branch, checkout
   byte-exacto, diff con normas exactas, merge a tres bandas
   que declara conflicto y nunca pisa en silencio, y bisect
   que encontró el primer commit malo en la prueba.
4. **UI + demo lado a lado** (`docs/paridad/index.html`,
   17.100 B, sin red): base estática vs modelo vivo vs placebo
   misma norma, sincronizados, con los pesos reescribiéndose
   episodio a episodio, tabla sellada, grafo VCS e
   instrucciones pip/CLI. Slogan nuevo aplicado.
5. **Demo sellada reproducible** (`scripts/demo_paridad.py`,
   determinista byte a byte): modelo vivo de 28 bytes, 20
   episodios, 120 casos sellados OOD.

| Brazo sellado | R² | Error medio |
|---|---:|---:|
| **Modelo vivo WSP-Lang** | **0,9942** | **0,1183** |
| Base estática | −0,1085 | 1,6275 |
| Placebo misma norma | −0,1986 | 1,7054 |
| Revuelto | −1,2879 | 2,4302 |
| Constante misma norma | −1,1128 | 2,2015 |

Tests nuevos 8/8 en verde, ruff limpio en ficheros nuevos.
Retorno y corrección aplicado una vez: la rama del VCS no
cambiaba HEAD y el merge de la demo salía limpio cuando debía
declarar conflicto; corregido el uso en la demo, conflicto
declarado en `corredor.w` y puerta sin mover.

## Límites honestos

Paridad de interfaz, no de escala: sin serving vLLM en vivo ni
modelos de 1T, sin difusión en GPU (sigue faltando la op
`fit_tensor_closed_form` del lateral wspx-anime), demo con
datos simulados declarados. Parche sin aplicar hasta el cierre
de la 187: la web pública sigue antigua y `pip install` real
espera a publicar el paquete tras aplicar. Al aplicar, ojo:
`pyproject.toml` también lo toca el parche de cierre 1.0
(versión 1.0.0); trasplantar fusionando, no pisando.

Parche en `parche/` (10 ficheros espejo de rutas del repo):
`pyproject.toml`, `engine/__init__.py`, `engine/cli.py`,
`engine/agent_tools.py`, `engine/weight_vcs.py`,
`scripts/demo_paridad.py`, `docs/paridad/index.html`,
`docs/paridad/demo-data.json`, `docs/PARIDAD-WSPX.md`,
`tests/test_paridad_wspx.py`. Sin tocar ronda 187, tests hash,
workflows ni `data/nanowsp_key.npz`.
