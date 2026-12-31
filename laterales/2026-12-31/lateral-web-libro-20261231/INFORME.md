# Web del repo = libro sincronizado y probable online (2026-12-31)

**POSITIVO tras retorno y correccion, todo con MCP**
(`validate_plan` 17/17 en PLAN.md y en PLAN-ONLINE.md antes de
medir; ronda 187 intacta, nada encolado, sin push, workflows
intactos).

Facil: hoy la web es HTML a mano (docs/index.html 98.446 B,
55 docs/*.md pero solo 10 docs/*.html; build_docs_site.py solo
genera 2 paginas). El parche la convierte en libro generado
desde las fuentes: si una fuente cambia y no se regenera,
--check falla. Y cada ejemplo se puede probar online con
nivel honesto.

## Parche preparado (parche/, no aplicado)
- `scripts/build_book_site.py` (12.021 B, stdlib): manifiesto
  de capitulos simple->complejo (empezar, lenguaje, canonicos,
  MCP, modelos, fundamentos, roadmap, referencia completa),
  genera `docs/libro/*.html` con indice, anterior/siguiente,
  fuente y sha256 por pagina; `--check` exit 1 si desincroniza.
- `docs/libro/ejemplos.html`: los 94 programs/*.wspl con nivel.
- `.devcontainer/devcontainer.json`: Codespaces 1 clic.
- `notebooks/probar-wsplang.ipynb`: Colab 1 clic (canonicos +
  create_nanowsp en CPU).

## Probar online, honesto
Pages es estatico y NanoWSP usa torch: nada corre en el
navegador sin backend, y el libro lo dice. Niveles --run:
A nube CPU 6, B verificable sin modelo 40, C backend/modelos
48 (GGUF/HF, sin boton de ejecucion prometido). Todo ejemplo
es al menos --check verificable online (nivel B). Canonicos:
00 B, 01 C (GGUF ausente, el FAIL conocido), 02 B, 03 B,
create_nanowsp A.

## Medido en copia scratch de las fuentes
| Clausula | Resultado |
|---|---:|
| Paginas generadas | 73 |
| Cobertura fuentes | 98,5% (AGENTS.md excluido declarado, 0 sin clasificar) |
| --check tras generar | exit 0 |
| --check tras mutar 1 fuente sellada | exit 1, 1 pagina difiere |
| --check tras regenerar | exit 0 |
| Control manifiesto revuelto | exit 1, 16 paginas difieren |
| Enlaces internos rotos | 0 |
| Navegacion anterior/siguiente | 97,3% paginas |
| Determinismo | byte-identico 2/2 |
| Tiempo generacion | ~1,0 s |
| Ejemplos clasificados | 94/94 A/B/C |

Correcciones: 1) codigo pegado a texto reventaba el generador;
2) 94 enlaces rotos -> reescritos a GitHub blob; 3) clasificador
ignoraba comentarios y separa --check de --run. Misma puerta.

Limite: parche en scratch, no aplicado ni pusheado; el
--check en CI espera permiso workflows (no tocados) y cierre
187; Codespaces/Colab no probados en vivo (enlaces estandar,
devcontainer y notebook incluidos en el parche); conversor
markdown stdlib basico. Siguiente sin encolar: aplicar al
cierre 187, redirigir docs/index.html al libro y anadir
--check a CI con permiso.
