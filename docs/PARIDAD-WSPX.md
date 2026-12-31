# Paridad wspx: interfaz sí, escala no (2026-12-31)

Tecnología para mejorar la vida de todos.

Comparativa honesta frente a wspx y wsp-toolkit. Cerramos los
cinco huecos de interfaz que nos separaban; no fingimos los de
escala.

| Pieza | wspx | wsp-toolkit | WSP-Lang con este parche |
|---|---|---|---|
| pip | `pip install wspx` | pip | `pip install weights-wsp` ligero; extras `[mcp]`, `[full]` |
| CLI agente | CLI + MCP | CLI 92,6 % en WeightBench | `wsplang agent grep/info/diff` JSON + MCP 27 herramientas |
| UI | blog con vídeos lado a lado | UI web | `docs/paridad/index.html`: base/vivo/placebo sincronizados, sin red |
| Versionado pesos | commit/rama/bisect/merge | — | `wsp-vcs`: almacén por contenido, dedup, merge con conflicto declarado, bisect |
| Demos | clips base vs editado | WeightBench | demo sellada base/vivo/placebo/revuelto/constante, reproducible |
| Serving en vivo | vLLM/vLLM-Omni hasta 1T | no | **no**: GGUF/safetensors local, sin vLLM |
| Difusión GPU | Wan2.2 en H100 | no | **no**: falta op `fit_tensor_closed_form`, captura y GPU |
| Veredicto previo + placebo sellado | evals pareadas | primitivas cerradas | sí: `delta_to_lora` likely/uncertain/unlikely, placebo misma norma, sellado |

La diferencia que defendemos: un modelo estático está muerto;
los modelos dinámicos de WSP-Lang están vivos y aprenden de su
interacción en tiempo real reescribiendo pesos por fórmula
cerrada, sin entrenamiento con hardware costoso. Y cada
afirmación lleva su control: placebo de la misma norma, revuelto
y constante, medidos en sellado.

Uso rápido:

```bash
pip install weights-wsp
wsplang agent grep modelo.safetensors "*.down_proj.weight"
wsp-vcs init && wsp-vcs commit modelo.safetensors -m base
python scripts/demo_paridad.py   # regenera la demo sellada
```
