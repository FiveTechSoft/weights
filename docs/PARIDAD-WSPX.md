# wspx parity: interface yes, scale no (2026-12-31)

Technology to improve everyone's life.

An honest comparison against wspx and wsp-toolkit. We close the
five interface gaps that separated us; we do not fake the scale
ones.

| Piece | wspx | wsp-toolkit | WSPLang with this patch |
|---|---|---|---|
| pip | `pip install wspx` | pip | `pip install weights-wsp` lightweight; extras `[mcp]`, `[full]` |
| Agent CLI | CLI + MCP | CLI 92,6 % on WeightBench | `wsplang agent grep/info/diff` JSON + MCP 27 tools |
| UI | blog with side-by-side videos | web UI | `docs/paridad/index.html`: base/live/placebo synchronized, no network |
| Weight versioning | commit/branch/bisect/merge | — | `wsp-vcs`: content-addressed store, dedup, merge with declared conflict, bisect |
| Demos | base vs edited clips | WeightBench | sealed base/live/placebo/shuffled/constant demo, reproducible |
| Live serving | vLLM/vLLM-Omni up to 1T | no | **no**: local GGUF/safetensors, no vLLM |
| GPU diffusion | Wan2.2 on H100 | no | **no**: missing `fit_tensor_closed_form` op, capture and GPU |
| Prior verdict + sealed placebo | paired evals | closed primitives | yes: `delta_to_lora` likely/uncertain/unlikely, same-norm placebo, sealed |

The difference we defend: a static model is dead;
WSPLang's dynamic models are alive and learn from their
interaction in real time by rewriting weights by closed
form, without training with expensive hardware. And every
claim carries its control: same-norm placebo, shuffled
and constant, measured sealed.

Quick use:

```bash
pip install weights-wsp
wsplang agent grep modelo.safetensors "*.down_proj.weight"
wsp-vcs init && wsp-vcs commit modelo.safetensors -m base
python scripts/demo_paridad.py   # regenerates the sealed demo
```
