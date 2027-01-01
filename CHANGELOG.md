# CHANGELOG — Record of changes to the model

> Format for documenting **every change** made to the weights of MiMo-V2.6-Distill-Qwen-9B.
> Each entry answers the three mandatory questions:
> **WHAT** is changed · **WHAT FOR** (hypothesis) · **WHAT IS OBTAINED** (measured result).
>
> An entry without all three is not considered valid documentation.

## File convention

| File | Contents |
|---|---|
| `CHANGELOG.md` | Master record of all changes (master + detailed inline cards, for publication) |
| `ediciones/<ID>.json` | Edit program (data, not prose) |
| `ediciones/<ID>.manifest.json` | Fingerprint / hash of the edited model |
| `rig_runs/<ID>.json` | Evaluation results |

## Format of a CHANGELOG entry

```markdown
### <ID> — <Title>

**WHAT** — Technical description of the change (tensors, op, magnitude, layers).
**WHAT FOR** — Hypothesis / objective.
**WHAT IS OBTAINED** — Measured result (metrics, keep/discard verdict).
**Status** — `draft` / `review` / `published`
```

## Infrastructure changes (tools, not model edits)

Changes to the WSP toolkit itself (`wsp.py`, `engine/`) are recorded here in the
same format, but with the fields adapted:

```markdown
### <ID> — <Title>

**WHAT** — What was added/changed in the code (functions, files).
**WHAT FOR** — What problem it solves / what capability it enables.
**WHAT IS OBTAINED** — Verified behavior (tests, byte-level, limits).
**Status** — `draft` / `review` / `published`
```

> Note: this record covers the **toolkit** (the code). The cards for model edits
> live as detailed entries in this same file.

---

### P0 — `peek()` / `poke()` on individual weights

**WHAT** — Added to `wsp.py` the ability to inspect and modify a single weight
of `output.weight` (and any tensor in the GGUF):
- `peek(gguf_path, tensor_name, row=None, col=None, k=10)` — without `row`/`col` it returns the
  anatomy of the tensor (`row_norm`/`col_norm` stats, top-k rows/cols, `nonzero`); with
  `row`/`col` it returns the value, sign, `row_norm`, `col_norm`, `row_rank`, `col_rank`,
  `frac_row`, `frac_col`, and the fractions.
- `poke(gguf_path, tensor_name, row, col, value, out=None)` — dequantizes the tensor, writes
  the element, **requantizes ONLY the block** containing (row, col), and writes it back.
- Internal support: `_row_norm`, `_col_norm`, `_rank_by_norm`, `_set_element`,
  `_requant_blocks_bytes`, `_poke_requant`.

**WHAT FOR** — To implement WSPLang: a declarative program needs to be able to **observe**
what a weight controls (`peek`) and **perturb it** (`poke`). Without this, WSPLang can only
observe activations, not weights.

**WHAT IS OBTAINED** — Verified end-to-end on `servidos/smoke_f32.gguf`
(tensor `output.weight`, 248320×4096, Q6_K, 3 973 120 blocks of 210 bytes):
- `peek` without row/col: `row_norms` min 0.3787 / median 0.9781 / max 1.5413; `col_norms`
  min 5.9812 / median 7.4128 / max 33.5925; `nonzero` 990 146 820.
- `peek(p,'output.weight',row=5,col=12)`: `value 0.001147747`, `sign 1`, `row_norm 1.0833`,
  `col_norm 7.5824`, `row_rank 46133`, `col_rank 366`.
- `poke` with `row=5, col=12, value=0.5`: the weight comes out as `0.49998474` (before `0.001147747`);
  identical shapes `(248320, 4096)`; **byte-level verification**: only **82 bytes** of the file
  change, all contained in the single affected block (block 80, offset 16800); the rest
  of the file is identical. No collateral damage in neighboring blocks.
- `poke` writes the whole file (7 793 710 624 bytes), patching only the tensor's bytes;
  the rest of the file is copied as is.
- **Known limit**: opening the GGUF with `GGUFReader` takes ~15.5 s (not the sort), so
  any `poke` test/eval must budget that time.

**Status** — `review`

### P1 — `plan_run()` maps `step <op>` steps to runtime commands

**WHAT** — Fixed `engine/wsplang.py`:
- `validate()` now recognizes `step <op> ...` lines inside the `steps:` section
  (previously it ignored them as `key = value` assignments).
- `plan_run()` now extracts the steps as `{"op": <op>, "args": <rest>}` and maps them to
  commands via `pasos_mapeo`; it also maps the op sections (`intervene`, `evaluate`, ...)
  via `ops`.
- `mapeo` was changed from a list to a dictionary `{seccion: comando}`.

**WHAT FOR** — WSPLang needs to translate a declarative program into executable runtime
commands (`wsp peek`, `wsp poke`, `wsp edit`, ...). Without this, the steps would be lost.

**WHAT IS OBTAINED** — Verified end-to-end on a WSPLang program:
```
experiment E3_peek_poke
model:
    model = MiMo-V2.6-Distill-Qwen-9B
    objective = reduce_repeated_tool_calls
constraints:
    types = [Q6_K, F32]
steps:
    step peek output.weight k=10
    step poke output.weight 5 12 0.5
```
- `errores: []` (validates cleanly).
- `pasos`: `peek` (args `output.weight k=10`), `poke` (args `output.weight 5 12 0.5`).
- `pasos_mapeo`: `peek` → `wsp peek <tensor> [row=] [col=] [k=] ...`, `poke` →
  `wsp poke <tensor> <row> <col> <valor> ...`.
- Metadata sections (`model`, `constraints`) are counted but NOT mapped to commands
  (they are not ops).

**Status** — `review`

## P2 — `wsplang.py`: indented-section parser (WSPLang)

**WHAT** — Fix in `engine/wsplang.py` to the section parser (`parse_args_lines`)
and its validation (`validate`). The bug: the parser only recognized sections at indent 0
(`model:` at root) and treated every line as a `nombre = valor` assignment. Since the
documented format uses sections at indent 4 (`model:` at indent 4, with values as
flat strings, not assignments), a valid program produced:
`['falta experiment <nombre>', 'seccion desconocida: model', 'linea ignorada model:', ...]`.
Changes: (1) `parse_args_lines` recognizes sections by name at any indent and
records the nesting indent; (2) `validate` can distinguish steps from metadata-value
assignments; (3) `plan_run` now maps `peek`/`poke`/`poke-weight` to the runtime.

**WHAT FOR** — So that WSPLang is usable with the format documented in `WSP-LANG.md`
(`experiment <nombre>:` + sections at indent 4), which is the language contract.

**WHAT IS OBTAINED** — Validation of a complete example program (documentation v0.1)
with `errores: []`: sections `model`, `objective`, `constraints`, `discover`,
`intervene`, `evaluate`, `accept_if`, `steps` all recognized; steps `step inspect
output.weight` and `step poke output.weight 5 12 0.5` extracted and mapped to
`wsp inspect` / `wsp poke ...`; section `mapeo` correct. The flat format
(`experiment <nombre>` + assignments at indent 4) also passes without errors.

**Status** — `review`

### P3 — Attribution of Semantic Areas and Anatomical Roles in WSPLang (`peek` / `poke` / `semantic-map`)

**WHAT** — Extended WSPLang (`wsp.py`) with a complete system for semantic and anatomical identification of weights and neurons:
- **10 Semantic Areas** (`SEMANTIC_AREAS`): `math_logic`, `agent_action`, `code_software`, `abstract_ideas`, `mind_cognition`, `time_sequence`, `emotion_pos`, `emotion_neg`, `physical_world`, `social_power`.
- **Differential Centroids**: automatic resolution of lexical seeds over the BPE vocabulary (including the byte prefix `Ġ` and space), selective extraction of embeddings from `token_embd.weight` without loading the 4 GB into memory, and computation of differential centroids with subtraction of the mean isotropic background ($\mathbf{C}'_a = \mathbf{C}_a - \bar{\mathbf{C}}$) to eliminate the anisotropy of the latent space.
- **Persistent cache**: the centroids are serialized in `data/<stem>.semantic_centroids.npz` (1.4 MB) for sub-second queries in later `peek` runs.
- **Anatomical Introspection**: `describe_tensor_role()` detects the layer type (full attention vs. GatedDeltaNet SSM recurrence according to `recurrent_layers`), attention head (`col // key_length`), internal head dimension (`col % key_length`), FFN intermediate neuron (`ffn_down`, `ffn_up`), SSM context gates (`ssm_beta`, `ssm_alpha`, `ssm_out`), and token decoding for the `output.weight` output head.
- **Semantic Projection in `peek()`**: projection of the residual vector (column vector for output matrices, row vector for input detectors) against the centroids to report:
  - Dominant semantic area and its cosine-similarity score.
  - Ranking of related semantic areas.
  - Most aligned individual lexical seeds.
- **CLI Commands**: registered `peek` (with `--json` flag), `poke`, and `semantic-map` in the CLI parser and in the `CMD_FN` dispatch.
- **Memory in `poke()`**: removed the 8 GB RAM buffer; OS-level cloning is used (`shutil.copyfile`) with in-place patching of affected blocks via `r+b` seek and write.

**WHAT FOR** — To meet the need raised by the user to know "what a weight in an LLM controls and what it is used for", analogously to 8-bit computing: to give WSPLang direct semantic and mechanical interpretability so that edit programs do not act blindly on arbitrary coordinates, but on concrete functional areas (such as logical reasoning, temporal loops, or tool actions).

**WHAT IS OBTAINED** — Verified on `MiMo-V2.6-Distill-Qwen-9B`:
1. `wsp.py semantic-map`: 10 semantic areas computed and cached with 100% of seeds resolved.
2. `wsp.py peek blk.19.attn_output.weight -r 100 -c 200`:
   - Role: `Attention Layer 19: head #0 (dim 200) -> writes to residual dim 100`
   - Dominant area: `Math & Logic (math_logic)` (score `+0.0275`).
   - Related lexical seeds: `learn`, `theorem`, `kind`.
3. `wsp.py peek blk.19.ffn_down.weight -r 100 -c 500`:
   - Role: `Layer 19 FFN Down: intermediate neuron #500 -> writes to residual dim 100`.
   - Dominant area: `Physical World & Matter (physical_world)` (score `+0.0211`).
4. `wsp.py peek blk.0.ssm_out.weight -r 100 -c 200`:
   - Role: `SSM Layer 0: channel 200 -> writes to residual dim 100`.
5. `wsp.py peek output.weight -r 1500 -c 100`:
   - Role: `LM Head: projection to the logit of token #1500 ('Ġline')`.
   - Dominant area: `Agent & Terminal Actions (agent_action)` (score `+0.0276`).

**Status** — `published`

### P4 — Semantic Areas in the WSPLang Compiler and Runtime (`wsplang.py` + MCP)

**WHAT** — Integrated semantic areas and weight introspection into the declarative level of WSPLang and its MCP server:
- **Grammar and Types**: in `engine/wsplang.py`, added the `semantic_map` and `semantic_areas` operations to `OPS_ALLOWED`, the `SemanticArea` and `SemanticCentroid` types to `TYPES`, the `cov-steer` operation to `INT_OPS`, and the `semantic_areas` and `semantic_target` sections to `METADATA`.
- **Interactive Execution**: implemented `execute_plan()` and the `--run`/`--exec` flag in `wsplang.py` to interactively execute declarative steps of a `.wspl` program using the `wsp.py` runtime and generate manifests enriched with semantic areas and affinities.
- **MCP Server**: in `engine/wsp_mcp_server.py`, added the `@mcp.tool() get_semantic_areas()` and `@mcp.tool() run_wsplang()` tools, and fixed the argument passing of `_wsp()` to preserve structured returns.
- **Test program**: created `programas/e3_semantic_logic.wspl` with a declarative objective, semantic-area sections, and invocation of `semantic_map` and `peek` steps.

**WHAT FOR** — To allow formal WSPLang programs (`.wspl`) to express hypotheses based on semantic areas (e.g., target `math_logic` and avoid `loop_repetition`) and any agent, via MCP or CLI, to evaluate and receive the semantic distribution directly.

**WHAT IS OBTAINED** — Verified with `python engine/wsplang.py programas/e3_semantic_logic.wspl --run`:
- Clean validation: `validado: true`, `errores: []`.
- Structured plan with mapping to runtime tools.
- Automatic extraction and reporting of semantic areas for the inspected tensors (`math_logic` in L19 attention, `physical_world` in L19 FFN, `agent_action` in `output.weight`).
- Manifest generated in `retos/wsplang/e3_semantic_logic.manifest.json`.

**Status** — `published`

### P5 — Declarative example of semantic areas (all vs. most important) in WSPLang

**WHAT** — Extended the WSPLang runtime and compiler to support flexible filtering and reporting of semantic areas:
- **`attribute_semantic_area`**: concurrently returns `all_areas` (the 10 areas with their cosine-similarity scores) and `top_areas` (the $k$ most important).
- **Tensor-level `semantic_profile`**: in global inspections without coordinates, computes the percentage distribution of areas dominating the main neurons/heads.
- **`top=N` argument support**: both `step semantic_map top=3` and `step peek <tensor> ... top=3` allow selecting and highlighting the most important semantic areas while keeping the full list.
- **In-memory `_READER_CACHE` cache**: reuse of the `GGUFReader` instance across successive steps in `wsp.py`, reducing multi-step execution time.
- **Example program**: created `programas/ejemplo_areas_semanticas.wspl`, which maps the whole model and analyzes logical attention (L19), FFN down (L19), and SSM recurrent memory (L0).

**WHAT FOR** — To fulfill the user's request for a WSPLang program that obtains **all** semantic areas and optionally filters/highlights **the most important ones**, providing both a panoramic view and an analytical focus for logic and tool-loop experiments.

**WHAT IS OBTAINED** — Successful execution with `python engine/wsplang.py programas/ejemplo_areas_semanticas.wspl --run`:
1. `semantic_map top=3`: returns the model's 10 active areas and highlights the priority top 3 (`math_logic`, `agent_action`, `code_software`).
2. `peek blk.19.attn_output.weight top=3`: reports the dominant area (`math_logic`, score `+0.0275`), the most important top 3 (`math_logic`, `time_sequence`, `social_power`), and the 10 areas ordered with their related seeds.
3. `peek blk.19.ffn_down.weight top=3`: reports the dominant area (`physical_world`, score `+0.0211`), top 3 (`physical_world`, `emotion_pos`, `code_software`), and a full breakdown of 10 areas.
4. `peek blk.0.ssm_out.weight top=3`: reports the dominant area (`emotion_neg`, score `+0.0190`), top 3 (`emotion_neg`, `emotion_pos`, `math_logic`), and a full breakdown of 10 areas.
5. Structured manifest generated in `retos/wsplang/inspeccion_areas_semanticas.manifest.json`.

**Status** — `published`

### P6 — Visual architecture infographic and publication on X (Twitter) about WSPLang

**WHAT** — Generated the technical outreach graphic material and the publication texts for X (Twitter) in English explaining the mechanism and results of WSPLang on `MiMo-V2.6-Distill-Qwen-9B`:
- **High-Resolution Infographic (`docs/assets/wsplang_semantic_areas.png`)**: 16:9 graphic (2400x1350 px, dark theme) integrating the declarative WSPLang code, the mathematical differential-centroid pipeline that solves the isotropic-cone collapse of the embeddings, the empirical projection measurements in attention (L19), FFN (L19), and SSM (L0), and the taxonomy of the 10 semantic areas.
- **Generator script (`scripts/generate_infographic.py`)**: modular script based on Matplotlib and PIL to reproduce and update the graphic.
- **Publication document (`docs/post_x_semantic_areas.md`)**: long post (for X's Long-form format) and a structured 5-tweet thread with technical hooks, mathematical formulation, measured results, WSPLang code, and a link to the GitHub repository.

**WHAT FOR** — To communicate to the AI research and mechanistic-interpretability community how to deconstruct individual weights of a 9B LLM into semantic areas without forward passes or GPU overhead.

**WHAT IS OBTAINED** — 
- Image generated and validated in `docs/assets/wsplang_semantic_areas.png` (2400x1350 px, RGBA).
- Preview copy in the session artifacts directory.
- Complete publication guide in `docs/post_x_semantic_areas.md`.

**Status** — `published`

### P7 — Comprehensive Onboarding Restructuring (`README.md` + `docs/getting_started.md`)

**WHAT** — Complete redesign of the repository's welcome experience and entry documentation:
- **`README.md` rewritten**: inclusion of architecture badges, the flagship semantic-areas infographic, a **Quick Start in 5 minutes** section (minimal installation without PyTorch/GPU, deconstruction in 60s with `wsp.py peek`, and execution of declarative programs with `engine/wsplang.py --run`), a visual breakdown of components, and principles of scientific rigor (placebos, sealed holdouts, honest discards).
- **`docs/getting_started.md`**: complete step-by-step guide with virtual-environment setup, use of custom GGUF models, anatomical tensor-inspection commands, declarative WSPLang syntax, FastMCP integration for AI agents (Claude Desktop, Cursor), and the mathematical formulation of the differential centroids.

**WHAT FOR** — To respond to the repository audit by raising clarity and onboarding from 5.5 to an optimal level, ensuring that any researcher or developer understands the purpose of WSP and can run a functional example in under 5 minutes.

**WHAT IS OBTAINED** — 
- `README.md` document with outreach clarity and technical rigor.
- Self-contained, verified `docs/getting_started.md` guide.
- Elimination of the misunderstanding that WSPLang was only a specification: visible demonstration that its compiler and interactive executor are 100% operational.

**Status** — `published`

### P8 — Replication and verification of the canonical experiments from the MIT blog with WSPLang

**WHAT** — Formally programmed and verified in WSPLang the weight reading and writing experiments from the blog *Sparks of Weight-Space Programming* (MIT CSAIL):
- **Experiment 1 (Reading and functional inference without forward passes)**: implemented in programas/blog_exp1_reading_weights.wspl. It uses step semantic_map and step peek on the attention and FFN layers of MiMo 2.6 to identify what they compute (specialization in math_logic in L19 attention, factual memory in L19 FFN).
- **Experiment 3 (Language identification and domain specialization)**: implemented in programas/blog_exp3_language_and_domains.wspl. It decompiles the vocabulary matrix (output.weight), identifying affinity for code and terminal actions (agent_action score +0.0276).
- **Experiment 5 (Writing weights from scratch without gradients)**: implemented in programas/blog_exp5_write_mlp.wspl. It synthesizes the weights of a 2x2 ReLU MLP to compute exactly $f(x) = 1.5 x_0 - 2.5 x_1 + 0.7$ via the identity $\text{ReLU}(u) - \text{ReLU}(-u) = u$.
- **Mechanical verification harness (scripts/verify_blog_exp5.py)**: evaluates the synthesized network against 100 test vectors in $[-10, +10]^2$, verifying an exact numerical error of .19 $\times 10^{-8}$.

**WHAT FOR** — To demonstrate the universal expressiveness of WSPLang: unifying in a single declarative language both the decompilation of giant 9B models and the exact synthesis of networks from scratch.

**WHAT IS OBTAINED** — 
- Clean verification of the 3 .wspl programs with manifests generated in retos/wsplang/.
- Mechanical verification of Exp 5 with a PASS verdict and a maximum absolute error of .19 $\times 10^{-8}$.

**Status** — published

### P9 — Comprehensive internationalization of the repository (standard English nomenclature)

**WHAT** — Exhaustive refactoring of folders, code, tools, and programs into English for international alignment:
- **Migrated folders**: programas/ -> programs/, retos/ -> challenges/, retos/expedientes/ -> challenges/records/, retos/sellados/ -> challenges/sealed/, ediciones/ -> edits/, servidos/ -> served/.
- **Semantic nomenclature in wsp.py**: official labels updated to English (Math & Logic, Code & Software, Agent & Actions, Physical World, Time & Sequence, Abstract Ideas, Mind & Cognition, Social & Power, Positive Emotion, Negative Emotion). Terminal outputs internationalized (DOMINANT SEMANTIC AREA, TOP SEMANTIC AREAS, ALL SEMANTIC AREAS, Affine seeds).
- **WSPLang (engine/wsplang.py)**: default paths updated to challenges/wsplang/, execution messages and manifest keys (steps_count, validated, errors) with backward compatibility.
- **MCP Server and Challenge (engine/challenge.py, wsp_mcp_server.py)**: adaptive resolution to the new English paths.
- **Documentation and infographic**: regeneration of docs/assets/wsplang_semantic_areas.png and updating of README.md, docs/getting_started.md, and docs/post_x_semantic_areas.md.

**WHAT FOR** — To fulfill the user's instruction to make the repository visually international and accessible to the global AI research community.

**WHAT IS OBTAINED** — 
- Clean, homogeneous structure in English, recognized globally.
- Flawless execution of WSPLang against programs/example_semantic_areas.wspl, generating manifests in challenges/wsplang/.
- High-resolution infographic updated with the international paths and nomenclature.

**Status** — published

### P10 — Integration of Dreaming behavior-change techniques into WSPLang

**WHAT** — Formalized the integration of the behavior-modification techniques from FiveTechSoft/dreaming (technique 16 of Covariance-Aligned Steering and the 5 analytical/creative/poetic/code/residual modes) into declarative WSPLang programs:
- **Discovery of the Dreaming lesson**: Dreaming's initial attempt in AGGRESSION_DIRECTION_SUMMARY.md to intervene only on token_embd.weight failed because the 200 internal attention and FFN layers dilute the signal. To modify behavior, it is essential to intervene on the internal projection tensors (FFN down and attention).
- **Covariance Steering WSPLang program**: created programs/dreaming_covariance_steering.wspl, which executes the semantic mapping of differential centroids and the anatomical introspection of the discovered hostility neuron (layer 14, neuron 4258, affinity with anger of +0.045).
- **Validation and Manifest**: executed cleanly with engine/wsplang.py --run, generating challenges/wsplang/dreaming_covariance_steering.manifest.json.

**WHAT FOR** — To solve, with WSPLang's surgical instrumentation, the bottleneck identified in Dreaming, allowing behavior changes (stoic, analytical, or villainous perspective) to be induced, fixed directly in the weights of the FFN and attention blocks in Q6_K quantization.

**WHAT IS OBTAINED** — 
- Experimental confirmation that neuron 4258 of layer 14 in MiMo-2.6-9B projects with a score of +0.0624 onto Negative Emotion (dominant seed: anger).
- Demonstration that the 10 DMT techniques and the 5 Dreaming modes can be programmed in a standardized, reproducible way in WSPLang.

**Status** — published

### P11 — Villain personality model (mimo-evil.gguf), web portal, and GitHub Pages

**WHAT** — Execution of the surgical behavior edit on MiMo-2.6-9B, publication of documentation, and deployment of the web portal for GitHub Pages:
- **Surgical edit (edits/evil_mimo.json)**: column scaling in blk.14.ffn_down.weight to amplify the hostility neurons (#4258 to 2.5x, #7714 to 2.0x) and attenuate the empathy neuron (#10739 to 0.25x).
- **Generated model (served/mimo-evil.gguf)**: 7.79 GB Q6_K file generated on local disk, modifying only 16,384 weights out of 9 billion (0.00018%), with canonical Q6_K requantization free of collateral noise.
- **Technical document (docs/behavioral_steering_and_dreaming.md)**: complete analysis connecting the viral X posts (Lyra, ChiefofAutism, Maggie), Dreaming's discovery of why embeddings fail and FFNs rule, the mathematical derivation, and the automatic localization of neurons.
- **Web Portal and GitHub Pages (docs/index.html, index.html, .github/workflows/pages.yml)**: responsive dark-mode landing page with embedded graphics, interactive tables, formulas, and automatic deployment via GitHub Actions at https://fivetechsoft.github.io/weights/.

**WHAT FOR** — To fulfill the user's commission to execute the villain edit, document all the theory, and activate the website on GitHub Pages with graphics and exhaustive explanations.

**WHAT IS OBTAINED** — 
- served/mimo-evil.gguf created and validated on disk.
- .github/workflows/pages.yml workflow ready to deploy on GitHub.
- Documentation and web portal 100% operational.

**Status** — published

### P12 — Semantic Ranking Fix, Strict MCP Validation, and WSPLang Security Barriers

**WHAT** — Fix of the two runtime faults flagged in the static audit, hardening of security boundaries, and probe verification:
- **Ranking Fix in semantic_map (engine/wsplang.py)**: removed the arbitrary truncation of dictionary keys [:top_k]. Now, if a target tensor is specified (tensor=...), the real projection and cosine similarity are computed (ranking_basis: tensor_projection); if the global catalog is queried without a tensor, the full catalog is reported and transparently ordered by seed density (ranking_basis: seed_density), making explicit that functional ranking requires a target vector.
- **Strict Validation Gate (engine/wsplang.py and engine/wsp_mcp_server.py)**: execution no longer proceeds if validate() detects syntactic or semantic errors. It aborts immediately with aborted status and a detailed list of errors.
- **Critical Tensor Protection (FORBIDDEN_TENSORS)**: execute_plan() intercepts any poke or edit step on protected layers (token_embd.weight, output.weight, output_norm.weight, *.norm) and rejects execution with security_rejection.
- **New MCP tool execute_wsplang_code**: allows agents to execute WSPLang code in memory (inline) with integrated validation and sandbox, without writing to disk.
- **Live deterministic probe verification**: validation of rig/logic_probe.py against MiMo-2.6-9B (port 8081) with 5/5 correct (100%% accuracy, 10.9s in rig_runs/logic-mimo-orig.json).

**WHAT FOR** — To remedy the detected security risks, avoid semantically unfounded causal rankings, and give the MCP server secure inline execution before authorizing autonomous edits by agents.

**WHAT IS OBTAINED** — 
- Unit test tests/test_wsplang_security.py passed at 100%%.
- FastMCP server armored with a strict validation gate.
- Rigorous separation between exploratory instrumentation and functional validation.

**Status** — published

## Rules

1. Each change = a single entry with a stable ID (`E1`, `E2`, ...).
2. The verdict (`keep`/`discard`/`inconclusive`) always goes in.
3. If the change is rejected, **it is documented anyway**: knowledge of why it failed is valuable.
4. The holdouts (MATH-500, code, IF) do NOT feed the design: they are only evaluated at the end.
5. Each card in this record must be self-contained for publication.
