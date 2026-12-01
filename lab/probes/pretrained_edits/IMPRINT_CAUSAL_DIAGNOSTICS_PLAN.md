# D1 — causal diagnosis of cross-family representation transfer (2026-12-01)

Prepared while V2-Frozen run 46599732027 was still in progress. Do not start a second real model experiment until its outcome is known. Diagnostic development cohort only, never use these results as independent confirmation of V2 or promote a model from this experiment.

Hypothesis: low-rank alignment accurately predicts a component of a recipient's activations but full replacement destroys the recipient's orthogonal complement. In fit_alignment, the image of the centered map is in span(Alignment.right). Given recipient current state h, mapped donor t, orthonormal basis Q of the image, compare full replacement t against h + (t-h)QQ^T. The latter preserves all orthogonal components before BF16 cast. At each online layer use current h (not base h). No guarantee of semantic preservation: neural dynamics and the cast can still change behavior. Also compare last subject vs last prompt token (relation-conditioned). Final token alignment can capture lexical shortcuts; it is a hypothesis, not proof.

Frozen data and revisions from V2 complete-screen artifact 15459720965, SHA pinned in existing runner. Regenerate all token rows and verify archive and selection. Reuse 300 fit and 50 held-out alignment anchors; development targets are first 20 donor-right/recipient-wrong cases in deterministic round-robin order across target relations, excluding every V2-selected case (770). No choice using new activations or new scores. If insufficient, stop. Fresh donor/recipient target eligibility required on original batches, no replacement of failing rows. All metrics evaluated with same recipient original batch plan and correct label only for selection/evaluation, not map fit or intervention. Same layer pairs, rank128, alpha=.5, gamma=.02. Compare subject/full, subject/projected, last-token/full, last-token/projected, each with a cyclically shuffled target-state control. Same fixed seed. No layer/strength tuning. Geometry holdout RMSE vs shuffled anchors at both positions, recipient full vocabulary greedy top1, true token rank (strict greater +1), margin true logit minus max other, per-item data. All 20 targets are development, not new independent confirmation. Fresh unchanged-weight baseline repeated after all hooks, source state hashes before and after identical. No persistent weights edited, no model published. Report all arms; promising arm must exceed its matched shuffled control by at least 4/20 and improve median true-label margin relative to base; still requires new pre-registered confirmation and preservation/paraphrases. If V2 online succeeds but consolidation fails, prioritize actual cast residual diagnostics rather than this comparison.

Implementation: small reusable projected-state primitive + tests; separate diagnostic runner, workflow dispatch only for actual model run after reviewing V2. CPU integration tests exercise numerical projection and real architecture hooks. Use local two GPUs when hosted CPU is prohibitive.


## D1 same-session calibration amendment (before any D1 real-model evaluation)
V2-Frozen run 46599732027 stopped before intervention; verified artifact 15464801128 SHA256 a943ccdd72a4c3f23a5b13f4d92ebf72a57623e61f4d63f9073c580e3835cb24. Identical checkpoint hashes, original batch schedule, BF16, CPU and reported thread count did not guarantee identical top1 across runner instances. Donor 19/20, recipient target 0/20, preservation 98/100 and 99/100, paraphrases 4/40. Donor changed row 328, recipient 889, 2931, 1184. Cause not isolated. V2 remains INCONCLUSIVE; do not lower or retroactively reinterpret its gates. Stop repeated hosted CPU pilot attempts.

D1 is a separate, online-only diagnostic, not V2 acceptance. Freeze all 20 D1 development cases exactly as before. Measure fresh donor and recipient reference predictions twice in the same process, before any intervention. On local CUDA use FP32 for this diagnostic by default, full precision matrix multiplication (disable TF32), deterministic PyTorch operations and CUBLAS_WORKSPACE_CONFIG=:4096:8 set before CUDA initialization. This differs from historical BF16; do not equate their scores. Allow BF16 only as an explicitly logged alternate diagnostic setting, not a way to tune on these cases. Record device type/name, dtype, torch/CUDA versions, thread count and arithmetic settings. No guarantee of cross-device bitwise reproducibility.

Do not abort merely because a historical differential role changed on the new hardware. Instead define a fixed same-session eligibility mask before any online arm: donor correct and recipient wrong. Record historical/current changes and all 20 rows in every arm; no removal, replacement, or selection after seeing results. If fewer than 18/20 eligible, stop inconclusive before steering. Require exact repeated baseline predictions, ranks and margins in the same session, and unchanged source weights. Report all-cohort metrics and eligibility-conditioned metrics separately. A promising diagnostic arm requires at least four more correct eligible facts than its matched shuffled control, and positive median *paired* true-token margin improvement vs base on eligible rows. Report eligible counts, gained/lost pairs and per-row margin delta. This is diagnostic only; confirmation still needs a fresh cohort, preservation, paraphrases and actual write/reload. The original V2 gates remain intact. No new hosted CPU model job; run D1 on the available local GPUs or explicit suitable accelerator.

## Local accelerator execution
Use a Python environment with the pinned compatible transformers/huggingface_hub/numpy/safetensors versions from the focused CI workflow, but install a CUDA-enabled PyTorch build suitable for the local driver (not the CPU wheel). Check CUDA device count and free memory first. On Windows PowerShell, from the repository root:

```powershell
git fetch origin experiment/imprint-causal-diagnostics
git checkout experiment/imprint-causal-diagnostics
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
cmd /c "gh api repos/FiveTechSoft/weights/actions/artifacts/15459720965/zip > frozen-v2.zip"
```

The download uses cmd redirection to preserve ZIP bytes (authenticated gh CLI required). Verify SHA256 via Get-FileHash. The runner also verifies the ZIP internally. Then:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python -u -m lab.probes.pretrained_edits.imprint_causal_diagnostics --frozen-screen frozen-v2.zip --donor-device cuda:0 --recipient-device cuda:1 --dtype float32 --out lab/runs/imprint-d1-local
```

The output must not already exist. Do not retry with changed precision or cohort after observing the result. Single GPU use is not verified; this plan uses separate devices. FP32 weights alone require approximately 6.8 GB donor and 2 GB recipient, plus activations, temporary buffers and allocator overhead. Actual fit and deterministic CUDA operator availability must be checked locally. No GPU execution is claimed here.

Offline inspection of the pinned selection archive found 529 remaining historical differential rows across 10 target relations. The fixed 20 development case IDs are [11803, 1347, 13755, 21357, 19803, 2321, 15527, 17824, 13211, 18070, 10903, 15565, 17906, 6807, 2358, 2822, 18369, 5529, 20812, 8242], exactly two per relation, 20 distinct subjects. No overlap with 770 V2 selected rows. Fresh eligibility remains unmeasured.
