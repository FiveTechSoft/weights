# Restricted local GPU agent (Windows)

This is an experimental, deliberately limited alternative to attaching a persistent self-hosted GitHub Actions runner to a public repository. All research remains in FiveTechSoft/weights. No remote desktop, inbound port, new repository, remote shell, arbitrary scripts, repository checkout, package installation, model writes or self-updates.

The reviewed local script is `scripts/local_gpu_agent.py`. Run it as a normal restricted Windows user, using the existing trusted PyTorch CUDA environment. Do not start it as administrator or use a mutable checkout from unreviewed PRs. Review the installed version and do not automatically update it. Its sole authorized operation is a small CUDA matrix multiplication and device-memory query on each visible GPU. It fetches a fixed HTTPS JSON manifest from `main/local_agent/request.json`; only a bounded job ID, fixed operation, version and expiry are accepted. Unknown arguments, expired requests and other task names are rejected. No request can specify a command, file path, executable, shell, destination or code revision.

After review of the merged change, in the existing local checkout and trusted virtual environment:

```powershell
python -I scripts/local_gpu_agent.py
```

This checks one current request and exits. To allow new fixed GPU diagnostics within a bounded foreground session:

```powershell
python -I scripts/local_gpu_agent.py --watch
```

Polling is limited to 8 hours, 8 jobs and one job every 30 minutes per session. Ctrl+C stops it. Each job is claimed once in a local state directory (default %USERPROFILE%/.wsplang-local-agent) before executing. A failed or interrupted claim is not automatically repeated. Use a new job ID for retries. Concurrent sessions in the same directory are blocked. A stale session.lock may be removed manually only after ensuring the prior process has stopped.

By default, the result stays on the PC. If you explicitly want sanitized **public** result comments in issue #134 and have an authenticated trusted GitHub CLI installed locally, start with:

```powershell
python -I scripts/local_gpu_agent.py --watch --publish
```

This opt-in publishes only the fixed diagnostic report: job ID, CUDA/PyTorch versions, device names, memory totals/free memory and small compute pass/fail. No hostnames, UUIDs, paths, raw error logs or credentials. Public reports are visible to everyone. The script does not read or request a GitHub token; gh uses its existing local authentication. Probe subprocess receives only a small allowlist of environment variables, and stderr is discarded. This is not a security sandbox: trust the local Python installation, dependencies, OS, PATH and gh binary; use a separate restricted account where practical. The GitHub manifest is public and protected only by repository write permissions, so anyone able to alter main could request the fixed probe while the local agent is running. They cannot choose new operations through the manifest.

The first request is gpu-probe-20261205-001 (expires 2026-12-10 00:00 UTC). Subsequent probes use fresh IDs, not arbitrary scripts. Supporting actual WSPLang experiments requires separately reviewed, locally approved fixed operations, pinned dependencies and bounded outputs. This version does not claim that such experiments can yet be launched remotely. CI checks the request and reporting contract using mocked subprocesses; actual CUDA execution requires the local computer.


## Optional v2 alignment probe

After review and integration, stop the old session with Ctrl+C and explicitly install the reviewed version. From the trusted C:\weights checkout, using the existing CUDA venv:

```powershell
.venv-d2\Scripts\python.exe -I scripts/local_gpu_agent.py --watch --publish --enable-alignment
```

This authorizes only the fixed read-only local alignment experiment described in lab/probes/LOCAL_ALIGNMENT_PLAN.md, in addition to the GPU probe. It requires the existing local Qwen3.5 and TinyLlama checkpoints at the fixed paths, two CUDA devices and compatible Transformers. No model downloads, no arbitrary commands, no weights changed; 20-minute child timeout. The script's approved Git blob is checked locally (LF/CRLF normalized), and the agent will not execute a different script. Review the actual installed files and trusted dependencies; this check is not a sandbox against local tampering. Aggregate scores and fingerprints are public only with --publish. The currently running old agent does not acquire new permissions automatically. No alignment request is queued until the reviewed implementation passes CI and the local upgrade is authorized.

## Optional independent alignment v2

The first alignment experiment finished on the local CUDA agent but failed two preregistered gates. See lab/probes/results_local_alignment_v1.json. The second fixed operation is implemented in scripts/local_alignment_probe_v2.py and must be separately reviewed and approved. Only after merge and local review, stop the previous agent, update the reviewed checkout and run:

```powershell
.venv-d2\Scripts\python.exe -I scripts/local_gpu_agent.py --watch --publish --enable-alignment-v2
```

This authorizes GPU diagnostics and alignment v2 only (not v1 unless its own flag is also set). It runs only the pinned local script, on exactly the two v1-fingerprinted checkpoints, with the original 20-minute child timeout and no network model downloads or weights written. The report adds bounded count histograms, aggregate paired outcomes, gate booleans and fingerprints; it is public only with --publish. No dynamic tasks or self-updates. No request has been queued yet. If the run exceeds the timeout, report the failure, do not silently extend the budget or change the experiment.
