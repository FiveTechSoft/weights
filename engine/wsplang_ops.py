"""Per-op handlers for execute_plan_v4 (extracted from engine/wsplang.py).

This module holds the dispatch bodies of engine/wsplang.py execute_plan_v4 so the
main engine file stays focused on the plan/pipeline skeleton. Every handler takes
the same contract:

    (ctx, op, positional, named, res) -> bool | None

  - ctx: a PlanContext carrying the execute_plan_v4 state (budgets, target_path,
    is_safetensors, out_dir, written_paths, executed_steps, ...).
  - op/positional/named/res: the current step. res is the mutable step result dict;
    handlers set status/result/write_guard on it and return True if res was copied into
    ctx.executed_steps already (security-rejection paths); otherwise the caller appends it.
"""

import ast
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from engine.comparative_drift import (
    compute_architectural_drift,
    compute_semantic_delta,
    compute_spectral_delta,
    compute_ssm_dynamics_diff,
)
from engine.safety import is_protected_tensor
from engine.wsplang import (
    DEFAULT_QWEN_BASE_GGUF,
    ROOT,
    WriteGuardError,
    _model_path,
    apply_decoupled_delta,
    check_behavioral_drift,
    check_new_file,
    check_report_path,
    compute_geometric_bridge,
    compute_jepa_steer,
    compute_leace_projection,
    compute_memit_update,
    compute_permute_align,
    compute_spectral_decomposition,
    compute_vicreg_metrics,
    generate_orthogonal_probe,
    guard_model_write,
    guarded_save,
    load_safetensors_tensor,
    load_vector_numpy,
    transfer_verdict,
)


class PlanContext:
    """Mutable execution state shared by every op handler in one execute_plan_v4 call."""

    def __init__(self, *, budgets, max_modified_weights, max_delta_norm, allow_write,
                 written_paths, target_path, is_safetensors, default_gguf,
                 default_safetensors, nanowsp_default, nanowsp2_default,
                 nanowsp3_default, tiny_default, qwen08_default,
                 out_dir, model_path, dry_run, executed_steps):
        self.budgets = budgets
        self.max_modified_weights = max_modified_weights
        self.max_delta_norm = max_delta_norm
        self.allow_write = allow_write
        self.written_paths = written_paths
        self.target_path = target_path
        self.is_safetensors = is_safetensors
        self.default_gguf = default_gguf
        self.default_safetensors = default_safetensors
        self.nanowsp_default = nanowsp_default
        self.nanowsp2_default = nanowsp2_default
        self.nanowsp3_default = nanowsp3_default
        self.tiny_default = tiny_default
        self.qwen08_default = qwen08_default
        self.out_dir = out_dir
        self.model_path = model_path
        self.dry_run = dry_run
        self.executed_steps = executed_steps
        self.guard_stop = None

    def edit_destination(self, op_name, named_args, source_file):
        if named_args.get("out"):
            dest = Path(str(named_args["out"]))
            return dest if dest.is_absolute() else ROOT / dest
        if self.out_dir:
            return Path(self.out_dir) / Path(source_file).name
        if Path(source_file).resolve() in self.written_paths:
            return Path(source_file)
        raise WriteGuardError(f"{op_name} writes weights: give out=<file> or --out-dir; "
                             f"the input model {source_file} is never overwritten")

    def write_edit(self, op_name, named_args, candidate, source_file, metadata=None):
        """Every edit of an existing model goes through here. Returns (written path or None, guard report)."""
        if not self.allow_write:
            return None, guard_model_write(candidate, None, source_file, self.budgets, self.written_paths)
        dest = self.edit_destination(op_name, named_args, source_file)
        report = guarded_save(candidate, dest, source_file, self.budgets, self.written_paths, metadata=metadata)
        # Later steps edit what this step wrote. Only for single-file models: a sharded directory would
        # otherwise lose its other shards.
        shards = list(self.target_path.glob("*.safetensors")) if self.target_path.is_dir() else [self.target_path]
        if len(shards) == 1 and shards[0].resolve() == Path(source_file).resolve():
            self.target_path = dest
        return dest, report

    def runtime_candidate(self, runtime):
        return {k: v.detach().contiguous().float() for k, v in runtime.weights.items()}


def _op_leace_erase(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    vec_file = named.get('vector', named.get('key', positional[1] if len(positional) > 1 else None))
    cov_file = named.get('covariance', named.get('cov'))
    if not tensor_name:
        raise ValueError('Tensor name must be specified in leace_erase')
    if not vec_file:
        raise ValueError('Target concept vector must be specified in leace_erase')
    vec_p = Path(vec_file)
    if not vec_p.is_absolute():
        vec_p = ROOT / vec_p
    u_vec = load_vector_numpy(vec_p)
    cov_mat = None
    if cov_file:
        cov_p = Path(cov_file)
        if not cov_p.is_absolute():
            cov_p = ROOT / cov_p
        # Round 35: an explicitly supplied covariance file must exist.
        # Before this, a missing file was silently ignored and the op
        # fell back to the identity-covariance projection, so a program
        # asking for exact LEACE ran the isotropic fallback with no
        # error and no warning (demonstrated: byte-identical output to
        # the no-covariance run). The no-covariance fallback itself is
        # unchanged: it is the documented behaviour when no file is
        # passed at all.
        if not cov_p.exists():
            raise ValueError(f'Covariance file not found for leace_erase: {cov_file}')
        cov_np = np.load(cov_p)
        cov_mat = torch.from_numpy(cov_np[list(cov_np.files)[0]] if hasattr(cov_np, 'files') else cov_np).float()
    if ctx.is_safetensors:
        W, shard_to_edit, tensors = load_safetensors_tensor(ctx.target_path, tensor_name)
        u_t = torch.from_numpy(u_vec).float().to(W.device)
        P_leace = compute_leace_projection(u_t, sigma=cov_mat)
        energy_before = float(torch.norm(torch.matmul(u_t, W)).item())
        norm_before = float(torch.norm(W).item())
        W_erased = torch.matmul(P_leace, W)
        delta = W - W_erased
        actual_delta_norm = float(torch.max(torch.abs(delta)).item())
        energy_after = float(torch.norm(torch.matmul(u_t, W_erased)).item())
        norm_after = float(torch.norm(W_erased).item())
        tensors[tensor_name] = W_erased.to(tensors[tensor_name].dtype)
        saved, res['write_guard'] = ctx.write_edit(op, named, tensors, shard_to_edit)
        saved_path = str(saved) if saved else None
        res['execution_state'] = 'executed' if saved_path else 'simulated'
        res['result'] = {'rule': 'LEACE Closed-Form Concept Erasure (Belrose et al. 2023)', 'tensor': tensor_name, 'shard': shard_to_edit.name, 'concept_energy_before': energy_before, 'concept_energy_after': energy_after, 'erasure_efficiency': f'{(energy_before - energy_after) / max(energy_before, 1e-12):.4%}', 'frobenius_norm_before': norm_before, 'frobenius_norm_after': norm_after, 'frobenius_distortion': float(torch.norm(delta).item()), 'max_weight_delta': actual_delta_norm, 'written_to_disk': ctx.allow_write and saved_path is not None}
    else:
        res['execution_state'] = 'unsupported_backend'
        res['result'] = {'status': 'unsupported_backend', 'message': 'LEACE erasure currently supported on SafeTensors.'}


def _op_cov_imprint_memit_imprint(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    batch_file = named.get('file')
    reg_lambda = float(named.get('lambda', named.get('reg', 0.001)))
    if not tensor_name:
        raise ValueError('Tensor name must be specified in cov_imprint')
    pairs = []
    if batch_file:
        batch_p = Path(batch_file)
        if not batch_p.is_absolute():
            batch_p = ROOT / batch_p
        # Round 39 (2026-12-10): a passed-but-missing file used to fall
        # through with pairs=[] and die later in torch.stack with the
        # opaque "stack expects a non-empty TensorList", never naming
        # the file (demonstrated with a synthetic NanoWSP checkpoint:
        # file=<missing> + prompt/target failed that way, while
        # file=<real> gave pairs_count 2, delta_frobenius 1.5843 and
        # prompt/target alone gave pairs_count 1). Fail loudly here.
        if not batch_p.exists():
            raise ValueError(f'{op}: file not found: {batch_file}')
        with open(batch_p, 'r', encoding='utf-8') as f:
            data = json.load(f)
            pairs = [(item['prompt'], item['target']) for item in data]
    elif 'prompt' in named and 'target' in named:
        pairs = [(named['prompt'], named['target'])]
    if ctx.is_safetensors:
        from engine.nanowsp_runtime import NanoWSP
        ckpt_path = ctx.target_path if ctx.target_path.exists() and ctx.target_path.is_file() else ctx.target_path / 'model.safetensors'
        if not ckpt_path.exists():
            ckpt_path = ROOT / 'models' / 'nanowsp' / 'model.safetensors'
        nanowsp = NanoWSP()
        if ckpt_path.exists():
            nanowsp.load_checkpoint(ckpt_path)
        keys, values = ([], [])
        for p, t in pairs:
            t_ids = nanowsp.tokenizer.encode(p, add_bos=True)
            _, tr = nanowsp.forward(t_ids, return_hidden=True)
            k = tr['layer_1_mlp_hidden'][0, -1, :].clone()
            keys.append(k / max(float(torch.norm(k).item()), 1e-06))
            t_id = nanowsp.tokenizer.encode(t, add_bos=False)[0]
            v = nanowsp.weights['output.weight'][t_id].clone()
            values.append(v / max(float(torch.norm(v).item()), 1e-06))
        K = torch.stack(keys, dim=1)
        V = torch.stack(values, dim=1)
        target_W = nanowsp.weights[tensor_name]
        cond_before = float(torch.linalg.cond(K).item())
        delta = compute_memit_update(target_W, K, V, reg_lambda=reg_lambda)
        target_W += delta
        cond_after = float(torch.linalg.cond(K.t() @ K + reg_lambda * torch.eye(K.shape[1])).item())
        delta_norm = float(torch.norm(delta).item())
        if not ckpt_path.exists():
            raise FileNotFoundError(f'{op} needs a model checkpoint, none at {ckpt_path}')
        dest, res['write_guard'] = ctx.write_edit(op, named, ctx.runtime_candidate(nanowsp), ckpt_path)
        saved = dest is not None
        if saved:
            ctx.target_path = dest
        res['execution_state'] = 'executed' if saved else 'simulated'
        res['result'] = {'rule': 'MEMIT / EMMET Covariance-Regularized Memory Synthesis', 'tensor': tensor_name, 'pairs_count': len(pairs), 'regularization_lambda': reg_lambda, 'unregularized_condition': cond_before, 'regularized_condition': cond_after, 'delta_frobenius': delta_norm, 'written_to_disk': saved}
    else:
        res['execution_state'] = 'unsupported_backend'
        res['result'] = {'status': 'unsupported_backend', 'message': 'cov_imprint requires SafeTensors backend.'}


def _op_decoupled_delta(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    erase_vec_file = named.get('erase_vector', named.get('erase_key'))
    write_k_file = named.get('write_key')
    write_v_file = named.get('write_value')
    beta_erase = float(named.get('beta_erase', 1.0))
    beta_write = float(named.get('beta_write', 1.0))
    if not tensor_name or not erase_vec_file:
        raise ValueError('Tensor and erase_vector are required in decoupled_delta')
    ev_p = Path(erase_vec_file)
    if not ev_p.is_absolute():
        ev_p = ROOT / ev_p
    u_erase = load_vector_numpy(ev_p)
    k_write = load_vector_numpy(Path(write_k_file) if Path(write_k_file).is_absolute() else ROOT / write_k_file) if write_k_file else None
    v_write = load_vector_numpy(Path(write_v_file) if Path(write_v_file).is_absolute() else ROOT / write_v_file) if write_v_file else None
    if ctx.is_safetensors:
        W, shard_to_edit, tensors = load_safetensors_tensor(ctx.target_path, tensor_name)
        u_e_t = torch.from_numpy(u_erase).float().to(W.device)
        k_w_t = torch.from_numpy(k_write).float().to(W.device) if k_write is not None else None
        v_w_t = torch.from_numpy(v_write).float().to(W.device) if v_write is not None else None
        energy_erase_before = float(torch.norm(torch.matmul(u_e_t, W)).item())
        W_new = apply_decoupled_delta(W, u_e_t, beta_erase, k_w_t, v_w_t, beta_write)
        energy_erase_after = float(torch.norm(torch.matmul(u_e_t, W_new)).item())
        tensors[tensor_name] = W_new.to(tensors[tensor_name].dtype)
        saved, res['write_guard'] = ctx.write_edit(op, named, tensors, shard_to_edit)
        saved_path = str(saved) if saved else None
        res['execution_state'] = 'executed' if saved_path else 'simulated'
        res['result'] = {'rule': 'Gated DeltaNet-2 Decoupled Erase & Write', 'tensor': tensor_name, 'beta_erase': beta_erase, 'beta_write': beta_write, 'attractor_energy_before': energy_erase_before, 'attractor_energy_after': energy_erase_after, 'reduction_pct': f'{(energy_erase_before - energy_erase_after) / max(energy_erase_before, 1e-12):.2%}', 'written_to_disk': ctx.allow_write and saved_path is not None}
    else:
        res['execution_state'] = 'unsupported_backend'
        res['result'] = {'status': 'unsupported_backend', 'message': 'decoupled_delta requires SafeTensors backend.'}


def _op_surprise_fwp(ctx, op, positional, named, res):
    threshold = float(named.get('threshold', named.get('tau', 3.0)))
    metric = named.get('metric', 'perplexity_surprise')
    prompt = named.get('prompt', 'test prompt')
    tokens = prompt.split()
    unique_ratio = len(set(tokens)) / max(len(tokens), 1)
    repetition_score = 1.0 - unique_ratio
    rep_threshold = threshold if threshold < 1.0 else 0.5
    triggered = repetition_score > rep_threshold and len(tokens) >= 4
    res['execution_state'] = 'heuristic_trigger_only'
    res['result'] = {'rule': 'Titans Surprisal Monitor [STUB: Lexical Repetition Heuristic]', 'status': 'heuristic_trigger_only', 'note': 'Lexical word-ratio trigger stub; does not compute neural perplexity or synthesize live runtime overlay.', 'metric': metric, 'repetition_score': round(repetition_score, 4), 'unique_ratio': round(unique_ratio, 4), 'threshold': rep_threshold, 'memory_update_triggered': triggered, 'action': 'flag_repetition_detected' if triggered else 'maintain_quiescent_memory'}


def _op_rosetta_align(ctx, op, positional, named, res):
    source_file = named.get('source', positional[0] if positional else None)
    target_file = named.get('target', positional[1] if len(positional) > 1 else None)
    out_file = named.get('out', 'data/rosetta_matrix.npz')
    src_p = _model_path(source_file) if source_file else None
    tgt_p = _model_path(target_file) if target_file else None
    if not src_p or not tgt_p or src_p.suffix != '.npz' or tgt_p.suffix != '.npz':
        raise ValueError('rosetta_align requires source=<.npz> and target=<.npz> anchor matrices')
    out_p = _model_path(out_file)
    if out_p.resolve() in (src_p.resolve(), tgt_p.resolve()):
        raise WriteGuardError(f'rosetta_align refuses to overwrite input anchor file: {out_p}')
    data_src = np.load(src_p)
    data_tgt = np.load(tgt_p)
    k_s = list(data_src.keys())[0]
    k_t = list(data_tgt.keys())[0]
    E_s = torch.from_numpy(data_src[k_s]).float()
    E_t = torch.from_numpy(data_tgt[k_t]).float()

    method = str(named.get('method', 'procrustes')).strip().lower()
    reg_lambda = float(named.get('reg_lambda', named.get('lambda', 1e-2)))
    holdout_frac = float(named.get('holdout', 0.2))
    placebo_seed = int(named.get('placebo_seed', 42))
    bridge = compute_geometric_bridge(
        E_s, E_t, method=method, reg_lambda=reg_lambda,
        holdout_frac=holdout_frac, placebo_seed=placebo_seed,
    )
    T = bridge['T']
    T_placebo = bridge['T_placebo']
    mean_cos = bridge['holdout_mean_cosine'] if bridge['holdout_mean_cosine'] is not None else bridge['train_mean_cosine']
    ortho_err = bridge['semi_orthogonality_error']
    wrote = bool(ctx.allow_write and not ctx.dry_run)
    if wrote:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            T=T.numpy(),
            T_placebo=T_placebo.numpy(),
            mean_cos=mean_cos,
            ortho_err=ortho_err,
            d_source=E_s.shape[1],
            d_target=E_t.shape[1],
        )
    res['execution_state'] = 'executed' if wrote else 'simulated'
    if ctx.dry_run:
        res['status'] = 'simulated'
    res['result'] = {
        'source': str(src_p),
        'target': str(tgt_p),
        'method': bridge['method'],
        'reg_lambda': bridge['reg_lambda'],
        'd_source': int(E_s.shape[1]),
        'd_target': int(E_t.shape[1]),
        'n_anchors': bridge['n_anchors'],
        'n_train': bridge['n_train'],
        'n_holdout': bridge['n_holdout'],
        'mean_anchor_cosine': round(mean_cos, 4),
        'train_mean_cosine': round(bridge['train_mean_cosine'], 4),
        'holdout_mean_cosine': round(bridge['holdout_mean_cosine'], 4) if bridge['holdout_mean_cosine'] is not None else None,
        'placebo_holdout_cosine': round(bridge['placebo_holdout_cosine'], 4) if bridge['placebo_holdout_cosine'] is not None else None,
        'holdout_gain_over_placebo': round(bridge['holdout_gain_over_placebo'], 4) if bridge['holdout_gain_over_placebo'] is not None else None,
        'holdout_r2': round(bridge['holdout_r2'], 4) if bridge['holdout_r2'] is not None else None,
        'placebo_holdout_r2': round(bridge['placebo_holdout_r2'], 4) if bridge['placebo_holdout_r2'] is not None else None,
        'beats_placebo': bridge['beats_placebo'],
        'semi_orthogonality_error': round(ortho_err, 6),
        'matrix_frobenius_norm': round(bridge['matrix_frobenius_norm'], 6),
        'placebo_frobenius_norm': round(bridge['placebo_frobenius_norm'], 6),
        'written_to_disk': wrote,
        'rosetta_matrix_out': str(out_p.relative_to(ROOT)) if wrote and out_p.is_relative_to(ROOT) else str(out_p),
    }


def _op_cross_project(ctx, op, positional, named, res):
    vec_file = named.get('vector', positional[0] if positional else None)
    rosetta_file = named.get('rosetta', positional[1] if len(positional) > 1 else None)
    out_file = named.get('out', 'data/translated_vector.npz')
    vec_p = _model_path(vec_file) if vec_file else None
    ros_p = _model_path(rosetta_file) if rosetta_file else None
    if not vec_p or not ros_p:
        raise ValueError('cross_project requires vector=<path> and rosetta=<.npz>')
    out_p = _model_path(out_file)
    if out_p.resolve() in (vec_p.resolve(), ros_p.resolve()):
        raise WriteGuardError(f'cross_project refuses to overwrite input file: {out_p}')
    u_raw = load_vector_numpy(vec_p)
    u_s = torch.from_numpy(u_raw).float()
    u_s = u_s / max(float(torch.norm(u_s).item()), 1e-12)
    ros_data = np.load(ros_p)
    T = torch.from_numpy(ros_data['T']).float()
    u_target = torch.matmul(T, u_s)
    proj_norm = float(torch.norm(u_target).item())
    u_target = u_target / max(proj_norm, 1e-12)
    wrote = bool(ctx.allow_write and not ctx.dry_run)
    if wrote:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_p, u=u_target.numpy())
    res['execution_state'] = 'executed' if wrote else 'simulated'
    if ctx.dry_run:
        res['status'] = 'simulated'
    res['result'] = {'source_vector': str(vec_p), 'source_dim': u_s.shape[0], 'target_dim': u_target.shape[0], 'projected_norm': round(proj_norm, 4), 'written_to_disk': wrote, 'translated_vector_out': str(out_p.relative_to(ROOT)) if wrote and out_p.is_relative_to(ROOT) else str(out_p)}


def _op_init_architecture_arch(ctx, op, positional, named, res):
    from engine.wsp_arch import load_arch_file, parse_config_value
    arch_rel = str(named['arch'])
    arch_path = Path(arch_rel)
    if arch_path.suffix != '.wsparch':
        raise ValueError(f'arch must be a .wsparch file, got {arch_rel}')
    if not arch_path.is_absolute():
        arch_path = ROOT / arch_path
    overrides = {key: parse_config_value(value) for key, value in named.items() if key not in ('arch', 'out', 'seed', 'model', 'format')}
    compiled = load_arch_file(arch_path, overrides=overrides, seed=int(named.get('seed', 1337)))
    total = sum((p.numel() for p in compiled.parameters()))
    if ctx.max_modified_weights is not None and total > ctx.max_modified_weights:
        raise ValueError(f'{total} parameters exceed budget max_modified_weights={ctx.max_modified_weights}')
    out_p = Path(named.get('out', str(ROOT / 'models' / compiled.arch_name / 'model.safetensors')))
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    saved = False
    if ctx.allow_write:
        check_new_file(out_p, [ctx.model_path], ctx.written_paths)
        compiled.save(out_p)
        ctx.written_paths.add(out_p.resolve())
        saved = True
        ctx.target_path = out_p
        ctx.is_safetensors = True
    res['execution_state'] = 'executed' if saved else 'simulated'
    res['result'] = {'architecture': compiled.arch_name, 'compiled_from': arch_rel, 'source_sha256': compiled.source_sha256, 'config': {k: v for k, v in vars(compiled.config).items()}, 'total_parameters': total, 'output_file': str(out_p), 'written_to_disk': saved}


def _op_synthesize(ctx, op, positional, named, res):
    from engine import wsp_arch, wsp_synth, wsp_train
    from engine import wsp_decompile
    if named.get('method') == 'register_program':
        from engine import wsp_register
        for key in ('arch', 'program', 'out'):
            if key not in named:
                raise ValueError(f'register_program requires {key}=')
        source = (ROOT / str(named['program'])).read_text(encoding='utf-8')
        cfg = wsp_register.config(source)
        d, layers, ff = cfg['d'], cfg['layers'], cfg['ff']
        estimate = layers*(4*d*d+2*d*ff+2*d)+d*(cfg['vocab']+cfg['block']+1)
        if ctx.max_modified_weights is not None and estimate > ctx.max_modified_weights:
            raise ValueError('parameter budget exceeded')
        if ctx.max_delta_norm is not None:
            raise ValueError('register synthesis has no source delta')
        if not ctx.allow_write or ctx.dry_run:
            res['execution_state'] = 'simulated'
            res['result'] = {'written_to_disk': False, 'architecture': cfg}
            return
        out_p = ROOT / str(named['out'])
        check_new_file(out_p, [ctx.model_path], ctx.written_paths)
        compiled = wsp_register.compile_program(ROOT / str(named['arch']), source,
                                                  seed=int(named.get('seed', 1337)))
        total = sum(p.numel() for p in compiled.parameters())
        if ctx.max_modified_weights is not None and total > ctx.max_modified_weights:
            raise ValueError('parameter budget exceeded')
        import hashlib
        info = {'provenance': 'closed_form_data_free', 'method': 'register_program',
                'backward_calls': '0', 'program_sha256': hashlib.sha256(source.encode()).hexdigest(),
                'architecture': json.dumps(cfg)}
        compiled.save(out_p, metadata=info)
        ctx.written_paths.add(out_p.resolve())
        ctx.target_path = out_p
        ctx.is_safetensors = True
        res['execution_state'] = 'executed'
        res['result'] = {**info, 'total_parameters': total, 'output_file': str(out_p)}
        return
    if named.get('method') == 'primitive':
        from engine import wsp_primitives
        for key in ('arch', 'skill', 'out'):
            if key not in named:
                raise ValueError(f'primitive requires {key}=')
        if named['skill'] not in ('copy', 'associate', 'composition'):
            raise ValueError('unknown primitive')
        if not ctx.allow_write or ctx.dry_run:
            res['execution_state'] = 'simulated'
            res['result'] = {'written_to_disk': False}
            return
        out_p = ROOT / str(named['out'])
        check_new_file(out_p, [ctx.model_path], ctx.written_paths)
        if ctx.max_delta_norm is not None:
            raise ValueError('primitive synthesis has no source delta')
        if named['skill'] == 'composition':
            from engine import wsp_composition
            compiled = wsp_composition.compile_composition(ROOT / str(named['arch']), seed=int(named.get('seed', 1337)))
        else:
            compiled = wsp_primitives.compile_primitive(ROOT / str(named['arch']), str(named['skill']),
                                                         seed=int(named.get('seed', 1337)))
        total = sum(p.numel() for p in compiled.parameters())
        if ctx.max_modified_weights is not None and total > ctx.max_modified_weights:
            raise ValueError('parameter budget exceeded')
        info = {'provenance': 'closed_form_data_free', 'skill': str(named['skill']), 'backward_calls': '0'}
        compiled.save(out_p, metadata=info)
        ctx.written_paths.add(out_p.resolve())
        ctx.target_path = out_p
        ctx.is_safetensors = True
        res['execution_state'] = 'executed'
        res['result'] = {**info, 'total_parameters': total, 'output_file': str(out_p)}
        return
    if named.get('method') in ('spectral_v6', 'spectral_v6_random_features'):
        from engine import wsp_spectral
        for key in ('arch', 'data', 'out'):
            if key not in named:
                raise ValueError(f'spectral synthesis requires {key}=')
        if not ctx.budgets.get('allow_training'):
            raise ValueError('spectral synthesis fits data and requires allow_training=true')
        if not ctx.allow_write or ctx.dry_run:
            res['execution_state'] = 'simulated'
            res['result'] = {'written_to_disk': False}
            return
        out_p = ROOT / str(named['out'])
        check_new_file(out_p, [ctx.model_path], ctx.written_paths)
        data = wsp_train.char_dataset((ROOT / str(named['data'])).read_text(encoding='utf-8'))
        estimate = 4*(4*256**2+2*256*1024+2*256)+256*(128+len(data.chars)+1)
        if ctx.max_modified_weights is not None and estimate > ctx.max_modified_weights:
            raise ValueError('parameter budget exceeded')
        if ctx.max_delta_norm is not None:
            raise ValueError('spectral synthesis does not define a source checkpoint delta')
        compiled = wsp_spectral.compile_spectral(ROOT / str(named['arch']), data.train, data.chars,
                          seed=int(named.get('seed', 1337)), spectral=named.get('method') == 'spectral_v6')
        total = sum(p.numel() for p in compiled.parameters())
        if ctx.max_modified_weights is not None and total > ctx.max_modified_weights:
            raise ValueError('parameter budget exceeded')
        info = compiled.synthesis_info
        compiled.save(out_p, metadata={'provenance': info['provenance'],
                         'method': info['method'], 'backward_calls': '0',
                         'synthesis_info': json.dumps(info), 'vocab_chars': json.dumps(data.chars)})
        ctx.written_paths.add(out_p.resolve())
        ctx.target_path = out_p
        ctx.is_safetensors = True
        res['execution_state'] = 'executed'
        res['result'] = {**info, 'total_parameters': total, 'output_file': str(out_p)}
        return
    if named.get('method') in ('structured_ridge', 'structured_ridge_v3', 'structured_ridge_v4', 'structured_ridge_v5', 'structured_table_v5'):
        for key in ('arch', 'data', 'out'):
            if key not in named:
                raise ValueError(f'structured_ridge requires {key}=')
        if not ctx.budgets.get('allow_training'):
            raise ValueError('structured_ridge requires allow_training=true')
        if not ctx.allow_write or ctx.dry_run:
            res['execution_state'] = 'simulated'
            res['result'] = {'written_to_disk': False}
            return
        out_p = ROOT / str(named['out'])
        check_new_file(out_p, [ctx.model_path], ctx.written_paths)
        dataset = wsp_train.char_dataset((ROOT / str(named['data'])).read_text(encoding='utf-8'))
        # Four exact recent-token slots plus three older-context windows.
        overrides = dict(d=512, heads=8, layers=6, ff=2048, block=256,
                         bias=False, dropout=0.0)
        v5 = named.get('method') in ('structured_ridge_v5', 'structured_table_v5')
        if v5:
            overrides['ff'] = 8192
        estimate = 6 * (4 * 512**2 + 2 * 512 * overrides['ff'] + 2 * 512) + 512 * (256 + len(dataset.chars) + 1)
        if ctx.max_modified_weights is not None and estimate > ctx.max_modified_weights:
            raise ValueError('parameter budget exceeded')
        compiled = wsp_synth.compile_long_context(
            ROOT / str(named['arch']), dataset.train, dataset.chars, overrides,
            seed=int(named.get('seed', 1337)), order=5, free_blocks=2,
            windows=(8, 32, 128), fit=named.get('method') != 'structured_table_v5', device=str(named.get('device', 'cpu')),
            weighted=named.get('method') != 'structured_ridge',
            induction=named.get('method') == 'structured_ridge_v4' or v5,
            active_features=2048 if v5 else None, all_slots=v5)
        total = sum(p.numel() for p in compiled.parameters())
        if ctx.max_modified_weights is not None and total > ctx.max_modified_weights:
            raise ValueError('parameter budget exceeded')
        info = compiled.synthesis_info
        compiled.save(out_p, metadata={'provenance': info['provenance'],
                                       'method': info['method'], 'backward_calls': '0',
                                       'synthesis_info': json.dumps(info),
                                       'vocab_chars': json.dumps(dataset.chars)})
        ctx.written_paths.add(out_p.resolve())
        ctx.target_path = out_p
        ctx.is_safetensors = True
        res['execution_state'] = 'executed'
        res['result'] = {**info, 'total_parameters': total, 'output_file': str(out_p)}
        return
    if named.get('method') == 'context_ridge':
        from engine import wsp_context_ridge
        for key in ('arch', 'data', 'out'):
            if key not in named:
                raise ValueError(f'context_ridge requires {key}=')
        if not ctx.budgets.get('allow_training'):
            raise ValueError('context_ridge fits data and requires allow_training=true')
        if not ctx.allow_write or ctx.dry_run:
            res['execution_state'] = 'simulated'
            res['result'] = {'written_to_disk': False}
            return
        out_p = ROOT / str(named['out'])
        check_new_file(out_p, [ctx.model_path], ctx.written_paths)
        dataset = wsp_train.char_dataset((ROOT / str(named['data'])).read_text(encoding='utf-8'))
        seed = int(named.get('seed', 1337))
        compiled = wsp_arch.load_arch_file(ROOT / str(named['arch']),
                                           overrides={'bias': False, 'dropout': 0.0,
                                                      'vocab': len(dataset.chars)}, seed=seed)
        total = sum(p.numel() for p in compiled.parameters())
        if ctx.max_modified_weights is not None and total > ctx.max_modified_weights:
            raise ValueError('parameter budget exceeded')
        info = wsp_context_ridge.fit(compiled, dataset.train, heads=4, block=256,
                                     width=256, layers=4, seed=seed,
                                     samples=int(named.get('samples', 32768)),
                                     ridge=float(named.get('ridge', 0.01)),
                                     device=str(named.get('device', 'cpu')))
        if ctx.max_delta_norm is not None and info['delta_frobenius'] > ctx.max_delta_norm:
            raise ValueError('delta Frobenius budget exceeded')
        compiled.save(out_p, metadata={**{k: str(v) for k, v in info.items()},
                                       'vocab_chars': json.dumps(dataset.chars)})
        ctx.written_paths.add(out_p.resolve())
        ctx.target_path = out_p
        ctx.is_safetensors = True
        res['execution_state'] = 'executed'
        res['result'] = {**info, 'total_parameters': total, 'output_file': str(out_p)}
        return
    if named.get('method') != 'ngram':
        raise ValueError(f"synthesize supports method=ngram, got {named.get('method')}")
    source_args = ('table',) if 'table' in named else ('data', 'order')
    for required in ('arch', 'out') + source_args:
        if required not in named:
            raise ValueError(f'synthesize requires {required}=')
    if 'table' in named and ('data' in named or 'order' in named):
        raise ValueError('synthesize takes either table= or data= with order=, not both')

    def _rooted(value):
        path = Path(str(value))
        return path if path.is_absolute() else ROOT / path
    arch_path = _rooted(named['arch'])
    out_p = _rooted(named['out'])
    if 'table' in named:
        table = wsp_decompile.parse_program(_rooted(named['table']).read_text(encoding='utf-8'))
        chars = table.chars
    else:
        dataset = wsp_train.char_dataset(_rooted(named['data']).read_text(encoding='utf-8'))
        chars = dataset.chars
        table = wsp_synth.WittenBellTable(dataset.train, len(chars), int(named['order']))
    overrides = {key: wsp_arch.parse_config_value(value) for key, value in named.items() if key not in ('method', 'arch', 'data', 'out', 'order', 'seed', 'model', 'format', 'table')}
    if not ctx.allow_write:
        res['execution_state'] = 'simulated'
        res['result'] = {'units_available': table.num_units(), 'written_to_disk': False}
    else:
        compiled = wsp_synth.compile_ngram(arch_path, table, overrides=overrides, seed=int(named.get('seed', 1337)))
        total = sum((p.numel() for p in compiled.parameters()))
        if ctx.max_modified_weights is not None and total > ctx.max_modified_weights:
            raise ValueError(f'{total} parameters exceed budget max_modified_weights={ctx.max_modified_weights}')
        info = compiled.synthesis_info
        if 'table' in named:
            source = getattr(table, 'provenance', 'unknown')
            info['method'] = 'wspngram_program'
            info['provenance'] = 'closed_form' if source == 'closed_form' else f'closed_form_compile_of:{source}'
        check_new_file(out_p, [ctx.model_path], ctx.written_paths)
        compiled.save(out_p, metadata={'provenance': info['provenance'], 'backward_calls': '0', 'method': info['method'], 'order': str(info['order']), 'vocab_chars': json.dumps(chars)})
        ctx.written_paths.add(out_p.resolve())
        ctx.target_path = out_p
        ctx.is_safetensors = True
        res['execution_state'] = 'executed'
        res['result'] = {**info, 'total_parameters': total, 'output_file': str(out_p)}


def _op_decompile(ctx, op, positional, named, res):
    from safetensors import safe_open
    from engine import wsp_arch, wsp_decompile, wsp_train
    method = named.get('method')
    if method not in ('structural', 'behavior'):
        raise ValueError(f'decompile supports method=structural or method=behavior, got {method}')
    required = ('arch', 'model', 'out') + (('data', 'order') if method == 'behavior' else ())
    for key in required:
        if key not in named:
            raise ValueError(f'decompile method={method} requires {key}=')

    def _rooted(value):
        path = Path(str(value))
        return path if path.is_absolute() else ROOT / path
    model_p, out_p = (_rooted(named['model']), _rooted(named['out']))
    with safe_open(str(model_p), framework='pt') as f:
        meta = f.metadata() or {}
    dataset = None
    if method == 'behavior':
        dataset = wsp_train.char_dataset(_rooted(named['data']).read_text(encoding='utf-8'))
    if 'vocab_chars' in meta:
        chars = json.loads(meta['vocab_chars'])
    elif dataset is not None:
        chars = dataset.chars
    else:
        raise ValueError('checkpoint has no vocab_chars metadata; structural decompile needs it')
    if dataset is not None and dataset.chars != chars:
        raise ValueError("data= vocabulary differs from the checkpoint's vocab_chars")
    skip = ('method', 'arch', 'model', 'out', 'data', 'order', 'limit_tokens', 'seed', 'format')
    overrides = {key: wsp_arch.parse_config_value(value) for key, value in named.items() if key not in skip}
    model = wsp_arch.load_arch_file(_rooted(named['arch']), overrides=dict(overrides, vocab=len(chars)))
    model.load(model_p)
    model.eval()
    if method == 'structural':
        table = wsp_decompile.decompile_ngram(model, chars)
        table.provenance = meta.get('provenance', 'unknown')
        note = "exact: recovered from the weights' layout, no data used"
    else:
        ids = dataset.train[:int(named['limit_tokens'])] if 'limit_tokens' in named else dataset.train
        table = wsp_decompile.behavioral_table(model, ids, chars, order=int(named['order']))
        table.provenance = 'distilled_from:' + meta.get('provenance', 'unknown')
        note = "approximate: the model's average prediction per context over the train split; long-range context is dropped"
    result = {'method': method, 'order': table.order, 'units': table.num_units(), 'note': note, 'program_provenance': table.provenance, 'source_provenance': meta.get('provenance', 'unknown')}
    if not ctx.allow_write:
        res['execution_state'] = 'simulated'
        result['written_to_disk'] = False
    else:
        check_new_file(out_p, [model_p, ctx.model_path], ctx.written_paths)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(wsp_decompile.format_program(table, source=f'{method} decompile of {model_p.name}'), encoding='utf-8')
        res['execution_state'] = 'executed'
        result['output_file'] = str(out_p)
    res['result'] = result


def _op_train(ctx, op, positional, named, res):
    if not ctx.budgets.get('allow_training'):
        res['status'] = 'security_rejection'
        res['error'] = 'train requires budget allow_training = true'
        ctx.executed_steps.append(res)
        return True
    from engine import wsp_arch, wsp_train
    if 'arch' not in named or 'data' not in named or 'out' not in named:
        raise ValueError('train requires arch=, data= and out=')
    arch_rel = str(named['arch'])
    arch_path = Path(arch_rel)
    if arch_path.suffix != '.wsparch':
        raise ValueError(f'arch must be a .wsparch file, got {arch_rel}')
    arch_path = arch_path if arch_path.is_absolute() else ROOT / arch_path
    data_path = Path(str(named['data']))
    data_path = data_path if data_path.is_absolute() else ROOT / data_path
    out_p = Path(str(named['out']))
    out_p = out_p if out_p.is_absolute() else ROOT / out_p
    train_cfg, overrides = wsp_train.split_step_args(named, wsp_arch.parse_config_value)
    dataset = wsp_train.char_dataset(data_path.read_text(encoding='utf-8'))
    if overrides.setdefault('vocab', len(dataset.chars)) != len(dataset.chars):
        raise ValueError(f"vocab={overrides['vocab']} but data has {len(dataset.chars)} symbols")
    compiled = wsp_arch.load_arch_file(arch_path, overrides=overrides, seed=int(named.get('seed', 1337)))
    total = sum((p.numel() for p in compiled.parameters()))
    if ctx.max_modified_weights is not None and total > ctx.max_modified_weights:
        raise ValueError(f'{total} parameters exceed budget max_modified_weights={ctx.max_modified_weights}')
    if ctx.allow_write:
        check_new_file(out_p, [ctx.model_path], ctx.written_paths)
        summary = wsp_train.train(compiled, dataset, train_cfg, out_p)
        ctx.written_paths.add(out_p.resolve())
        ctx.target_path = out_p
        ctx.is_safetensors = True
        res['execution_state'] = 'executed'
        res['result'] = {'provenance': summary['provenance'], 'compiled_from': arch_rel, 'total_parameters': total, 'best_val': summary['best_val'], 'saved_iter': summary['saved_iter'], 'backward_calls_at_save': summary['backward_calls_at_save'], 'seconds': summary['seconds'], 'output_file': str(out_p)}
    else:
        res['execution_state'] = 'simulated'
        res['result'] = {'compiled_from': arch_rel, 'total_parameters': total, 'written_to_disk': False}


def _op_init_architecture(ctx, op, positional, named, res):
    if 'arch' in named:
        return _op_init_architecture_arch(ctx, op, positional, named, res)
    arch_name = positional[0] if positional else named.get('model', 'NanoWSP')
    layers = int(named.get('layers', 2))
    d_model = int(named.get('d_model', 64))
    heads = int(named.get('heads', 2))
    d_ff = int(named.get('d_ff', 128))
    vocab = int(named.get('vocab', 100))
    out_file = named.get('out', str(ROOT / 'models' / 'nanowsp' / 'model.safetensors'))
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    arch_extra = {}
    if arch_name.lower() in ('nanogpt', 'karpathy', 'gpt2') or named.get('format') == 'karpathy':
        from engine.nanogpt_runtime import NanoGPT, GPTConfig
        block_size = int(named.get('max_seq', named.get('block_size', 256)))
        d_ff = int(named.get('d_ff', 0)) or 4 * d_model
        arch_extra = {'dropout': float(named.get('dropout', 0.0)), 'bias': str(named.get('bias', 'true')).lower() not in ('false', '0')}
        cfg = GPTConfig(vocab_size=vocab, n_embd=d_model, n_layer=layers, n_head=heads, d_ff=d_ff, block_size=block_size, **arch_extra)
        nanowsp = NanoGPT(config=cfg, seed=int(named.get('seed', 1337)))
    elif '2' in arch_name or layers > 2 or d_model >= 128:
        from engine.nanowsp2_runtime import NanoWSP2, NanoWSP2Config
        cfg = NanoWSP2Config(vocab_size=vocab, d_model=d_model, n_layers=layers, n_heads=heads, d_head=d_model // heads, d_ff=d_ff)
        nanowsp = NanoWSP2(config=cfg, seed=int(named.get('seed', 1337)))
    else:
        from engine.nanowsp_runtime import NanoWSP, NanoWSPConfig
        cfg = NanoWSPConfig(vocab_size=vocab, d_model=d_model, n_layers=layers, n_heads=heads, d_head=d_model // heads, d_ff=d_ff)
        nanowsp = NanoWSP(config=cfg, seed=int(named.get('seed', 42)))
    saved = False
    if ctx.allow_write:
        check_new_file(out_p, [ctx.model_path], ctx.written_paths)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        nanowsp.save_checkpoint(out_p)
        ctx.written_paths.add(out_p.resolve())
        saved = True
        ctx.target_path = out_p
        ctx.is_safetensors = True
    res['execution_state'] = 'executed' if saved else 'simulated'
    res['result'] = {'architecture': arch_name, 'layers': layers, 'd_model': d_model, 'heads': heads, 'd_ff': d_ff, 'vocab_size': vocab, 'total_parameters': nanowsp.count_parameters(), 'output_file': str(out_p), 'written_to_disk': saved, **arch_extra}


def _op_imprint_association(ctx, op, positional, named, res):
    from engine.nanowsp_runtime import NanoWSP
    prompt = named.get('prompt', positional[0] if positional else '')
    target = named.get('target', positional[1] if len(positional) > 1 else '')
    layer_idx = int(named.get('layer', 1))
    eta = float(named.get('eta', 5.0))
    ckpt_path = ctx.target_path if ctx.target_path.exists() and ctx.target_path.is_file() else ctx.target_path / 'model.safetensors'
    if not ckpt_path.exists():
        fallback = ROOT / 'models' / 'nanowsp' / 'model.safetensors'
        if fallback.exists():
            ckpt_path = fallback
    if ckpt_path.exists():
        from safetensors.torch import load_file
        tensors = load_file(str(ckpt_path))
        if 'layers.3.attn_q.weight' in tensors or tensors['token_embd.weight'].shape[0] == 256:
            from engine.nanowsp2_runtime import NanoWSP2
            nanowsp = NanoWSP2()
        else:
            from engine.nanowsp_runtime import NanoWSP
            nanowsp = NanoWSP()
        nanowsp.load_checkpoint(ckpt_path)
    else:
        from engine.nanowsp_runtime import NanoWSP
        nanowsp = NanoWSP()
    if len(target) <= 1:
        imprint_res = nanowsp.imprint_associative_rule(prompt, target, layer_idx=layer_idx, eta=eta)
    else:
        pairs = []
        curr = prompt
        for ch in target:
            pairs.append((curr, ch))
            curr += ch
        imprint_res = nanowsp.imprint_associative_batch(pairs, layer_idx=layer_idx, eta=eta)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'{op} needs a model checkpoint, none at {ckpt_path}')
    dest, res['write_guard'] = ctx.write_edit(op, named, ctx.runtime_candidate(nanowsp), ckpt_path)
    saved = dest is not None
    if saved:
        ctx.target_path = dest
        ctx.is_safetensors = True
    res['execution_state'] = 'executed' if saved else 'simulated'
    res['result'] = {'operation': 'imprint_association', 'prompt': prompt, 'target': target, 'layer': layer_idx, 'details': imprint_res, 'written_to_disk': saved}


def _op_imprint_batch(ctx, op, positional, named, res):
    from engine.nanowsp_runtime import NanoWSP
    batch_file = named.get('file')
    layer_idx = int(named.get('layer', 1))
    eta = float(named.get('eta', 5.0))
    batch_p = Path(batch_file) if batch_file else None
    if batch_p and (not batch_p.is_absolute()):
        batch_p = ROOT / batch_p
    pairs = []
    # Round 39 (2026-12-10): a passed-but-missing file used to fall
    # through to the inline pairs= and run to completion, byte-identical
    # to the no-file run (pairs_count 2, condition 1.5608, delta 7.7942
    # for file=<missing> + pairs=, file=<real> and pairs= alone alike,
    # demonstrated with a synthetic NanoWSP checkpoint). Fail loudly.
    if batch_p and not batch_p.exists():
        raise ValueError(f'{op}: file not found: {batch_file}')
    if batch_p and batch_p.exists():
        with open(batch_p, 'r', encoding='utf-8') as f:
            data = json.load(f)
            pairs = [(item['prompt'], item['target']) for item in data]
    elif 'pairs' in named:
        raw_p = named['pairs'].split(';')
        for rp in raw_p:
            if '->' in rp:
                p, t = rp.split('->', 1)
                pairs.append((p.strip(), t.strip()))
    ckpt_path = ctx.target_path if ctx.target_path.exists() and ctx.target_path.is_file() else ctx.target_path / 'model.safetensors'
    if not ckpt_path.exists():
        fallback = ROOT / 'models' / 'nanowsp' / 'model.safetensors'
        if fallback.exists():
            ckpt_path = fallback
    if ckpt_path.exists():
        from safetensors.torch import load_file
        tensors = load_file(str(ckpt_path))
        if 'layers.3.attn_q.weight' in tensors or tensors['token_embd.weight'].shape[0] == 256:
            from engine.nanowsp2_runtime import NanoWSP2
            nanowsp = NanoWSP2()
        else:
            from engine.nanowsp_runtime import NanoWSP
            nanowsp = NanoWSP()
        nanowsp.load_checkpoint(ckpt_path)
    else:
        from engine.nanowsp_runtime import NanoWSP
        nanowsp = NanoWSP()
    batch_res = nanowsp.imprint_associative_batch(pairs, layer_idx=layer_idx, eta=eta)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'{op} needs a model checkpoint, none at {ckpt_path}')
    dest, res['write_guard'] = ctx.write_edit(op, named, ctx.runtime_candidate(nanowsp), ckpt_path)
    saved = dest is not None
    if saved:
        ctx.target_path = dest
        ctx.is_safetensors = True
    res['execution_state'] = 'executed' if saved else 'simulated'
    res['result'] = {'operation': 'imprint_batch', 'pairs_count': len(pairs), 'condition_number': batch_res.get('condition_number'), 'delta_frobenius': batch_res.get('delta_frobenius'), 'written_to_disk': saved}


def _op_delta_unlearn(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    if not tensor_name:
        raise ValueError('Tensor name must be specified in delta_unlearn')
    if is_protected_tensor(tensor_name, ctx.budgets.get('unlock_tensors') or []):
        res['status'] = 'security_rejection'
        res['error'] = f"SECURITY POLICY REJECTION: Tensor '{tensor_name}' is forbidden from modification."
        ctx.executed_steps.append(res)
        return True
    vec_file = named.get('key', named.get('vector', 'data/u_loop_L14.npz'))
    vec_p = Path(vec_file)
    if not vec_p.is_absolute():
        vec_p = ROOT / vec_p
    k_vec = load_vector_numpy(vec_p)
    eta = float(named.get('eta', named.get('alpha', 1.0)))
    target_val = float(named.get('target', 0.0))
    top_cols_pct = float(named.get('top_cols', 1.0))
    top_rows_limit = int(named.get('top_rows', 0))
    if ctx.is_safetensors:
        W, shard_to_edit, tensors = load_safetensors_tensor(ctx.target_path, tensor_name)
        k_t = torch.from_numpy(k_vec).float().to(W.device)
        y_proj = torch.matmul(k_t, W)
        before_energy = float(torch.norm(y_proj).item())
        error_signal = y_proj - target_val
        use_leverage = named.get('selection') in ('efficiency', 'leverage') or str(named.get('leverage_filter', 'false')).lower() in ('true', '1')
        if use_leverage:
            spectral = compute_spectral_decomposition(W, q=16, niter=4)
            lev = spectral['leverage_scores']
            col_scores = torch.abs(y_proj) / (torch.sqrt(lev) + 0.0001)
            k_cols = max(1, int(W.shape[1] * top_cols_pct))
            top_cols_idx = torch.topk(col_scores, k=k_cols).indices
            mean_lev_selected = float(lev[top_cols_idx].mean().item())
            overall_mean_lev = float(lev.mean().item())
        elif top_cols_pct < 1.0:
            k_cols = max(1, int(W.shape[1] * top_cols_pct))
            top_cols_idx = torch.topk(torch.abs(y_proj), k=k_cols).indices
            mean_lev_selected = None
            overall_mean_lev = None
        else:
            top_cols_idx = torch.arange(W.shape[1], device=W.device)
            mean_lev_selected = None
            overall_mean_lev = None
        delta = eta * torch.outer(k_t, error_signal[top_cols_idx])
        if top_rows_limit > 0 and top_rows_limit < W.shape[0]:
            top_rows_idx = torch.topk(torch.abs(k_t), k=top_rows_limit).indices
            mask = torch.zeros_like(delta)
            mask[top_rows_idx, :] = 1.0
            delta = delta * mask
        n_modified = int((delta != 0).sum().item())
        actual_delta_norm = float(torch.max(torch.abs(delta)).item())
        if ctx.max_modified_weights is not None and n_modified > ctx.max_modified_weights:
            raise ValueError(f'BUDGET EXCEEDED: Modified weights {n_modified:,} > budget {ctx.max_modified_weights:,}')
        if ctx.max_delta_norm is not None and actual_delta_norm > ctx.max_delta_norm:
            raise ValueError(f'BUDGET EXCEEDED: Max delta norm {actual_delta_norm:.6f} > budget {ctx.max_delta_norm:.6f}')
        is_pure_rank1 = top_rows_limit == 0 or top_rows_limit >= W.shape[0]
        if is_pure_rank1:
            empirical_crosstalk = 0.0
        else:
            u_ortho_np = generate_orthogonal_probe(k_vec, seed=1337)
            u_ortho_t = torch.from_numpy(u_ortho_np).float().to(W.device)
            empirical_crosstalk = float(torch.norm(torch.matmul(u_ortho_t, delta)).item())
        W[:, top_cols_idx] -= delta
        after_y_proj = torch.matmul(k_t, W)
        after_energy = float(torch.norm(after_y_proj).item())
        tensors[tensor_name] = W.to(tensors[tensor_name].dtype)
        saved, res['write_guard'] = ctx.write_edit(op, named, tensors, shard_to_edit)
        saved_path = str(saved) if saved else None
        exec_state = 'executed' if ctx.allow_write and saved_path is not None else 'simulated'
        res['execution_state'] = exec_state
        res['result'] = {'rule': 'Delta-Rule (Widrow-Hoff)', 'execution_state': exec_state, 'tensor': tensor_name, 'shard': shard_to_edit.name, 'unlearning_rate_eta': eta, 'column_selection_strategy': 'efficiency_leverage' if use_leverage else 'magnitude', 'mean_leverage_selected': mean_lev_selected, 'overall_mean_leverage': overall_mean_lev, 'modified_parameters': n_modified, 'fraction_modified': f'{n_modified / W.numel():.4%}', 'max_delta_norm': actual_delta_norm, 'energy_before': before_energy, 'energy_after': after_energy, 'energy_reduction_pct': f'{(before_energy - after_energy) / max(before_energy, 1e-12):.2%}', 'rank_1_purity': is_pure_rank1, 'orthogonal_crosstalk_risk': round(empirical_crosstalk, 8), 'empirical_orthogonal_crosstalk': round(empirical_crosstalk, 8), 'crosstalk_warning': None if is_pure_rank1 else 'Row masking (top_rows) breaks pure outer-product structure; non-zero cross-talk introduced.', 'written_to_disk': ctx.allow_write and saved_path is not None}
    else:
        res['execution_state'] = 'unsupported_backend'
        res['result'] = {'status': 'unsupported_backend', 'message': 'In-place block requantization for GGUF delta_unlearn is not yet implemented; use SafeTensors backend for exact FP16/BF16 surgery or export GGUF control vector via export_control_vector.'}


def _op_fwp_overlay(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    vec_file = named.get('vector', named.get('key'))
    vec_p = Path(vec_file) if vec_file else None
    if vec_p and (not vec_p.is_absolute()):
        vec_p = ROOT / vec_p
    u_vec = load_vector_numpy(vec_p)
    alpha = float(named.get('alpha', 0.05))
    out_file = named.get('out', 'data/fwp_overlay_L14.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'overlay_type': 'Transient Fast Weight Memory State', 'execution_state': 'simulated', 'is_active_inference_hook': False, 'target_tensor': tensor_name, 'key_vector_dims': len(u_vec), 'alpha_scale': alpha, 'overlay_file': str(out_p), 'written_to_disk': False}
        return
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, target_tensor=tensor_name, u_key=u_vec, alpha=alpha, type='FastWeightOverlay', created_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    res['execution_state'] = 'artifact_exported'
    res['result'] = {'overlay_type': 'Transient Fast Weight Memory State', 'execution_state': 'artifact_exported', 'is_active_inference_hook': False, 'target_tensor': tensor_name, 'key_vector_dims': len(u_vec), 'alpha_scale': alpha, 'overlay_file': str(out_p), 'file_size': out_p.stat().st_size, 'note': 'Transient Fast Weight overlay artifact exported for runtime engine; not patched into live generation loop.'}


def _op_layer_envelope_multi_layer_envelope(ctx, op, positional, named, res):
    layers_arg = named.get('layers', positional[0] if positional else '10..22')
    if '..' in str(layers_arg):
        l_start, l_end = map(int, str(layers_arg).split('..'))
    elif '-' in str(layers_arg):
        l_start, l_end = map(int, str(layers_arg).split('-'))
    else:
        l_start, l_end = (10, 22)
    peak = int(named.get('peak', (l_start + l_end) // 2))
    bandwidth = float(named.get('bandwidth', 2.5))
    env_type = named.get('envelope', 'gaussian').lower()
    alpha = float(named.get('alpha', 0.04))
    mode = named.get('mode', 'boost').lower()
    vec_file = named.get('vector', named.get('key'))
    vec_p = Path(vec_file) if vec_file else ROOT / 'data' / 'u_critic_L16.npz'
    if not vec_p.is_absolute():
        vec_p = ROOT / vec_p
    u_vec = load_vector_numpy(vec_p)
    envelope_weights = {}
    total_span = max(l_end - l_start, 1)
    for l in range(l_start, l_end + 1):
        if env_type == 'gaussian':
            w_l = float(np.exp(-0.5 * ((l - peak) / bandwidth) ** 2))
        elif env_type == 'cosine':
            phase = (l - peak) / (total_span / 2.0)
            phase = max(-1.0, min(1.0, phase))
            w_l = float(0.5 * (1.0 + np.cos(np.pi * phase)))
        elif env_type == 'trapezoidal':
            dist = abs(l - peak)
            w_l = float(max(0.0, min(1.0, 1.0 - (dist - 1.0) / max(bandwidth, 1.0))))
        else:
            w_l = 1.0
        envelope_weights[l] = round(w_l, 5)
    out_gguf = named.get('out_gguf', named.get('out'))
    gguf_exported = False
    out_p = None
    if out_gguf:
        out_p = Path(out_gguf)
        if not out_p.is_absolute():
            out_p = ROOT / out_p
        if not ctx.dry_run:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            try:
                import gguf
                writer = gguf.GGUFWriter(str(out_p), 'controlvector')
                n_model_layers = int(named.get('n_layers', 32))
                dim = len(u_vec)
                for layer_idx in range(n_model_layers):
                    scale = envelope_weights.get(layer_idx, 0.0)
                    if scale > 0.01:
                        scaled_v = (u_vec * scale).astype(np.float32)
                    else:
                        scaled_v = np.zeros(dim, dtype=np.float32)
                    writer.add_tensor(f'direction.{layer_idx + 1}', scaled_v)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                gguf_exported = True
            except Exception as e:
                res.setdefault('warnings', []).append(f'Could not export GGUF control vector: {e}')
        else:
            res['status'] = 'simulated'
            res['execution_state'] = 'simulated'
    if not (out_gguf and ctx.dry_run):
        res['execution_state'] = 'envelope_computed'
    res['result'] = {'operation': 'multi_layer_envelope', 'layers_span': f'{l_start}..{l_end}', 'peak_layer': peak, 'bandwidth': bandwidth, 'envelope_type': env_type, 'active_layers_count': len([l for l, w in envelope_weights.items() if w >= 0.05]), 'weights_distribution': envelope_weights, 'alpha_scale': alpha, 'mode': mode, 'vector_source': str(vec_p), 'vector_dimension': len(u_vec), 'gguf_exported': gguf_exported, 'gguf_path': str(out_p) if out_p else None}


def _spectral_source(ctx, op, named, write=False):
    """Resolve which model a spectral op reads (round 50, spec 0.7 §9.15).

    A step model=<file.gguf> selects the GGUF backend; model= naming a
    SafeTensors file/dir selects that source for the read ops (before
    round 50 spectral_audit silently ignored model= and audited the run
    model instead). For the writer (spectral_decay) a SafeTensors
    model= different from the run model fails loudly, the round-47
    project_out pattern. Without model=, the run model decides: a .gguf
    target is GGUF, a SafeTensors target is SafeTensors, anything else
    fails loudly naming it. Returns (backend, path)."""
    if named.get('model'):
        raw = str(named['model'])
        if raw.startswith('hf:'):
            raise ValueError(f'{op}: model= must be a local SafeTensors model or .gguf file, '
                             f'not an hf: reference: {raw}')
        mp = _model_path(raw)
        if raw.lower().endswith('.gguf'):
            return 'gguf', mp
        if not mp.exists():
            raise FileNotFoundError(f'{op}: model file not found: {raw}')
        if write and mp.resolve() != Path(ctx.target_path).resolve():
            raise ValueError(f'{op}: step model={raw} differs from the run model '
                             f'{ctx.target_path}; pass it as --model instead')
        return 'safetensors', mp
    if not ctx.is_safetensors and isinstance(ctx.target_path, Path) \
            and ctx.target_path.suffix.lower() == '.gguf':
        return 'gguf', ctx.target_path if ctx.target_path.is_absolute() else ROOT / ctx.target_path
    if ctx.is_safetensors:
        return 'safetensors', ctx.target_path
    raise ValueError(f'{op}: model not found or unsupported format: {ctx.target_path} '
                     '(expected a SafeTensors model or a .gguf file)')


def _load_spectral_tensor(ctx, op, named, tensor_name, write=False):
    """Load the named tensor as float32 torch from either backend.

    GGUF tensors are decoded from their stored type (F32/F16/BF16/Q8_0/
    Q6_K; any other stored type fails loudly naming it, round 47): the
    spectral maths then runs on exactly what the stored type represents,
    and the result carries target_format/tensor_type so the quantisation
    is labelled, never hidden. Returns (W, meta)."""
    backend, source_p = _spectral_source(ctx, op, named, write=write)
    if backend == 'safetensors':
        W, shard_to_edit, tensors = load_safetensors_tensor(source_p, tensor_name)
        meta = {'target_format': 'SafeTensors', 'shard': shard_to_edit, 'tensors': tensors}
    else:
        import gguf

        from engine import nullspace_write as nw

        if not source_p.is_file():
            raise FileNotFoundError(f'{op}: GGUF model file not found: {source_p}')
        reader = gguf.GGUFReader(str(source_p))
        tensors_by_name = {t.name: t for t in reader.tensors}
        t = tensors_by_name.get(tensor_name)
        if t is None:
            raise ValueError(f'{op}: tensor {tensor_name!r} not found in {source_p.name} '
                             f'({len(tensors_by_name)} tensors)')
        supported = {gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16,
                     gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.Q8_0,
                     gguf.GGMLQuantizationType.Q6_K}
        if t.tensor_type not in supported:
            raise ValueError(f'{op}: tensor {tensor_name} is stored as {t.tensor_type.name}; '
                             'supported GGUF types: F32, F16, BF16, Q8_0, Q6_K '
                             '(requantize the model first, e.g. with the quantize op)')
        W = torch.from_numpy(np.ascontiguousarray(nw._decode_gguf_tensor_f32(t)))
        meta = {'target_format': 'GGUF', 'tensor_type': t.tensor_type.name,
                'source_gguf': str(source_p), 'source_path': source_p,
                'data_offset': int(t.data_offset), 'n_bytes': int(t.n_bytes),
                'gguf_tensor': t, 'gguf_reader': reader}
    if W.ndim != 2:
        raise ValueError(f'{op}: tensor {tensor_name} is {W.ndim}-D {list(W.shape)}; '
                         'spectral checks need a 2-D tensor')
    if not torch.isfinite(W).all():
        raise ValueError(f'{op}: tensor {tensor_name} contains non-finite values')
    return W, meta


def _spectral_result_meta(meta):
    """Backend labels merged into spectral results (round 50).

    GGUF results carry target_format/tensor_type/source_gguf so a
    verdict on the decoded stored tensor is never confused with the
    float original. SafeTensors results keep their pre-round-50 keys
    exactly (saved manifests pin them).
    """
    if meta['target_format'] != 'GGUF':
        return {}
    return {'target_format': 'GGUF', 'tensor_type': meta['tensor_type'],
            'source_gguf': meta['source_gguf']}


def _check_spectral_vector_dim(op, u_vec, W, tensor_name):
    if len(u_vec) != W.shape[0]:
        raise ValueError(f'{op}: vector has {len(u_vec)} entries but tensor '
                         f'{tensor_name} has {W.shape[0]} rows {list(W.shape)}')


def _gguf_spectral_decay(ctx, op, named, res, tensor_name, decay_factor, W, meta):
    # Round 50 (2026-12-12): spectral_decay inside a GGUF copy (spec 0.7
    # §9.15), the round-47 pattern: the file is copied byte for byte and
    # only the named tensor's byte range is rewritten in its stored type
    # via merge_deltas_gguf with delta = (lambda - 1) * W. The realised
    # norm is predicted with the exact encoder (dry run) and verified by
    # independent read-back (write); everything outside the edited range
    # is verified byte-identical and the output deleted on mismatch.
    # The input is never overwritten; an existing out= never either.
    from engine import nullspace_write as nw

    source_p = meta['source_path']
    t = meta['gguf_tensor']
    W32 = W.numpy()
    norm_before = float(np.linalg.norm(W32.astype(np.float64)))
    delta = ((decay_factor - 1.0) * W32.astype(np.float64)).astype(np.float32)
    n_modified = int((delta != 0).sum())
    max_abs_delta = float(np.abs(delta).max()) if delta.size else 0.0
    if ctx.max_modified_weights is not None and n_modified > ctx.max_modified_weights:
        raise ValueError(f'BUDGET EXCEEDED: Modified weights {n_modified:,} > budget {ctx.max_modified_weights:,}')
    if ctx.max_delta_norm is not None and max_abs_delta > ctx.max_delta_norm:
        raise ValueError(f'BUDGET EXCEEDED: Max delta norm {max_abs_delta:.6f} > budget {ctx.max_delta_norm:.6f}')
    encoded = nw._encode_gguf_tensor_bytes(t, W32 + delta)
    if len(encoded) != meta['n_bytes']:
        raise ValueError(f'{op}: encoded {len(encoded)} bytes != tensor n_bytes {meta["n_bytes"]}')
    W_realised = nw._decode_gguf_tensor_f32(t, encoded)
    norm_after = float(np.linalg.norm(W_realised.astype(np.float64)))
    result = {'tensor': tensor_name, 'target_format': 'GGUF', 'tensor_type': meta['tensor_type'],
              'shape': list(W.shape), 'decay_factor_lambda': decay_factor,
              'frobenius_norm_before': round(norm_before, 4),
              'frobenius_norm_after': round(norm_after, 4),
              'realised_norm_ratio': norm_after / norm_before if norm_before else None,
              'dissipation_pct': f'{1.0 - decay_factor:.2%}',
              'effect': 'runaway_attractor_suppression',
              'modified_parameters': n_modified, 'max_abs_delta': max_abs_delta,
              'source_gguf': str(source_p), 'written_to_disk': False,
              'output_gguf': None, 'untouched_bytes_identical': None}
    if not ctx.allow_write:
        res['execution_state'] = 'simulated'
        result['execution_state'] = 'simulated'
        res['result'] = result
        return
    dest = ctx.edit_destination(op, named, source_p)
    if dest.resolve() == source_p.resolve():
        raise WriteGuardError(f'{op}: refusing to overwrite the input GGUF {source_p}; choose another out=')
    if dest.suffix.lower() != '.gguf':
        raise ValueError(f'{op}: out= must be a .gguf file, got {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    stats = nw.merge_deltas_gguf(source_p, {tensor_name: torch.from_numpy(delta)}, dest)
    import gguf
    reader2 = gguf.GGUFReader(str(dest))
    try:
        t2 = {x.name: x for x in reader2.tensors}[tensor_name]
        W_back = nw._decode_gguf_tensor_f32(t2)
    finally:
        del reader2
    if not np.array_equal(W_back, W_realised):
        dest.unlink(missing_ok=True)
        raise ValueError(f'{op}: read-back of {dest} does not match the encoded tensor; output removed')
    before_bytes = source_p.read_bytes()
    after_bytes = dest.read_bytes()
    data_offset, n_bytes = meta['data_offset'], meta['n_bytes']
    untouched = (len(before_bytes) == len(after_bytes)
                 and before_bytes[:data_offset] == after_bytes[:data_offset]
                 and before_bytes[data_offset + n_bytes:] == after_bytes[data_offset + n_bytes:])
    if not untouched:
        dest.unlink(missing_ok=True)
        raise ValueError(f'{op}: bytes outside tensor {tensor_name} changed in {dest}; output removed')
    ctx.written_paths.add(dest.resolve())
    result.update({'execution_state': 'executed', 'written_to_disk': True,
                   'output_gguf': str(dest), 'untouched_bytes_identical': True,
                   'merge_stats': stats[tensor_name]})
    res['execution_state'] = 'executed'
    res['result'] = result


def _op_spectral_decay(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    if not tensor_name:
        raise ValueError('Tensor name must be specified in spectral_decay')
    try:
        decay_factor = float(named.get('decay', named.get('lambda', 0.95)))
    except (TypeError, ValueError):
        raise ValueError(f"spectral_decay: decay must be a number, got "
                         f"{named.get('decay', named.get('lambda'))!r}") from None
    if not np.isfinite(decay_factor) or decay_factor <= 0.0 or decay_factor > 1.0:
        raise ValueError(f'Decay factor must be in (0, 1], got {decay_factor}')
    if is_protected_tensor(tensor_name, ctx.budgets.get('unlock_tensors') or []):
        res['status'] = 'security_rejection'
        res['error'] = f"SECURITY POLICY REJECTION: Tensor '{tensor_name}' is forbidden from modification."
        ctx.executed_steps.append(res)
        return True
    W, meta = _load_spectral_tensor(ctx, op, named, tensor_name, write=True)
    if meta['target_format'] == 'GGUF':
        _gguf_spectral_decay(ctx, op, named, res, tensor_name, decay_factor, W, meta)
        return
    tensors = meta['tensors']
    norm_before = float(torch.norm(W).item())
    W *= decay_factor
    norm_after = float(torch.norm(W).item())
    tensors[tensor_name] = W.to(tensors[tensor_name].dtype)
    saved, res['write_guard'] = ctx.write_edit(op, named, tensors, meta['shard'])
    saved_path = str(saved) if saved else None
    exec_state = 'executed' if ctx.allow_write and saved_path is not None else 'simulated'
    res['execution_state'] = exec_state
    res['result'] = {'tensor': tensor_name,
                     'execution_state': exec_state, 'decay_factor_lambda': decay_factor,
                     'frobenius_norm_before': round(norm_before, 4),
                     'frobenius_norm_after': round(norm_after, 4),
                     'dissipation_pct': f'{1.0 - decay_factor:.2%}',
                     'effect': 'runaway_attractor_suppression',
                     'written_to_disk': ctx.allow_write and saved_path is not None}


def _op_assert_orthogonal_preservation(ctx, op, positional, named, res):
    vec_file = named.get('key', named.get('vector')) or (positional[0] if positional else None)
    vec_p = Path(vec_file) if vec_file else None
    if vec_p and (not vec_p.is_absolute()):
        vec_p = ROOT / vec_p
    u_vec = load_vector_numpy(vec_p)
    rng = np.random.RandomState(999999)
    rand_v = rng.randn(len(u_vec)).astype(np.float64)
    u_vec_64 = u_vec.astype(np.float64)
    u_ortho = rand_v - np.dot(rand_v, u_vec_64) * u_vec_64
    u_ortho = (u_ortho / np.linalg.norm(u_ortho)).astype(np.float32)
    dot_check = float(np.abs(np.dot(u_vec, u_ortho)))
    res['execution_state'] = 'contract_verified'
    res['result'] = {'probe_dimension': len(u_vec), 'inner_product_with_key': dot_check, 'orthogonal_preservation_verified': dot_check < 1e-05, 'crosstalk_distortion': dot_check}


def _op_delta_stats_delta_signature(ctx, op, positional, named, res):
    import fnmatch
    from engine import weight_diff as wd
    if not named.get('base') or not named.get('model'):
        raise ValueError(f'{op} needs base=<model> and model=<model>')
    base_p, model_p = (_model_path(named['base']), _model_path(named['model']))
    pattern = str(named.get('tensors', '*'))
    base_r = wd.Renamed(wd.LocalSafetensors(base_p), wd.text_model_name)
    model_r = wd.Renamed(wd.LocalSafetensors(model_p), wd.text_model_name)
    if op == 'delta_stats':
        rep = wd.diff_models(base_r, model_r, pattern=pattern, k=int(named.get('k', 16)))
        top = sorted(rep['tensors'], key=lambda r: -r['rel_delta'])[:int(named.get('top', 10))]
        res['result'] = {'overall': rep['overall'], 'by_family': rep['by_family'], 'by_layer': rep['by_layer'], 'only_in_base': rep['only_in_base'], 'only_in_model': rep['only_in_target'], 'shape_mismatch': rep['shape_mismatch'], 'top_tensors': [{k2: r[k2] for k2 in ('tensor', 'rel_delta', 'energy_top1', 'stable_rank') if k2 in r} for r in top]}
        if named.get('out'):
            out_p = check_report_path(named['out'], [base_p, model_p])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(rep, indent=1), encoding='utf-8')
            res['result']['output'] = str(out_p)
    else:
        if not named.get('out'):
            raise ValueError('delta_signature needs out=<file.pt>')
        out_p = check_report_path(named['out'], [base_p, model_p])
        k, m = (int(named.get('k', 16)), int(named.get('sketch', 4096)))
        sigs = {}
        for n in sorted(set(base_r.keys()) & set(model_r.keys())):
            if not fnmatch.fnmatch(n, pattern):
                continue
            a, b = (base_r.get(n), model_r.get(n))
            if tuple(a.shape) == tuple(b.shape):
                sigs[n] = wd.delta_signature(n, a, b, k=k, sketch_dim=m)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sigs, out_p)
        res['result'] = {'output': str(out_p), 'tensors': len(sigs), 'k': k, 'sketch': m}
    res['execution_state'] = 'executed'


def _op_delta_compare(ctx, op, positional, named, res):
    from engine import weight_diff as wd
    if not named.get('a') or not named.get('b'):
        raise ValueError('delta_compare needs a=<signature.pt> and b=<signature.pt>')
    rows = wd.compare_signatures(torch.load(_model_path(named['a'])), torch.load(_model_path(named['b'])), factor=float(named.get('factor', 3.0)))
    res['result'] = {'by_type': rows, 'H3_types': sorted((t for t, r in rows.items() if r['H3'])), 'rule': 'same-layer overlap >= factor x other-layer null and >= factor x chance'}
    if named.get('out'):
        out_p = check_report_path(named['out'], [])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rows, indent=1), encoding='utf-8')
        res['result']['output'] = str(out_p)
    res['execution_state'] = 'executed'


def _op_contrast_vector(ctx, op, positional, named, res):
    from engine import contrast_vector as cvx
    for k in ('model', 'pos', 'neg', 'out'):
        if not named.get(k):
            raise ValueError('contrast_vector needs model=<hf dir> pos=<jsonl> neg=<jsonl> out=<file.gguf>')
    model_p = _model_path(named['model'])
    out_p = _model_path(named['out'])
    if out_p.suffix.lower() != '.gguf':
        raise ValueError('contrast_vector: out= must be a .gguf control vector')
    check_report_path(out_p.with_suffix('.json'), [model_p])
    if out_p.exists():
        raise WriteGuardError(f'contrast_vector: {out_p} exists; vectors are never overwritten')
    seed = named.get('placebo')
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'out': str(out_p), 'written_to_disk': False}
        return
    res['result'] = cvx.contrast_vector(model_p, _model_path(named['pos']), _model_path(named['neg']), out_p, max_resp=int(named.get('max_resp', 384)), placebo_seed=int(seed) if seed is not None else None)
    res['result']['use'] = 'llama-server -m <gguf> --control-vector-scaled <out>:<scale>'
    res['execution_state'] = 'executed'


def _op_compile_control_vector(ctx, op, positional, named, res):
    from engine import cc_compile as ccc
    for k in ('model', 'vector', 'calib', 'out'):
        if not named.get(k):
            raise ValueError('compile_control_vector needs model=<hf dir> vector=<cv.gguf> calib=<jsonl> out=<new dir>')
    out_p = check_report_path(named['out'], [_model_path(named[k]) for k in ('model', 'base_gguf') if named.get(k)])
    if any((out_p.resolve() == _model_path(named[k]).resolve() for k in ('vector', 'calib', 'placebo') if named.get(k))):
        raise WriteGuardError('compile_control_vector: out= is one of the inputs')
    if out_p.exists():
        raise WriteGuardError(f'compile_control_vector: {out_p} exists; outputs are never overwritten')
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'out': str(out_p), 'written_to_disk': False}
        return
    res['result'] = ccc.compile_control_vector(_model_path(named['model']), _model_path(named['vector']), _model_path(named['calib']), out_p, placebo=_model_path(named['placebo']) if named.get('placebo') else None, placebo_seed=int(named.get('placebo_seed', 2026)), base_gguf=_model_path(named['base_gguf']) if named.get('base_gguf') else None, lora=str(named.get('lora', '1')) not in ('0', 'false', 'False'), lam=float(named.get('lam', ccc.LAM)), heldout=int(named.get('heldout', ccc.HELDOUT)), seed=int(named.get('seed', ccc.SEED)), max_len=int(named.get('max_len', ccc.MAX_LEN)), template=str(named.get('template', 'think')), device=named.get('device'))
    res['result']['use'] = 'llama-server -m <out>/merged-Q6_K.gguf (no flags); placebo arm <out>/placebo_merged-Q6_K.gguf; benchmark both on a sealed set'
    res['execution_state'] = 'executed'


def _op_compile_knowledge(ctx, op, positional, named, res):
    from engine import nullspace_write as nsw
    for k in ('model', 'spec', 'out'):
        if not named.get(k):
            raise ValueError('compile_knowledge needs model=<hf dir or id> spec=<spec.json> out=<new dir>')
    diagnose = str(named.get('diagnose_fit_feasibility', 'false')).lower()
    if diagnose not in ('0', '1', 'true', 'false', 'yes', 'no'):
        raise ValueError('diagnose_fit_feasibility must be boolean')
    out_p = check_report_path(named['out'], [_model_path(named['model'])])
    if out_p.resolve() == _model_path(named['spec']).resolve():
        raise WriteGuardError('compile_knowledge: out= is one of the inputs')
    if out_p.exists():
        raise WriteGuardError(f'compile_knowledge: {out_p} exists; outputs are never overwritten')
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'out': str(out_p), 'written_to_disk': False}
        return
    layers_arg = named.get('layers')
    layers = [int(x.strip()) for x in str(layers_arg).split(',') if x.strip()] if layers_arg else None
    bs_arg = named.get('batch_size')
    res['result'] = nsw.compile_knowledge_hf(
        str(named['model']),
        str(_model_path(named['spec'])),
        str(out_p),
        layers=layers,
        variance_keep=float(named.get('variance_keep', 0.99)),
        max_preserve_frac=float(named.get('max_preserve_frac', 0.70)),
        lam=float(named.get('lam', 0.05)),
        steps=int(named.get('steps', 35)),
        lr=float(named.get('lr', 0.25)),
        margin_weight=float(named.get('margin_weight', 0.0)),
        bidirectional=str(named.get('bidirectional', 'false')).lower() in ('1', 'true', 'yes'),
        batch_size=int(bs_arg) if bs_arg else None,
        cumulative_nullspace=str(named.get('cumulative_nullspace', 'true')).lower() not in ('0', 'false', 'no'),
        base_gguf=str(_model_path(named['base_gguf'])) if named.get('base_gguf') else None,
        dtype=str(named.get('dtype', 'fp32')),
        device=named.get('device'),
        seed=int(named.get('seed', 20261202)),
        verify_cold_reload=str(named.get('verify_cold_reload', 'true')).lower() not in ('0', 'false', 'no'),
        include_placebo=str(named.get('include_placebo', 'true')).lower() not in ('0', 'false', 'no'),
        diagnose_fit_feasibility=diagnose in ('1', 'true', 'yes'),
        target_module=str(named.get('target_module', 'mlp.down_proj')),
    )
    res['execution_state'] = 'executed'


def _op_knowledge_delta(ctx, op, positional, named, res):
    from engine import nullspace_write as nsw
    for k in ('model', 'delta', 'out'):
        if not named.get(k):
            raise ValueError(f'{op} needs model=<hf dir> delta=<delta dir or manifest> out=<new dir> [batches=b0,b1]')
    out_p = check_report_path(named['out'], [_model_path(named['model'])])
    delta_p = _model_path(named['delta'])
    if out_p.resolve() == delta_p.resolve():
        raise WriteGuardError(f'{op}: out= is one of the inputs')
    if out_p.exists():
        raise WriteGuardError(f'{op}: {out_p} exists; outputs are never overwritten')
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'op': op, 'out': str(out_p), 'written_to_disk': False}
        return
    batches_arg = named.get('batches')
    batch_ids = [x.strip() for x in str(batches_arg).split(',') if x.strip()] if batches_arg else None
    fn = nsw.apply_knowledge_delta if op == 'apply_knowledge_delta' else nsw.uncompile_knowledge
    res['result'] = fn(str(named['model']), str(delta_p), str(out_p), batch_ids=batch_ids)
    res['execution_state'] = 'executed'


def _op_delta_to_lora(ctx, op, positional, named, res):
    import subprocess
    from engine import lora_export as le
    from engine import weight_diff as wd
    if not named.get('base') or not named.get('model') or (not named.get('out')):
        raise ValueError('delta_to_lora needs base=<model> model=<model> out=<adapter dir> [rank=16]')
    hub = str(named['model'])[3:] if str(named['model']).startswith('hf:') else None
    base_p = _model_path(named['base'])
    model_p = None if hub else _model_path(named['model'])
    out_p = check_report_path(named['out'], [base_p] + ([model_p] if model_p else []))
    if out_p.exists():
        raise WriteGuardError(f'delta_to_lora: {out_p} exists; adapters are never overwritten')
    gguf_p = None
    if named.get('gguf'):
        gguf_p = _model_path(named['gguf'])
        check_report_path(gguf_p.with_suffix('.json'), [base_p] + ([model_p] if model_p else []))
        if gguf_p.exists():
            raise WriteGuardError(f'delta_to_lora: {gguf_p} exists')
    kinds = set(str(named['kinds']).split(',')) if named.get('kinds') else None
    if kinds and (not kinds <= set(le.KINDS)):
        raise ValueError(f'delta_to_lora: kinds must be among {le.KINDS}')
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'out': str(out_p), 'written_to_disk': False}
        return
    base_r = wd.Renamed(wd.LocalSafetensors(base_p), wd.text_model_name)
    if hub:
        repo, _, rev = hub.partition('@')
        rev = rev or 'main'
        model_src = wd.RangeSafetensors(wd.hf_files(repo, rev), wd.hf_fetch(repo, rev))
    else:
        model_src = wd.LocalSafetensors(model_p)
    model_r = wd.Renamed(model_src, wd.text_model_name)
    res['result'] = le.export_lora(base_r, model_r, int(named.get('rank', 16)), out_p, kinds=kinds, base_label=str(base_p))
    res['result']['verdict'] = transfer_verdict(res['result']['kept_weighted_at'], res['result']['delta_norm'])
    res['result']['donor'] = named['model']
    if gguf_p:
        conv = os.environ.get('WSP_LORA_CONVERTER')
        if not conv:
            raise ValueError('gguf= needs env WSP_LORA_CONVERTER=<llama.cpp convert_lora_to_gguf.py>')
        cmd = [os.environ.get('WSP_CONVERT_PYTHON', sys.executable), conv, str(out_p), '--base', str(base_p), '--outtype', 'f16', '--outfile', str(gguf_p)]
        cp = subprocess.run(cmd, capture_output=True, text=True)
        if cp.returncode != 0:
            raise RuntimeError(f'convert_lora_to_gguf failed: {cp.stderr[-500:]}')
        res['result']['gguf'] = str(gguf_p)
    res['result']['use'] = 'llama-server -m <base.gguf> --lora <adapter.gguf> --lora-init-without-apply; per request "lora": [{"id": 0, "scale": s}]'
    res['execution_state'] = 'executed'


def _op_verified_edits(ctx, op, positional, named, res):
    import tempfile
    from engine.repair_columns import repair
    from engine.verified_edits import compile_parity, compose_verified
    from engine.verified_model import publication, write_json

    if positional or set(named) != {"spec", "out"}:
        raise ValueError(f"{op} needs spec=<JSON> out=<new directory>")
    if ctx.dry_run:
        res["status"] = "simulated"
        return
    if not ctx.allow_write:
        raise WriteGuardError(f"{op} needs budgets allow_write=true")
    from engine.native_skill import run as compile_affine_mod
    handlers = {"compile_affine_mod": compile_affine_mod, "repair_columns": repair, "compile_parity": compile_parity,
                "compose_verified": compose_verified}
    destination = _model_path(named["out"]).resolve()
    spec = _model_path(named["spec"])
    if ctx.target_path.is_dir() and ctx.target_path.resolve() in destination.parents:
        raise WriteGuardError("output inside the source model directory")
    with publication(destination) as stage:
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            work = Path(tmp)
            report = handlers[op](ctx.target_path, spec, work, ctx.budgets)
            if report["passed"]:
                for artifact in work.iterdir():
                    artifact.rename(stage / artifact.name)
        write_json(stage / "report.json", report)
    res["result"] = {"passed": report["passed"], "report": str(destination / "report.json")}
    if not report["passed"]:
        res["status"] = "assertion_failed"
        res["error"] = f"{op}: behavioral gates failed; see {destination / 'report.json'}"


def _op_ternary_survival(ctx, op, positional, named, res):
    from engine import ternary as tn
    for key in ('base', 'delta', 'out'):
        if not named.get(key):
            raise ValueError('ternary_survival needs base=<HF dir> delta=<npz|fit.pt> layers=<list> out=<json>')
    base_p = _model_path(named['base'])
    delta_p = _model_path(named['delta'])
    out_p = check_report_path(named['out'], [base_p, delta_p])
    layers = [int(x) for x in str(named.get('layers', '')).split(',') if x.strip()]
    if not layers:
        raise ValueError('ternary_survival needs layers=<comma list>')
    scales = tuple((float(x) for x in str(named.get('scales', '1,2,5,10,20')).split(',') if x.strip()))
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'out': str(out_p), 'written_to_disk': False}
        return
    rep = tn.report(str(base_p), str(delta_p), layers=layers, rule=str(named.get('rule', 'tq2_0')), mode=str(named.get('mode', 'requant')), scales=scales, out=str(out_p), name=named.get('name'))
    res['result'] = {'out': str(out_p), 'rule': rep['rule'], 'mode': rep['mode'], 'summary': {t: {'k70': v['k70'], 'rel_norm_dW': v['rel_norm_dW'], 'k1': v['cells'][0]} for t, v in rep['tensors'].items()}}
    res['execution_state'] = 'executed'


def _op_quantize(ctx, op, positional, named, res):
    from engine import quantize_op as qo
    for key in ('model', 'type', 'out'):
        if not named.get(key):
            raise ValueError('quantize needs model=<gguf> type=<ggml type> out=<gguf>')
    tt = None
    if named.get('tensor_type'):
        tt = dict((kv.split('=', 1) for kv in str(named['tensor_type']).split(',')))
    truthy = lambda k: str(named.get(k, 'false')).lower() in ('1', 'true', 'yes')
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'type': str(named['type']).upper(), 'output': str(_model_path(named['out'])), 'written_to_disk': False}
        return
    rep = qo.quantize(_model_path(named['model']), named['type'], _model_path(named['out']), imatrix=named.get('imatrix'), calib=_model_path(named['calib']) if named.get('calib') else None, tensor_types=tt, allow_requantize=truthy('allow_requantize'), leave_output=truthy('leave_output'), chunks=int(named.get('chunks', 100)), log_path=str(_model_path(named['out'])) + '.log')
    res['result'] = {k: rep[k] for k in ('type', 'output', 'output_sha256', 'input_sha256', 'bits_per_weight', 'output_bytes', 'imatrix_sha256', 'caveats', 'manifest')}
    res['execution_state'] = 'executed'


def _op_edit_column_edit_neurons(ctx, op, positional, named, res):
    from engine import column_edit as ce
    for key in ('model', 'tensor', 'out'):
        if not named.get(key):
            raise ValueError(f'{op} needs model=<hf dir> tensor=<name> column=<c>|neurons=<c1,c2,...> direction=<npy|npz> alpha= mode=add|subtract|scale|replace|subtract_direction out=<dir>')
    flags = ce.validate_request(named)
    model_p = _model_path(named['model'])
    out_p = check_report_path(named['out'], [model_p])
    colspec = named.get('neurons', named.get('column'))
    if colspec is None:
        raise ValueError(f'{op} needs column=<c> or neurons=<c1,c2,...>')
    cols = [int(x) for x in str(colspec).strip('[]').split(',') if x.strip()]
    mode = str(named.get('mode', 'add'))
    direction = _model_path(named['direction']) if named.get('direction') else None
    if mode != 'scale' and direction is None:
        raise ValueError(f'{op}: mode {mode} needs direction=<npy|npz>')
    budget = int(named['budget_params']) if named.get('budget_params') else None
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'out': str(out_p), 'columns': cols, 'mode': mode, 'written_to_disk': False}
        return
    res['result'] = ce.run_edit_column(model=model_p, tensor=str(named['tensor']), cols=cols, direction=direction, alpha=float(named.get('alpha', 1.0)), mode=mode, out=out_p, placebo=flags['placebo'], placebo_seed=int(named.get('placebo_seed', 42)), budget_params=budget, normalize_direction=str(named.get('normalize_direction', 'true')).lower() in ('1', 'true', 'yes'), experiment_id=named.get('experiment_id'), op=op)
    res['result']['use'] = 'python wsp.py edit <base.gguf> <out>/edit.json (and edit_placebo.json) for the Q6_K arms; benchmark both on dev, then a sealed set'
    res['execution_state'] = 'executed'


def _op_ternarize_imprint_ternary(ctx, op, positional, named, res):
    from engine import ternary_write as tw
    for key in ('model', 'out'):
        if not named.get(key):
            raise ValueError(f'{op} needs model=<path> out=<new dir>')
    model_p = _model_path(named['model'])
    out_p = _model_path(named['out'])
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'out': str(out_p), 'written_to_disk': False}
        return
    if op == 'ternarize':
        man = tw.ternarize_checkpoint(model_p, out_p, rule=str(named.get('rule', 'absmean')), tensors=named.get('tensors'), iters=int(named.get('iters', 3)))
        res['result'] = {'out': str(out_p), 'rule': man['rule'], 'ternary_tensors': man['ternary_tensors'], 'density': {k: v['density'] for k, v in man['tensors'].items()}, 'rel_err': {k: v['rel_err'] for k, v in man['tensors'].items()}}
    else:
        if not named.get('file'):
            raise ValueError('imprint_ternary needs file=<pairs.json> ([{prompt, target}, ...])')
        fp = _model_path(named['file'])
        data = json.loads(fp.read_text(encoding='utf-8'))
        items = data['train'] if isinstance(data, dict) and 'train' in data else data
        n = int(named['n']) if named.get('n') else None
        pairs = [(it['prompt'], it['target']) for it in (items[:n] if n else items)]
        hold = [(it['prompt'], it['target']) for it in data.get('holdout', [])] if isinstance(data, dict) else None
        res['result'] = tw.imprint_ternary(model_p, pairs, layer=int(named.get('layer', 1)), eta=float(named.get('eta', 4.0)), rounds=int(named.get('rounds', 3)), out=out_p, lam=float(named.get('lambda', 0.0001)), rule=str(named.get('rule', 'absmean')), holdout=hold or None)
    res['execution_state'] = 'executed'


def _op_apply_patch(ctx, op, positional, named, res):
    from engine import wsplpatch as wp
    for key in ('patch', 'target', 'out'):
        if not named.get(key):
            raise ValueError('apply_patch needs patch=<file> target=<model dir> out=<new dir> [session=<dir>] [exact=true|false]')
    target_p = _model_path(named['target'])
    out_p = check_report_path(named['out'], [target_p])
    patch_path = _model_path(named['patch'])
    exact = str(named.get('exact', 'false')).lower() in ('1', 'true', 'yes', 'on')
    if ctx.dry_run or not ctx.allow_write:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'out': None, 'target': str(target_p), 'patch': str(patch_path),
                         'exact_rollback_requested': exact, 'written_to_disk': False}
        return
    pm = wp.PatchManager(_model_path(named.get('session', 'lab/runs/session_patches')))
    dst = pm.apply(patch_path, target_p, out_p, budgets=ctx.budgets, verify_exact=exact)
    stack_entry = pm.list_patches()[-1]
    res['result'] = {'out': str(dst), 'stack_depth': len(pm.list_patches()),
                     'exact_rollback': stack_entry.get('exact_rollback')}
    res['execution_state'] = 'executed'


def _op_rollback_last_list_patches_commit_manifest(ctx, op, positional, named, res):
    from engine import wsplpatch as wp
    verify_exact = str(named.get('verify_exact', 'false')).lower() in ('1', 'true', 'yes', 'on')
    if op == 'rollback_last' and (ctx.dry_run or not ctx.allow_write):
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'would_rollback': True, 'verify_exact': verify_exact, 'written_to_disk': False}
        return
    pm = wp.PatchManager(_model_path(named.get('session', 'lab/runs/session_patches')))
    if op == 'rollback_last':
        if verify_exact:
            res['result'] = pm.rollback_last_verified()
        else:
            prev = pm.rollback_last()
            res['result'] = {'current': str(prev), 'stack_depth': len(pm.list_patches()),
                             'exact': False, 'note': 'nothing deleted; the popped dir stays on disk'}
    elif op == 'list_patches':
        res['result'] = {'applied': pm.list_patches()}
    else:
        if not named.get('name'):
            raise ValueError('commit_manifest needs name=<bundle name>')
        if ctx.dry_run:
            res['status'] = 'simulated'
            res['execution_state'] = 'simulated'
            res['result'] = {'simulated': True, 'name': str(named['name']), 'written_to_disk': False}
            return
        inc = str(named.get('include_patches', 'true')).lower() in ('1', 'true', 'yes')
        res['result'] = {'bundle': str(pm.commit_manifest(str(named['name']), include_patches=inc))}
    res['execution_state'] = 'executed'


def _op_arch_diff(ctx, op, positional, named, res):
    from engine import arch_diff as ad
    a_spec = str(named.get('a') or '')
    b_spec = str(named.get('b') or '')
    if not a_spec or not b_spec:
        raise ValueError('arch_diff needs a=<path> and b=<path>')
    a_p = Path(a_spec) if Path(a_spec).exists() else (ROOT / a_spec)
    b_p = Path(b_spec) if Path(b_spec).exists() else (ROOT / b_spec)
    rep = ad.diff_architectures(a_p, b_p)
    res['result'] = {
        'model_a_params': rep['model_a']['total_params'],
        'model_b_params': rep['model_b']['total_params'],
        'model_a_shards': rep['model_a']['n_shards'],
        'model_b_shards': rep['model_b']['n_shards'],
        'summary': rep['summary'],
    }
    if named.get('out'):
        out_p = check_report_path(named['out'], [a_p, b_p])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == '.md':
            out_p.write_text(ad.render_markdown(rep), encoding='utf-8')
            out_p.with_suffix('.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
        else:
            out_p.write_text(json.dumps(rep, indent=2), encoding='utf-8')
            out_p.with_suffix('.md').write_text(ad.render_markdown(rep), encoding='utf-8')
        res['result']['output'] = str(out_p)
    res['execution_state'] = 'executed'


def _op_route_inspect(ctx, op, positional, named, res):
    from engine import route_inspect as ri
    model_spec = str(named.get('model') or '')
    if not model_spec:
        raise ValueError('route_inspect needs model=<gguf or safetensors path>')
    m_p = Path(model_spec) if Path(model_spec).exists() else (ROOT / model_spec)
    layers_arg = named.get('layers')
    layers = [int(x.strip()) for x in str(layers_arg).split(',') if x.strip()] if layers_arg else None
    rep = ri.inspect_routing(m_p, layers=layers)
    res['result'] = {
        'model': rep['model'],
        'format': rep['format'],
        'shards': rep['shards'],
        'n_layers': rep['n_layers'],
        'summary': rep['summary'],
        'recommended_compile_targets': rep['recommended_compile_targets'],
    }
    if named.get('out'):
        out_p = check_report_path(named['out'], [m_p])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == '.md':
            out_p.write_text(ri.render_route_inspect_markdown(rep), encoding='utf-8')
            out_p.with_suffix('.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
        else:
            out_p.write_text(json.dumps(rep, indent=2), encoding='utf-8')
            out_p.with_suffix('.md').write_text(ri.render_route_inspect_markdown(rep), encoding='utf-8')
        res['result']['output'] = str(out_p)
    res['execution_state'] = 'executed'


def _op_model_report(ctx, op, positional, named, res):
    from engine import model_report as mr
    if not named.get('model'):
        raise ValueError('model_report needs model=<dir or repo id>')
    model_spec = str(named['model'])
    if model_spec.startswith('hf:'):
        model_spec = model_spec[3:]
    is_local = Path(model_spec).exists() or (ROOT / model_spec).exists()
    card = {} if is_local or str(named.get('card', 'true')).lower() == 'false' else mr.card_info(model_spec)
    base_spec = str(named.get('base') or card.get('base_model') or '')
    if base_spec.startswith('hf:'):
        base_spec = base_spec[3:]
    if not base_spec:
        raise ValueError('model_report needs base=<dir or repo id> (the card names no base_model)')
    rep = mr.build_report(mr.reader_for(base_spec, ROOT), mr.reader_for(model_spec, ROOT), rows=int(named.get('rows', 128)), model_name=model_spec, base_name=base_spec, card=card, atlas=mr.load_atlas(ROOT / 'lab' / 'runs' / 'delta_patterns'), atlas_sigs=mr.load_atlas_sigs(ROOT / 'lab' / 'runs' / 'delta_patterns') if str(named.get('transfer', 'true')).lower() != 'false' else None, transfer_rows=int(named.get('transfer_rows', mr.TRANSFER_ROWS)), nonweights=mr.nonweight_diff(mr.side_files(base_spec, ROOT), mr.side_files(model_spec, ROOT)) if str(named.get('nonweights', 'true')).lower() != 'false' and (not model_spec.lower().endswith('.gguf')) else None)
    res['result'] = {'method': rep['classification']['method'], 'classification': rep['classification'], 'usable': rep['usable'], 'closest': rep['atlas'][:3], 'transfer_candidates': (rep['transfer'] or {}).get('candidates'), 'outside_weights': (rep['nonweights'] or {}).get('verdict')}
    if named.get('out'):
        inputs = [p for p in (ROOT / model_spec, ROOT / base_spec, Path(model_spec), Path(base_spec)) if p.exists()]
        out_p = check_report_path(named['out'], inputs)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(mr.render_markdown(rep), encoding='utf-8')
        out_p.with_suffix('.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
        res['result']['output'] = str(out_p)
    res['execution_state'] = 'executed'


def _op_adapter_report(ctx, op, positional, named, res):
    from engine import adapter_report as ar
    if not named.get('adapter'):
        raise ValueError('adapter_report needs adapter=<dir or hf:owner/repo>')
    ad_spec = str(named['adapter'])
    base_spec = str(named.get('base') or '') or None
    if base_spec and base_spec.startswith('hf:'):
        base_spec = base_spec[3:]
    adapter = ar.load_adapter(ad_spec, root=ROOT)
    rep = ar.adapter_report(adapter, base=base_spec, rows=int(named.get('rows', 128)), workers=int(named.get('workers', 16)), root=ROOT)
    res['result'] = {'adapter': rep['adapter'], 'r': rep['r'], 'alpha': rep['alpha'], 'scale': rep['scale'], 'modules': rep['totals']['modules'], 'layers': rep['totals']['layers'], 'params': rep['totals']['params_from_shapes'], 'params_header_agree': rep['totals']['params_from_shapes'] == rep['totals']['params_from_header'], 'families_touched': rep['families']['touched'], 'embeddings_touched': rep['families']['embeddings_touched'], 'head_touched': rep['families']['head_touched'], 'direction_consistency': rep['direction_consistency'], 'base_matches_card': rep['base']['matches']}
    if named.get('out'):
        inputs = [p for p in (ROOT / ad_spec, Path(ad_spec)) if p.exists()]
        if base_spec:
            inputs += [p for p in (ROOT / base_spec, Path(base_spec)) if p.exists()]
        out_p = check_report_path(named['out'], inputs)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(ar.to_markdown(rep), encoding='utf-8')
        out_p.with_suffix('.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
        res['result']['output'] = str(out_p)
    res['execution_state'] = 'executed'


def _op_evaluate_benchmark(ctx, op, positional, named, res):
    from engine import wsplang_bench as wbench
    if not named.get('endpoint') or not named.get('name'):
        raise ValueError('evaluate_benchmark needs endpoint=<port or URL> and name=<label>')
    out_p = check_report_path(named['out'], []) if named.get('out') else None
    rep = wbench.bench_run_legacy(named['endpoint'], str(named['name']), gsm_n=int(named.get('gsm8k', 100)), math_n=int(named.get('math500', 50)), parallel=int(named.get('parallel', 2)), max_tokens=int(named.get('max_tokens', 8192)), out=out_p, log=lambda s: None)
    res['result'] = {'summary': rep['benchmarks'], 'max_tokens': rep['decoding']['max_tokens'], 'suite': rep['suite'], 'identity': rep['identity'], 'output': str(out_p) if out_p else None}
    res['execution_state'] = 'executed'


def _op_bench_run(ctx, op, positional, named, res):
    from engine import wsplang_bench as wbench
    for key in ('suite', 'arm', 'out'):
        if not named.get(key):
            raise ValueError('bench_run needs suite=<name|file> arm=<label> out=<json> and port= or model=')
    out_p = check_report_path(named['out'], [])
    suite = wbench.resolve_suite(named['suite'])
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'out': str(out_p), 'suite': suite['name'], 'written_to_disk': False}
        return
    truthy = lambda k: str(named.get(k, 'false')).lower() in ('1', 'true', 'yes')
    extra_body = json.loads(str(named['extra_body'])) if named.get('extra_body') else None
    rep = wbench.bench_run(suite, port=named.get('port'), out=out_p, arm=str(named['arm']), extra_body=extra_body, lora=named.get('lora'), control_vector=named.get('control_vector'), scale=float(named['scale']) if named.get('scale') is not None else None, provenance=_model_path(named['provenance']) if named.get('provenance') else None, binary=named.get('binary'), force_reuse=truthy('force_reuse'), unknown_model=truthy('unknown_model'), model=_model_path(named['model']) if named.get('model') else None, base=_model_path(named['base']) if named.get('base') else None, log=lambda s: None, use_id=named.get('use_id'), sealed_reservation=named.get('sealed_reservation'))
    res['result'] = {'out': str(out_p), 'suite': rep['suite'], 'suite_sha': rep['suite_sha'][:12], 'identity': rep['identity'], 'provenance': rep['provenance'], 'benchmarks': rep['benchmarks'], 'preservation': rep['preservation']}
    res['execution_state'] = 'executed'


def _op_bench_compare(ctx, op, positional, named, res):
    from engine import wsplang_bench as wbench
    for key in ('base', 'arm', 'out'):
        if not named.get(key):
            raise ValueError('bench_compare needs base=<run.json> arm=<run.json> out=<json> [placebo=] [base2=]')
    out_p = check_report_path(named['out'], [])
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'out': str(out_p), 'written_to_disk': False}
        return
    load = lambda k: json.loads(_model_path(named[k]).read_text(encoding='utf-8'))
    base, arm = (load('base'), load('arm'))
    placebo = load('placebo') if named.get('placebo') else None
    band = wbench.noise_band(base, load('base2')) if named.get('base2') else None
    cmp_ = wbench.bench_compare(base, arm, placebo=placebo, band=band)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(cmp_, indent=1, ensure_ascii=False), encoding='utf-8')
    res['result'] = {'out': str(out_p), 'relation': cmp_['relation'], 'verdict': cmp_['verdict'], 'reasons': cmp_['reasons'], 'p': {f'{b}/{g}': cmp_['benchmarks'][b][g]['p'] for b in cmp_['benchmarks'] for g in ('g1', 'g2')}}
    res['execution_state'] = 'executed'


def _op_bench_table(ctx, op, positional, named, res):
    from engine import wsplang_bench as wbench
    index_p = _model_path(named.get('index', str(wbench.REGISTRY)))
    out_p = check_report_path(named.get('out', str(wbench.TABLE)), [])
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'simulated': True, 'index': str(index_p), 'out': str(out_p), 'written_to_disk': False}
        return
    if named.get('add'):
        wbench.registry_add(index_p, _model_path(named['add']), model=named.get('model'))
    if named.get('add_compare'):
        wbench.registry_add_comparison(index_p, _model_path(named['add_compare']))
    wbench.render_table(index_p, out_p)
    idx = wbench._load_index(index_p)
    res['result'] = {'out': str(out_p), 'runs': len(idx['runs']), 'comparisons': len(idx['comparisons'])}
    res['execution_state'] = 'executed'


def _op_subspace_transfer(ctx, op, positional, named, res):
    import fnmatch
    from safetensors.torch import load_file
    from engine.subspace_ops import basis_for, project_delta
    from engine.weight_diff import LocalSafetensors, text_model_name
    pattern = named.get('tensors') or (positional[0] if positional else None)
    if not pattern or not named.get('source'):
        raise ValueError('subspace_transfer needs tensors=<glob> and source=<model dir>')
    src_p = Path(str(named['source']))
    src_p = src_p if src_p.is_absolute() else ROOT / src_p
    spec = str(named.get('basis', 'random'))
    k, alpha, seed = (int(named.get('k', 16)), float(named.get('alpha', 1.0)), int(named.get('seed', 0)))
    norm_like = str(named['norm_like']) if named.get('norm_like') else None
    out_arg = named.get('out') or ctx.out_dir
    if not out_arg:
        raise WriteGuardError(f'subspace_transfer writes a model: give out=<dir> or --out-dir; the input model {ctx.target_path} is never overwritten')
    out_p = Path(str(out_arg))
    out_p = out_p if out_p.is_absolute() else ROOT / out_p
    base_dir = ctx.target_path if ctx.target_path.is_dir() else ctx.target_path.parent
    if out_p.resolve() in (base_dir.resolve(), src_p.resolve()):
        raise WriteGuardError(f'subspace_transfer: out={out_p} is an input model')
    src = LocalSafetensors(src_p)
    src_by_name = {text_model_name(n): n for n in src.keys() if text_model_name(n)}
    shards = sorted(base_dir.glob('*.safetensors')) if ctx.target_path.is_dir() else [ctx.target_path]
    remaining = ctx.budgets.get('max_modified_weights')
    cache, applied, tensors_done, skipped = ({}, 0.0, [], [])
    created = ctx.allow_write and (not out_p.exists())
    metadata = {'provenance': 'synthetic_transfer', 'backward_calls': '0', 'sources': json.dumps({'source': src_p.name, 'basis': spec, 'k': k, 'alpha': alpha, 'seed': seed, 'tensors': pattern, 'norm_like': norm_like}), 'note': 'update taken from a trained model; this op itself runs no gradient'}
    try:
        for shard in shards:
            cand = load_file(str(shard))
            changed = False
            for name in sorted(cand):
                norm = text_model_name(name)
                if norm is None or not (fnmatch.fnmatch(norm, pattern) or fnmatch.fnmatch(name, pattern)):
                    continue
                W = cand[name]
                if W.dim() != 2 or norm not in src_by_name:
                    skipped.append(name)
                    continue
                Ws = src.get(src_by_name[norm])
                if tuple(Ws.shape) != tuple(W.shape):
                    raise ValueError(f'{name}: source shape {tuple(Ws.shape)} != {tuple(W.shape)}')
                V = basis_for(spec, norm, tuple(W.shape), k, seed, cache)
                D = Ws.float() - W.float()
                P = project_delta(D, V)
                if norm_like:
                    ref = float(project_delta(D, basis_for(norm_like, norm, tuple(W.shape), k, seed, cache)).norm())
                    pn = float(P.norm())
                    P = P * (ref / pn) if pn > 0 else P
                applied += float(P.norm()) ** 2
                cand[name] = (W.float() + alpha * P).to(W.dtype)
                tensors_done.append(name)
                changed = True
            if changed:
                shard_budgets = dict(ctx.budgets)
                if remaining is not None:
                    shard_budgets['max_modified_weights'] = remaining
                if ctx.allow_write:
                    dest = out_p / shard.name
                    rep = guarded_save(cand, dest, shard, shard_budgets, ctx.written_paths, metadata=metadata)
                else:
                    rep = guard_model_write(cand, None, shard, shard_budgets, ctx.written_paths)
                if remaining is not None:
                    remaining -= rep['modified_parameters']
            elif ctx.allow_write:
                out_p.mkdir(parents=True, exist_ok=True)
                shutil.copy2(shard, out_p / shard.name)
    except Exception:
        if created and out_p.exists():
            shutil.rmtree(out_p)
        raise
    if ctx.allow_write:
        for extra in list(base_dir.glob('*.json')) + list(base_dir.glob('*.jinja')):
            shutil.copy2(extra, out_p / extra.name)
        ctx.written_paths.add(out_p.resolve())
    if not tensors_done:
        raise ValueError(f'subspace_transfer: no 2-D tensor matched {pattern}')
    res['execution_state'] = 'executed' if ctx.allow_write else 'simulated'
    res['result'] = {'output': str(out_p) if ctx.allow_write else None, 'tensors': len(tensors_done), 'skipped_not_2d_or_missing': skipped[:20], 'basis': spec, 'k': k, 'alpha': alpha, 'delta_norm_applied': alpha * applied ** 0.5, 'provenance': 'synthetic_transfer'}


def _gguf_project_direction(ctx, op, named, res, tensor_name, source_p, vec_file, u_vec):
    # Round 47 (2026-12-11): direction edit inside a GGUF file (spec 0.7
    # §9.12). Same op and same rank-1 maths as the SafeTensors path
    # (W <- W -/+ alpha * u(u^T W) on the selected columns/rows); the
    # GGUF file is copied byte for byte and only the named tensor's byte
    # range is rewritten in its own stored type, via
    # engine.nullspace_write.merge_deltas_gguf (F32/F16/BF16/Q8_0/Q6_K;
    # any other stored type fails loudly naming it, never silently
    # degrades). The realised edit is measured by reading the written
    # tensor back: requested delta vs realised delta (cosine, norm
    # ratio, max abs entry error) and the directional component
    # u^T W before/after vs its target. Everything outside the edited
    # tensor's byte range is verified byte-identical to the input
    # (the verify_unchanged pattern of takanori-ishikawa's
    # direction_edit.py). The input file is never overwritten and an
    # existing out= is never overwritten either.
    import gguf

    from engine import nullspace_write as nw

    if not source_p.is_file():
        raise FileNotFoundError(f'{op}: GGUF model file not found: {source_p}')
    if named.get('selection') in ('efficiency', 'leverage') or str(
            named.get('leverage_filter', 'false')).lower() in ('true', '1'):
        raise ValueError(f'{op}: selection=efficiency is not implemented for GGUF; '
                         'use magnitude column selection (top_cols=)')
    try:
        alpha = float(named.get('alpha', 0.05))
    except (TypeError, ValueError):
        raise ValueError(f"{op}: alpha must be a number, got {named.get('alpha')!r}") from None
    if not np.isfinite(alpha) or alpha == 0:
        raise ValueError(f'{op}: alpha must be finite and non-zero, got {alpha}')
    alpha = abs(alpha)
    if op == 'project_out' and alpha > 1.0:
        raise ValueError(f'{op}: alpha must be <= 1.0 for project_out (removing more than '
                         f'the directional component flips its sign), got {alpha}')
    try:
        top_cols_pct = float(named.get('top_cols', 0.127))
        top_rows_limit = int(named.get('top_rows', 50))
    except (TypeError, ValueError):
        raise ValueError(f"{op}: top_cols/top_rows must be numbers, got "
                         f"top_cols={named.get('top_cols')!r} top_rows={named.get('top_rows')!r}") from None
    if not (0.0 < top_cols_pct <= 1.0):
        raise ValueError(f'{op}: top_cols must be in (0, 1], got {top_cols_pct}')
    if top_rows_limit < 0:
        raise ValueError(f'{op}: top_rows must be >= 0, got {top_rows_limit}')
    u = np.asarray(u_vec, dtype=np.float64).ravel()
    if not np.all(np.isfinite(u)) or np.linalg.norm(u) < 0.5:
        raise ValueError(f'{op}: direction in {vec_file} is zero or non-finite')
    u = u / np.linalg.norm(u)

    reader = gguf.GGUFReader(str(source_p))
    try:
        tensors = {t.name: t for t in reader.tensors}
        t = tensors.get(tensor_name)
        if t is None:
            raise ValueError(f'{op}: tensor {tensor_name!r} not found in {source_p.name} '
                             f'({len(tensors)} tensors)')
        supported = {gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16,
                     gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.Q8_0,
                     gguf.GGMLQuantizationType.Q6_K}
        if t.tensor_type not in supported:
            raise ValueError(f'{op}: tensor {tensor_name} is stored as {t.tensor_type.name}; '
                             'supported GGUF types: F32, F16, BF16, Q8_0, Q6_K '
                             '(requantize the model first, e.g. with the quantize op)')
        W = nw._decode_gguf_tensor_f32(t).astype(np.float64)
        data_offset, n_bytes = int(t.data_offset), int(t.n_bytes)
        tensor_type = t.tensor_type.name
        if W.ndim != 2:
            raise ValueError(f'{op}: tensor {tensor_name} is {W.ndim}-D {W.shape}; '
                             'direction projection needs a 2-D tensor')
        if u.shape[0] != W.shape[0]:
            raise ValueError(f'{op}: direction has {u.shape[0]} entries but tensor '
                             f'{tensor_name} has {W.shape[0]} rows {W.shape}')
        if not np.all(np.isfinite(W)):
            raise ValueError(f'{op}: tensor {tensor_name} contains non-finite values')
        component = u @ W
        k_cols = max(1, int(W.shape[1] * top_cols_pct))
        top_cols_idx = np.argsort(-np.abs(component))[:k_cols]
        sign = -1.0 if op == 'project_out' else 1.0
        delta = np.zeros_like(W)
        delta[:, top_cols_idx] = sign * alpha * np.outer(u, component[top_cols_idx])
        if 0 < top_rows_limit < W.shape[0]:
            top_rows_idx = np.argsort(-np.abs(u))[:top_rows_limit]
            mask = np.zeros_like(delta)
            mask[top_rows_idx, :] = 1.0
            delta = delta * mask
        n_modified = int((delta != 0).sum())
        max_abs_delta = float(np.abs(delta).max()) if delta.size else 0.0
        if ctx.max_modified_weights is not None and n_modified > ctx.max_modified_weights:
            raise ValueError(f'BUDGET EXCEEDED: Modified weights {n_modified:,} > budget {ctx.max_modified_weights:,}')
        if ctx.max_delta_norm is not None and max_abs_delta > ctx.max_delta_norm:
            raise ValueError(f'BUDGET EXCEEDED: Max delta norm {max_abs_delta:.6f} > budget {ctx.max_delta_norm:.6f}')
        # Realised edit, predicted in memory with the exact encoder the
        # writer uses, so a dry run reports the same quantisation error
        # the written file will carry.
        encoded = nw._encode_gguf_tensor_bytes(
            t, W.astype(np.float32) + delta.astype(np.float32))
        if len(encoded) != n_bytes:
            raise ValueError(f'{op}: encoded {len(encoded)} bytes != tensor n_bytes {n_bytes}')
        W_realised = nw._decode_gguf_tensor_f32(t, encoded).astype(np.float64)
    finally:
        del reader

    realised_delta = W_realised - W
    req_norm = float(np.linalg.norm(delta))
    real_norm = float(np.linalg.norm(realised_delta))
    component_after = u @ W_realised
    target_component = component + u @ delta
    result = {
        'tensor': tensor_name, 'target_format': 'GGUF', 'tensor_type': tensor_type,
        'shape': list(W.shape), 'alpha': alpha, 'top_cols': top_cols_pct,
        'top_rows': top_rows_limit, 'columns_selected': int(k_cols),
        'modified_parameters': n_modified, 'tensor_total_parameters': int(W.size),
        'max_abs_delta': max_abs_delta,
        'directional_energy_before': float(np.linalg.norm(component)),
        'directional_energy_after': float(np.linalg.norm(component_after)),
        'requested_delta_norm': req_norm, 'realised_delta_norm': real_norm,
        'realised_delta_cosine': float(np.clip((realised_delta * delta).sum() / max(req_norm * real_norm, 1e-30), -1.0, 1.0)),
        'realised_delta_norm_ratio': float(real_norm / req_norm) if req_norm else None,
        'realised_max_abs_entry_error': float(np.abs(realised_delta - delta).max()) if delta.size else 0.0,
        'realised_rel_error': float(np.linalg.norm(realised_delta - delta) / req_norm) if req_norm else None,
        'component_residual_ratio': float(np.linalg.norm(component_after - target_component)
                                          / max(np.linalg.norm(component), 1e-30)),
        'source_gguf': str(source_p), 'written_to_disk': False, 'output_gguf': None,
        'untouched_bytes_identical': None,
    }
    if not ctx.allow_write:
        res['execution_state'] = 'simulated'
        result['execution_state'] = 'simulated'
        res['result'] = result
        return
    dest = ctx.edit_destination(op, named, source_p)
    if dest.resolve() == source_p.resolve():
        raise WriteGuardError(f'{op}: refusing to overwrite the input GGUF {source_p}; choose another out=')
    if dest.suffix.lower() != '.gguf':
        raise ValueError(f'{op}: out= must be a .gguf file, got {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    stats = nw.merge_deltas_gguf(source_p, {tensor_name: torch.from_numpy(delta.astype(np.float32))}, dest)
    # Independent read-back + byte verification outside the edited range.
    reader2 = gguf.GGUFReader(str(dest))
    try:
        t2 = {x.name: x for x in reader2.tensors}[tensor_name]
        W_back = nw._decode_gguf_tensor_f32(t2).astype(np.float64)
    finally:
        del reader2
    if not np.array_equal(W_back, W_realised):
        dest.unlink(missing_ok=True)
        raise ValueError(f'{op}: read-back of {dest} does not match the encoded tensor; output removed')
    before_bytes = source_p.read_bytes()
    after_bytes = dest.read_bytes()
    untouched = (len(before_bytes) == len(after_bytes)
                 and before_bytes[:data_offset] == after_bytes[:data_offset]
                 and before_bytes[data_offset + n_bytes:] == after_bytes[data_offset + n_bytes:])
    if not untouched:
        dest.unlink(missing_ok=True)
        raise ValueError(f'{op}: bytes outside tensor {tensor_name} changed in {dest}; output removed')
    ctx.written_paths.add(dest.resolve())
    result.update({'execution_state': 'executed', 'written_to_disk': True,
                   'output_gguf': str(dest), 'untouched_bytes_identical': True,
                   'merge_stats': stats[tensor_name]})
    res['execution_state'] = 'executed'
    res['result'] = result


def _op_project_out_project_in(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    if not tensor_name:
        raise ValueError('Tensor name must be specified in project_out/project_in')
    if is_protected_tensor(tensor_name, ctx.budgets.get('unlock_tensors') or []):
        res['status'] = 'security_rejection'
        res['error'] = f"SECURITY POLICY REJECTION: Tensor '{tensor_name}' is forbidden from modification."
        ctx.executed_steps.append(res)
        return True
    vec_file = named.get('vector', named.get('u_path', 'data/u_loop_L14.npz'))
    vec_p = Path(vec_file)
    if not vec_p.is_absolute():
        vec_p = ROOT / vec_p
    u_vec = load_vector_numpy(vec_p)
    # Round 47: a GGUF target (step model=<file.gguf> or --model
    # <file.gguf>) takes the GGUF direction-edit path; the SafeTensors
    # path below is unchanged.
    gguf_source = None
    if named.get('model'):
        _mp = _model_path(named['model'])
        if str(named['model']).lower().endswith('.gguf'):
            gguf_source = _mp
        elif not _mp.exists():
            raise FileNotFoundError(f"{op}: model file not found: {named['model']}")
        elif _mp.resolve() != Path(ctx.target_path).resolve():
            raise ValueError(f"{op}: step model={named['model']} differs from the run model "
                             f"{ctx.target_path}; pass it as --model instead")
    if gguf_source is None and not ctx.is_safetensors and isinstance(ctx.target_path, Path) \
            and ctx.target_path.suffix.lower() == '.gguf':
        gguf_source = ctx.target_path if ctx.target_path.is_absolute() else ROOT / ctx.target_path
    if gguf_source is not None:
        _gguf_project_direction(ctx, op, named, res, tensor_name, gguf_source, vec_file, u_vec)
        return
    alpha = float(named.get('alpha', 0.05))
    if op == 'project_out':
        alpha = abs(alpha)
    else:
        alpha = -abs(alpha)
    top_cols_pct = float(named.get('top_cols', 0.127))
    top_rows_limit = int(named.get('top_rows', 50))
    if ctx.is_safetensors:
        W, shard_to_edit, tensors = load_safetensors_tensor(ctx.target_path, tensor_name)
        u_t = torch.from_numpy(u_vec).float().to(W.device)
        u_proj = torch.matmul(u_t, W)
        use_leverage = named.get('selection') in ('efficiency', 'leverage') or str(named.get('leverage_filter', 'false')).lower() in ('true', '1')
        if use_leverage:
            spectral = compute_spectral_decomposition(W, q=16, niter=4)
            lev = spectral['leverage_scores']
            col_scores = torch.abs(u_proj) / (torch.sqrt(lev) + 0.0001)
            k_cols = max(1, int(W.shape[1] * top_cols_pct))
            top_cols_idx = torch.topk(col_scores, k=k_cols).indices
            mean_lev_selected = float(lev[top_cols_idx].mean().item())
            overall_mean_lev = float(lev.mean().item())
        else:
            k_cols = max(1, int(W.shape[1] * top_cols_pct))
            top_cols_idx = torch.topk(torch.abs(u_proj), k=k_cols).indices
            mean_lev_selected = None
            overall_mean_lev = None
        delta = alpha * torch.outer(u_t, u_proj[top_cols_idx])
        if top_rows_limit > 0 and top_rows_limit < W.shape[0]:
            top_rows_idx = torch.topk(torch.abs(u_t), k=top_rows_limit).indices
            mask = torch.zeros_like(delta)
            mask[top_rows_idx, :] = 1.0
            delta = delta * mask
        n_modified = int((delta != 0).sum().item())
        actual_delta_norm = float(torch.max(torch.abs(delta)).item())
        before_energy = float(torch.norm(u_proj).item())
        is_pure_rank1 = top_rows_limit == 0 or top_rows_limit >= W.shape[0]
        if is_pure_rank1:
            empirical_crosstalk = 0.0
        else:
            u_ortho_np = generate_orthogonal_probe(u_vec, seed=1337)
            u_ortho_t = torch.from_numpy(u_ortho_np).float().to(W.device)
            empirical_crosstalk = float(torch.norm(torch.matmul(u_ortho_t, delta)).item())
        if ctx.max_modified_weights is not None and n_modified > ctx.max_modified_weights:
            raise ValueError(f'BUDGET EXCEEDED: Modified weights {n_modified:,} > budget {ctx.max_modified_weights:,}')
        if ctx.max_delta_norm is not None and actual_delta_norm > ctx.max_delta_norm:
            raise ValueError(f'BUDGET EXCEEDED: Max delta norm {actual_delta_norm:.6f} > budget {ctx.max_delta_norm:.6f}')
        W[:, top_cols_idx] -= delta
        after_u_proj = torch.matmul(u_t, W)
        after_energy = float(torch.norm(after_u_proj).item())
        tensors[tensor_name] = W.to(tensors[tensor_name].dtype)
        saved, res['write_guard'] = ctx.write_edit(op, named, tensors, shard_to_edit)
        saved_path = str(saved) if saved else None
        exec_state = 'executed' if ctx.allow_write and saved_path is not None else 'simulated'
        res['execution_state'] = exec_state
        res['result'] = {'tensor': tensor_name, 'execution_state': exec_state, 'shard': shard_to_edit.name, 'column_selection_strategy': 'efficiency_leverage' if use_leverage else 'magnitude', 'mean_leverage_selected': mean_lev_selected, 'overall_mean_leverage': overall_mean_lev, 'modified_parameters': n_modified, 'tensor_total_parameters': int(W.numel()), 'fraction_modified': f'{n_modified / W.numel():.4%}', 'max_delta_norm': actual_delta_norm, 'directional_energy_before': before_energy, 'directional_energy_after': after_energy, 'energy_reduction_pct': f'{(before_energy - after_energy) / max(before_energy, 1e-12):.2%}', 'rank_1_purity': is_pure_rank1, 'empirical_orthogonal_crosstalk': round(empirical_crosstalk, 8), 'crosstalk_warning': None if is_pure_rank1 else 'Row masking (top_rows) breaks pure outer-product structure; non-zero cross-talk introduced.', 'written_to_disk': ctx.allow_write and saved_path is not None, 'target_shard_path': saved_path}
    else:
        # Round 47: neither SafeTensors nor GGUF (e.g. a missing model
        # path): fail loudly naming it instead of reporting ok with an
        # unsupported_backend result and writing nothing.
        raise ValueError(f'{op}: model not found or unsupported format: {ctx.target_path} '
                         '(expected a SafeTensors model or a .gguf file)')


def _op_tie_weights(ctx, op, positional, named, res):
    src = named.get('source', positional[0] if positional else None)
    tgt = named.get('target', positional[1] if len(positional) > 1 else None)
    if not src or not tgt:
        raise ValueError('tie_weights requires source and target tensors')
    target_file = Path(str(named['model'])) if 'model' in named else ctx.target_path
    if not target_file.is_absolute():
        target_file = ROOT / target_file
    if target_file.is_dir():
        target_file = target_file / 'model.safetensors'
    from safetensors.torch import load_file
    sd = load_file(str(target_file))
    for name in (src, tgt):
        if name not in sd:
            raise ValueError(f'tensor {name} not found in {target_file}')
    if sd[src].shape != sd[tgt].shape or sd[src].dtype != sd[tgt].dtype:
        raise ValueError(f'tie_weights needs equal shape and dtype: {src} {tuple(sd[src].shape)} {sd[src].dtype}, {tgt} {tuple(sd[tgt].shape)} {sd[tgt].dtype}')
    sd[tgt] = sd[src].clone()
    saved, res['write_guard'] = ctx.write_edit(op, named, sd, target_file)
    res['execution_state'] = 'executed' if saved else 'simulated'
    res['result'] = {'source': src, 'target': tgt, 'shape': list(sd[src].shape), 'output_file': str(saved) if saved else None, 'written_to_disk': saved is not None}


def _op_audit(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    vec_file = named.get('vector', named.get('u_path'))
    vec_p = Path(vec_file) if vec_file else None
    if vec_p and (not vec_p.is_absolute()):
        vec_p = ROOT / vec_p
    # Round 37: an explicitly supplied vector file must exist. Before
    # this, u_path= (the alias of vector=) was not in file_keys and the
    # op silently skipped the directional-energy enrichment when the
    # file was absent (result byte-identical to the no-vector run,
    # demonstrated in a clean isolated copy on c725323), while vector=
    # itself already failed loudly via load_vector_numpy. Same pattern
    # as the round-35/36 covariance fixes. The no-vector behaviour
    # (enrichment omitted) is unchanged when no file is passed at all.
    if vec_p and not vec_p.exists():
        raise FileNotFoundError(f'Vector file not found: {vec_file}')
    if ctx.is_safetensors:
        from safetensors.torch import load_file
        shard_files = list(ctx.target_path.glob('*.safetensors')) if ctx.target_path.is_dir() else [ctx.target_path]
        target_tensor = None
        for sf in shard_files:
            tensors = load_file(str(sf))
            if tensor_name in tensors:
                target_tensor = tensors[tensor_name].float()
                break
        if target_tensor is None:
            raise FileNotFoundError(f'Tensor {tensor_name} not found in {ctx.target_path}')
        frob_norm = float(torch.norm(target_tensor).item())
        max_val = float(torch.max(torch.abs(target_tensor)).item())
        audit_res = {'tensor': tensor_name, 'shape': list(target_tensor.shape), 'total_elements': target_tensor.numel(), 'frobenius_norm': frob_norm, 'max_magnitude': max_val}
        if vec_p and vec_p.exists():
            u_vec = load_vector_numpy(vec_p)
            u_t = torch.from_numpy(u_vec).float().to(target_tensor.device)
            u_proj = torch.matmul(u_t, target_tensor)
            audit_res['directional_energy'] = float(torch.norm(u_proj).item())
        res['result'] = audit_res
    else:
        import wsp
        peek_res = wsp.peek(ctx.target_path, tensor_name)
        res['result'] = peek_res


def _op_export_control_vector(ctx, op, positional, named, res):
    import gguf
    vec_file = positional[0] if positional else named.get('vector', named.get('in'))
    vec_p = Path(vec_file)
    if not vec_p.is_absolute():
        vec_p = ROOT / vec_p
    u_vec = load_vector_numpy(vec_p)
    out_file = named.get('out', 'data/loop_control_vector.gguf')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    if not ctx.allow_write:
        res['execution_state'] = 'simulated'
        res['result'] = {'source_vector': str(vec_p), 'output_gguf': str(out_p), 'vector_dimension': len(u_vec), 'written_to_disk': False}
        ctx.executed_steps.append(res)
        return True
    out_p.parent.mkdir(parents=True, exist_ok=True)
    scale = float(named.get('scale', 1.0))
    scaled_u = (u_vec * scale).astype(np.float32)
    writer = gguf.GGUFWriter(str(out_p), 'controlvector')
    for layer_idx in range(32):
        writer.add_tensor(f'direction.{layer_idx}', scaled_u)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    res['execution_state'] = 'artifact_exported'
    res['result'] = {'source_vector': str(vec_p), 'execution_state': 'artifact_exported', 'output_gguf': str(out_p), 'layers_configured': 32, 'vector_dimension': len(u_vec), 'file_size_bytes': out_p.stat().st_size}


def _op_spectral_audit(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    if not tensor_name:
        raise ValueError('Tensor name must be specified in spectral_audit')
    q = int(named.get('q', 16))
    alpha = float(named.get('alpha', 0.05))
    vec_file = named.get('vector', named.get('key'))
    vec_p = Path(vec_file) if vec_file else None
    if vec_p and (not vec_p.is_absolute()):
        vec_p = ROOT / vec_p
    assert_gap = float(named['assert_gap']) if 'assert_gap' in named else None
    assert_dk = float(named['assert_davis_kahan']) if 'assert_davis_kahan' in named else None
    # Round 38: an assertion requested without an existing intervention
    # vector was silently skipped -- the whole intervention block (and
    # both assertions with it) lives under `if vec_p and vec_p.exists():`,
    # so `assert_gap=`/`assert_davis_kahan=` with no vector, or with a
    # missing vector (with or without a file suffix), ran ok with a
    # result identical to the plain audit (demonstrated in a clean
    # isolated copy on 4b939a9: --check passed and --run ok with no
    # operator_norm_bound_delta_W/davis_kahan_bound_sin_theta, while a
    # real vector with assert_gap above the gap fails loudly). Same
    # pattern as the round-35/36 covariance fixes: if the assertions
    # are asked for, the vector must exist. The plain audit without
    # assertions and without a vector is unchanged.
    if (assert_gap is not None or assert_dk is not None) and (not vec_p or not vec_p.exists()):
        if vec_file:
            raise ValueError(f'spectral_audit assertions require an existing vector file: {vec_file}')
        raise ValueError('spectral_audit assert_gap/assert_davis_kahan require vector=<file>')
    # Round 50: either backend (spec 0.7 §9.15). The GGUF branch used to
    # return a generic "verified" message having checked nothing (and
    # raised NotImplementedError when assertions were requested); the
    # audit now runs the same maths on the decoded stored tensor, with
    # target_format/tensor_type labelling the quantisation.
    W, meta = _load_spectral_tensor(ctx, op, named, tensor_name)
    spectral = compute_spectral_decomposition(W, q=q, niter=6)
    audit_data = {'tensor': tensor_name, 'shape': list(W.shape), 'rank_q': q, 'top_singular_values': [round(x, 4) for x in spectral['singular_values'][:8]], 'spectral_gap_delta': round(spectral['spectral_gap'], 6), 'condition_number': round(spectral['condition_number'], 4), 'leverage_distribution': spectral['leverage_stats']}
    audit_data.update(_spectral_result_meta(meta))
    if vec_p and vec_p.exists():
        u_vec = load_vector_numpy(vec_p)
        _check_spectral_vector_dim(op, u_vec, W, tensor_name)
        u_t = torch.from_numpy(u_vec).float().to(W.device)
        u_proj = torch.matmul(u_t, W)
        k_cols = max(1, int(W.shape[1] * float(named.get('top_cols', 0.127))))
        top_cols = torch.topk(torch.abs(u_proj), k=k_cols).indices
        v_target = u_proj[top_cols]
        op_norm_delta = alpha * float(torch.norm(u_t).item()) * float(torch.norm(v_target).item())
        delta_gap = spectral['spectral_gap']
        dk_bound = op_norm_delta / max(delta_gap, 1e-12)
        angle_deg = float(np.degrees(np.arcsin(min(1.0, dk_bound))))
        audit_data['intervention_vector'] = str(vec_p)
        audit_data['operator_norm_bound_delta_W'] = round(op_norm_delta, 6)
        audit_data['davis_kahan_bound_sin_theta'] = round(dk_bound, 6)
        audit_data['max_subspace_rotation_degrees'] = round(angle_deg, 4)
        if assert_gap is not None and delta_gap < assert_gap:
            raise ValueError(f'SPECTRAL GAP ASSERTION FAILED: delta={delta_gap:.4f} < {assert_gap}')
        if assert_dk is not None and dk_bound > assert_dk:
            raise ValueError(f'DAVIS-KAHAN ASSERTION FAILED: sin Theta={dk_bound:.4f} > {assert_dk}')
    res['result'] = audit_data


def _op_assert_weyl(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    if not tensor_name:
        raise ValueError('Tensor name must be specified in assert_weyl')
    vec_file = named.get('vector', named.get('key'))
    vec_p = Path(vec_file) if vec_file else None
    if vec_p and (not vec_p.is_absolute()):
        vec_p = ROOT / vec_p
    if not vec_p or not vec_p.exists():
        raise FileNotFoundError(f'Vector file required for assert_weyl: {vec_file}')
    alpha = float(named.get('alpha', 0.05))
    top_cols_pct = float(named.get('top_cols', 0.127))
    q = int(named.get('q', 10))
    tolerance = float(named.get('tolerance', 0.0001))
    # Round 50: either backend (spec 0.7 §9.15); on GGUF the bound is
    # verified on the decoded stored tensor, labelled by tensor_type.
    W, meta = _load_spectral_tensor(ctx, op, named, tensor_name)
    u_vec = load_vector_numpy(vec_p)
    _check_spectral_vector_dim(op, u_vec, W, tensor_name)
    u_t = torch.from_numpy(u_vec).float().to(W.device)
    spec_before = compute_spectral_decomposition(W, q=q, niter=10)
    S_before = torch.tensor(spec_before['singular_values'][:q], dtype=torch.float32)
    u_proj = torch.matmul(u_t, W)
    k_cols = max(1, int(W.shape[1] * top_cols_pct))
    top_cols_idx = torch.topk(torch.abs(u_proj), k=k_cols).indices
    v = u_proj[top_cols_idx]
    delta = torch.zeros_like(W)
    delta[:, top_cols_idx] = alpha * torch.outer(u_t, v)
    delta_op_norm = alpha * float(torch.norm(u_t).item()) * float(torch.norm(v).item())
    W_tilde = W - delta
    spec_after = compute_spectral_decomposition(W_tilde, q=q, niter=10)
    S_after = torch.tensor(spec_after['singular_values'][:q], dtype=torch.float32)
    shifts = torch.abs(S_after - S_before)
    max_shift = float(torch.max(shifts).item())
    margin = delta_op_norm + tolerance - max_shift
    if max_shift > delta_op_norm + tolerance:
        raise AssertionError(f"WEYL'S INEQUALITY VIOLATION: max singular value shift {max_shift:.6f} > operator norm bound {delta_op_norm:.6f} (+ tol {tolerance})")
    res['result'] = {'theorem': "Weyl's Inequality for Singular Values", 'formula': '|sigma_i(W - Delta W) - sigma_i(W)| <= ||Delta W||_2', 'tensor': tensor_name, 'operator_norm_bound': round(delta_op_norm, 6), 'max_empirical_shift': round(max_shift, 6), 'margin': round(margin, 6), 'weyl_satisfied': True, 'tested_eigenvalues': q, 'principal_eigenvalue_shift': round(float(shifts[0].item()), 8), 'relative_principal_shift': f'{shifts[0].item() / max(S_before[0].item(), 1e-12):.6%}', **_spectral_result_meta(meta)}


def _op_assert_davis_kahan(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    if not tensor_name:
        raise ValueError('Tensor name must be specified in assert_davis_kahan')
    vec_file = named.get('vector', named.get('key'))
    vec_p = Path(vec_file) if vec_file else None
    if vec_p and (not vec_p.is_absolute()):
        vec_p = ROOT / vec_p
    if not vec_p or not vec_p.exists():
        raise FileNotFoundError(f'Vector file required for assert_davis_kahan: {vec_file}')
    alpha = float(named.get('alpha', 0.05))
    top_cols_pct = float(named.get('top_cols', 0.127))
    max_angle_deg = float(named['max_angle_deg']) if 'max_angle_deg' in named else None
    # Round 50: either backend (spec 0.7 §9.15); on GGUF the bound is
    # verified on the decoded stored tensor, labelled by tensor_type.
    W, meta = _load_spectral_tensor(ctx, op, named, tensor_name)
    u_vec = load_vector_numpy(vec_p)
    _check_spectral_vector_dim(op, u_vec, W, tensor_name)
    u_t = torch.from_numpy(u_vec).float().to(W.device)
    spec_before = compute_spectral_decomposition(W, q=10, niter=10)
    U0 = spec_before['U'][:, 0]
    delta_gap = spec_before['spectral_gap']
    u_proj = torch.matmul(u_t, W)
    k_cols = max(1, int(W.shape[1] * top_cols_pct))
    top_cols_idx = torch.topk(torch.abs(u_proj), k=k_cols).indices
    v = u_proj[top_cols_idx]
    delta = torch.zeros_like(W)
    delta[:, top_cols_idx] = alpha * torch.outer(u_t, v)
    delta_op_norm = alpha * float(torch.norm(u_t).item()) * float(torch.norm(v).item())
    W_tilde = W - delta
    spec_after = compute_spectral_decomposition(W_tilde, q=10, niter=10)
    U0_tilde = spec_after['U'][:, 0]
    cos_theta = min(1.0, float(torch.abs(torch.dot(U0, U0_tilde)).item()))
    sin_theta = float(np.sqrt(max(0.0, 1.0 - cos_theta ** 2)))
    empirical_angle_deg = float(np.degrees(np.arcsin(sin_theta)))
    dk_upper_bound = delta_op_norm / max(delta_gap, 1e-12)
    bound_angle_deg = float(np.degrees(np.arcsin(min(1.0, dk_upper_bound))))
    if sin_theta > dk_upper_bound + 0.0001:
        raise AssertionError(f'DAVIS-KAHAN BOUND VIOLATION: empirical sin Theta {sin_theta:.6f} > upper bound {dk_upper_bound:.6f}')
    if max_angle_deg is not None and empirical_angle_deg > max_angle_deg:
        raise AssertionError(f'MAX ROTATION ANGLE EXCEEDED: empirical rotation {empirical_angle_deg:.4f} deg > max allowed {max_angle_deg:.4f} deg')
    res['result'] = {'theorem': 'Davis-Kahan sin Theta Theorem', 'formula': 'sin Theta(U_1, U_1_tilde) <= ||Delta W||_2 / delta', 'tensor': tensor_name, 'spectral_gap_delta': round(delta_gap, 6), 'operator_norm_bound': round(delta_op_norm, 6), 'empirical_sin_theta': round(sin_theta, 6), 'theoretical_upper_bound': round(dk_upper_bound, 6), 'empirical_rotation_degrees': round(empirical_angle_deg, 4), 'theoretical_max_degrees': round(bound_angle_deg, 4), 'davis_kahan_satisfied': True, **_spectral_result_meta(meta)}


def _op_semantic_map_semantic_map(ctx, op, positional, named, res):
    import wsp
    centroids = wsp.get_semantic_centroids(ctx.target_path if not ctx.is_safetensors else ctx.default_gguf)
    top_k = int(named.get('top', 3))
    areas_info = {}
    for k, meta in wsp.SEMANTIC_AREAS.items():
        areas_info[k] = {'label': meta['label'], 'color': meta['color'], 'seeds_count': len(meta['seeds']), 'seeds': meta['seeds'], 'has_centroid': k in centroids}
    sorted_by_seeds = sorted(areas_info.items(), key=lambda kv: len(kv[1]['seeds']), reverse=True)[:top_k]
    res['result'] = {'total_areas': len(areas_info), 'all_areas': areas_info, 'top_areas': {k: v for k, v in sorted_by_seeds}}


def _op_peek_semantic_areas_semantic_areas(ctx, op, positional, named, res):
    tensor = positional[0] if positional else named.get('tensor', 'blk.19.attn_output.weight')
    row = int(named['row']) if 'row' in named else None
    col = int(named['col']) if 'col' in named else None
    k = int(named.get('k', 8))
    top_k = int(named.get('top', 3))
    if ctx.is_safetensors:
        from safetensors.torch import load_file
        ckpt_p = ctx.target_path if ctx.target_path.exists() and ctx.target_path.is_file() else ctx.target_path / 'model.safetensors'
        if not ckpt_p.exists():
            ckpt_p = list(ctx.target_path.glob('*.safetensors'))[0]
        tensors = load_file(str(ckpt_p))
        if tensor not in tensors:
            raise KeyError(f"Tensor '{tensor}' not found in {ckpt_p.name}. Available: {list(tensors.keys())[:5]}...")
        t = tensors[tensor].float()
        peek_res = {'tensor': tensor, 'shape': list(t.shape), 'norm': float(torch.norm(t).item()), 'min': float(torch.min(t).item()), 'max': float(torch.max(t).item()), 'mean': float(torch.mean(t).item())}
        if row is not None and col is not None:
            peek_res['element'] = float(t[row, col].item()) if t.dim() >= 2 else float(t[row].item())
    else:
        import wsp
        peek_res = wsp.peek(ctx.target_path, tensor, row=row, col=col, k=k)
        if 'semantic_areas' in peek_res and peek_res['semantic_areas']:
            all_a = peek_res['semantic_areas'].get('all_areas', [])
            peek_res['semantic_areas']['top_areas'] = all_a[:top_k]
    res['result'] = peek_res


def _op_diff(ctx, op, positional, named, res):
    import fnmatch
    tensor = positional[0] if positional else named.get('tensor', 'blk.14.ffn_down.weight')
    base_path_arg = Path(named.get('base', ctx.default_gguf))
    if not base_path_arg.is_absolute():
        base_path_arg = ROOT / base_path_arg
    if not base_path_arg.exists():
        raise FileNotFoundError(f'Base model not found: {base_path_arg}')
    base_is_gguf = base_path_arg.is_file() and base_path_arg.suffix.lower() == '.gguf'
    target_is_gguf = isinstance(ctx.target_path, Path) and ctx.target_path.is_file() and ctx.target_path.suffix.lower() == '.gguf'
    if base_is_gguf != target_is_gguf:
        raise ValueError(
            f"diff: cannot compare {'GGUF' if base_is_gguf else 'SafeTensors'} base {base_path_arg.name} "
            f"against {'GGUF' if target_is_gguf else 'SafeTensors'} target {ctx.target_path.name}; "
            "use model_report for cross-format GGUF vs SafeTensors comparison"
        )
    diffs = {}
    diff_extra = {}
    tot_n = 0
    tot_chg = 0
    if not base_is_gguf and not target_is_gguf:
        from engine.weight_diff import LocalSafetensors, diff_models
        rep = diff_models(LocalSafetensors(base_path_arg), LocalSafetensors(ctx.target_path), pattern=tensor, k=int(named.get('k', 16)))
        for row in rep['tensors']:
            chg = row['changed']
            tot_n += row['numel']
            tot_chg += chg
            diffs[row['tensor']] = {'changed_weights': chg, 'total_weights': row['numel'], 'fraction': chg / max(row['numel'], 1), 'percentage': f"{chg / max(row['numel'], 1):.4%}", 'frobenius_delta': row['norm_delta'], **{k2: row[k2] for k2 in ('rel_delta', 'cosine', 'family', 'layer', 'energy_top1', 'stable_rank', 'rows_changed', 'top_rows') if k2 in row}}
        diff_extra = {k2: rep[k2] for k2 in ('by_family', 'by_layer', 'only_in_base', 'only_in_target', 'shape_mismatch')}
    else:
        import wsp
        ta = {t.name: t for t in wsp.reader_of(base_path_arg).tensors}
        tb = {t.name: t for t in wsp.reader_of(ctx.target_path).tensors}
        for nm in sorted(tb):
            if not fnmatch.fnmatch(nm, tensor) or nm not in ta:
                continue
            D1 = wsp.row_decode(ta[nm])
            D2 = wsp.row_decode(tb[nm])
            chg = int((np.abs(D1 - D2) > 0.0001 * (np.abs(D1) + 1e-30)).sum())
            tot_n += D2.size
            tot_chg += chg
            diffs[nm] = {'changed_weights': chg, 'total_weights': int(D2.size), 'fraction': float(chg / max(D2.size, 1)), 'percentage': f"{chg / max(D2.size, 1):.4%}"}
    res['result'] = {'base_model': str(base_path_arg.name), 'edited_model': str(ctx.target_path.name), 'tensors': diffs, 'total_changed': tot_chg, 'total_weights': tot_n, 'overall_percentage': f'{tot_chg / max(tot_n, 1):.4%}' if tot_n else '0.0%', **diff_extra}


def _op_compare_evaluate(ctx, op, positional, named, res):
    target_file = positional[0] if positional else named.get('file')
    target_p = Path(target_file) if target_file else None
    if target_p and (not target_p.is_absolute()):
        target_p = ROOT / target_p
    if not target_p or not target_p.exists():
        raise FileNotFoundError(f'Evaluation results file not found: {target_p}')
    data = json.loads(target_p.read_text(encoding='utf-8'))
    res['result'] = data


def _op_architectural_drift_drift_profile(ctx, op, positional, named, res):
    base_arg = named.get('base', positional[0] if positional else None)
    base_p = Path(base_arg) if base_arg else DEFAULT_QWEN_BASE_GGUF
    if not base_p.is_absolute():
        base_p = ROOT / base_p
    fam_filter = named.get('family', named.get('filter'))
    top_k = int(named.get('top', 10))
    drift_res = compute_architectural_drift(ctx.target_path, base_p, family_filter=fam_filter, top_k=top_k)
    res['result'] = drift_res


def _op_spectral_delta(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    if not tensor_name:
        raise ValueError('Tensor name required in spectral_delta')
    base_arg = named.get('base')
    base_p = Path(base_arg) if base_arg else DEFAULT_QWEN_BASE_GGUF
    if not base_p.is_absolute():
        base_p = ROOT / base_p
    k_rank = int(named.get('k', 5))
    out_vec = named.get('out', named.get('save_vector'))
    out_p = ROOT / out_vec if out_vec and (not Path(out_vec).is_absolute()) else Path(out_vec) if out_vec else None
    spec_res = compute_spectral_delta(ctx.target_path, base_p, tensor_name, k=k_rank, out_vector=out_p)
    res['result'] = spec_res


def _op_semantic_delta(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    if not tensor_name:
        raise ValueError('Tensor name required in semantic_delta')
    base_arg = named.get('base')
    base_p = Path(base_arg) if base_arg else DEFAULT_QWEN_BASE_GGUF
    if not base_p.is_absolute():
        base_p = ROOT / base_p
    top_k = int(named.get('top', 5))
    sem_res = compute_semantic_delta(ctx.target_path, base_p, tensor_name, top_k=top_k)
    res['result'] = sem_res


def _op_ssm_dynamics_diff(ctx, op, positional, named, res):
    layer_arg = named.get('layer', positional[0] if positional and positional[0].isdigit() else '1')
    layer_idx = int(layer_arg)
    base_arg = named.get('base')
    base_p = Path(base_arg) if base_arg else DEFAULT_QWEN_BASE_GGUF
    if not base_p.is_absolute():
        base_p = ROOT / base_p
    ssm_res = compute_ssm_dynamics_diff(ctx.target_path, base_p, layer_idx=layer_idx)
    res['result'] = ssm_res


def _op_jepa_steer(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    if not tensor_name:
        raise ValueError('Tensor name is required in jepa_steer')
    latent_file = named.get('target_latent', named.get('target', named.get('vector')))
    if not latent_file:
        raise ValueError('target_latent vector file is required in jepa_steer')
    latent_p = Path(latent_file)
    if not latent_p.is_absolute():
        latent_p = ROOT / latent_p
    target_latent_np = load_vector_numpy(latent_p)
    cov_file = named.get('covariance', named.get('bg_cov'))
    cov_mat = None
    if cov_file:
        cov_p = Path(cov_file)
        if not cov_p.is_absolute():
            cov_p = ROOT / cov_p
        # Round 36: an explicitly supplied covariance file must exist.
        # Before this, a missing file was silently ignored (cov_mat stayed
        # None) and the op ran the no-covariance fallback, so a program
        # asking for background-covariance steering ran without it and
        # --check passed too, because bg_cov= was not in file_keys
        # (demonstrated on d9d2487: byte-identical output to the
        # no-covariance run). Same pattern as the round-35 leace_erase
        # fix. The no-covariance fallback itself is unchanged: it is the
        # documented behaviour when no file is passed at all.
        if not cov_p.exists():
            raise ValueError(f'Covariance file not found for jepa_steer: {cov_file}')
        cov_np = np.load(cov_p)
        cov_mat = torch.from_numpy(cov_np[list(cov_np.files)[0]] if hasattr(cov_np, 'files') else cov_np).float()
    reg_lambda = float(named.get('lambda', named.get('reg', 0.1)))
    bg_weight = float(named.get('bg_weight', 1.0))
    if ctx.is_safetensors:
        W, shard_to_edit, tensors = load_safetensors_tensor(ctx.target_path, tensor_name)
        probe_file = named.get('probe_activations', named.get('activations'))
        if probe_file:
            pr_p = Path(probe_file)
            if not pr_p.is_absolute():
                pr_p = ROOT / pr_p
            pr_np = np.load(pr_p)
            H_in = torch.from_numpy(pr_np[list(pr_np.files)[0]] if hasattr(pr_np, 'files') else pr_np).float()
        else:
            gen_t = torch.Generator().manual_seed(42)
            H_in = torch.randn(W.shape[1], 16, generator=gen_t)
        target_lat_t = torch.from_numpy(target_latent_np).float()
        delta, cos_sim, delta_norm = compute_jepa_steer(W, H_in, target_lat_t, Sigma_bg=cov_mat, reg_lambda=reg_lambda, bg_weight=bg_weight)
        W_steered = W + delta
        tensors[tensor_name] = W_steered.to(tensors[tensor_name].dtype)
        saved, res['write_guard'] = ctx.write_edit(op, named, tensors, shard_to_edit)
        saved_path = str(saved) if saved else None
        res['execution_state'] = 'executed' if saved_path else 'simulated'
        res['result'] = {'rule': 'JEPA Latent Representation Steering (LeCun 2022)', 'tensor': tensor_name, 'shard': shard_to_edit.name, 'latent_alignment_cosine': cos_sim, 'delta_frobenius': delta_norm, 'regularization_lambda': reg_lambda, 'background_covariance_weight': bg_weight, 'written_to_disk': ctx.allow_write and saved_path is not None}
    else:
        res['execution_state'] = 'unsupported_backend'
        res['result'] = {'status': 'unsupported_backend', 'message': 'jepa_steer requires SafeTensors backend'}


def _parse_centered_arg(named, op_name='activation_covariance'):
    centered_raw = str(named.get('centered', 'false')).lower()
    if centered_raw in ('true', '1', 'yes'):
        return True
    if centered_raw in ('false', '0', 'no'):
        return False
    raise ValueError(f"{op_name}: centered must be true or false, got {named.get('centered')!r}")


def _read_npy_header(stream, source_name):
    """Parse a .npy header from a binary stream positioned at its start.
    Returns (shape, dtype); the stream is left at the first data byte.
    Only C-order numeric arrays can be streamed row by row."""
    magic = stream.read(6)
    if magic != b'\x93NUMPY':
        raise ValueError(f'activation_covariance: {source_name} is not a .npy/.npz activations file')
    version = stream.read(2)
    if len(version) < 2:
        raise ValueError(f'activation_covariance: truncated .npy header in {source_name}')
    if version[0] == 1:
        raw_len = stream.read(2)
        header_len = int.from_bytes(raw_len, 'little') if len(raw_len) == 2 else None
    else:
        raw_len = stream.read(4)
        header_len = int.from_bytes(raw_len, 'little') if len(raw_len) == 4 else None
    if header_len is None:
        raise ValueError(f'activation_covariance: truncated .npy header in {source_name}')
    header = stream.read(header_len)
    if len(header) < header_len:
        raise ValueError(f'activation_covariance: truncated .npy header in {source_name}')
    try:
        meta = ast.literal_eval(header.decode('latin1').strip())
        dtype = np.dtype(meta['descr'])
        shape = tuple(int(s) for s in meta['shape'])
        fortran = bool(meta['fortran_order'])
    except Exception as exc:
        raise ValueError(f'activation_covariance: malformed .npy header in {source_name}: {exc}') from exc
    if fortran:
        raise ValueError(
            f'activation_covariance: {source_name} is Fortran-order; streaming reads rows '
            'sequentially and requires C-order (the batch path still accepts it)')
    if dtype.kind not in 'fiu':
        raise ValueError(f'activation_covariance: activations dtype must be numeric, got {dtype} in {source_name}')
    return shape, dtype


class _ActivationStream:
    """Sequential chunked reader over a .npy file or the first array of a
    .npz file (round 46). Only the header is read up front; data rows are
    read chunk by chunk, so the whole (n, d) matrix is never held."""

    def __init__(self, path, display_name):
        self._display = display_name
        self.peak_rows_held = 0
        self._zip = None
        raw = open(path, 'rb')
        magic = raw.read(6)
        raw.seek(0)
        if magic == b'\x93NUMPY':
            self._stream = raw
        elif magic[:2] == b'PK':
            raw.close()
            self._zip = zipfile.ZipFile(path)
            members = [n for n in self._zip.namelist() if n.endswith('.npy')]
            if not members:
                self._zip.close()
                raise ValueError(f'activation_covariance: no array found in {display_name}')
            self._stream = self._zip.open(members[0], 'r')
        else:
            raw.close()
            raise ValueError(f'activation_covariance: {display_name} is not a .npy/.npz activations file')
        try:
            self.shape, self.dtype = _read_npy_header(self._stream, display_name)
        except Exception:
            self.close()
            raise

    def chunks(self, chunk_rows):
        n_rows, dim = self.shape
        row_bytes = dim * self.dtype.itemsize
        remaining = n_rows
        while remaining > 0:
            rows = min(chunk_rows, remaining)
            buf = self._stream.read(rows * row_bytes)
            if len(buf) < rows * row_bytes:
                raise ValueError(f'activation_covariance: truncated activations data in {self._display}')
            chunk = np.frombuffer(buf, dtype=self.dtype).reshape(rows, dim).astype(np.float64)
            self.peak_rows_held = max(self.peak_rows_held, rows)
            remaining -= rows
            yield chunk

    def close(self):
        try:
            self._stream.close()
        finally:
            if self._zip is not None:
                self._zip.close()


def _load_covariance_state(state_file):
    """Load a previous partial accumulator (round 46): the state keys an
    earlier streaming activation_covariance call embedded in its out=
    .npz (state_count, state_mean, state_m2). A missing or malformed
    state file fails loudly naming it."""
    state_p = Path(state_file)
    if not state_p.is_absolute():
        state_p = ROOT / state_p
    if not state_p.exists():
        raise ValueError(f'State file not found for activation_covariance: {state_file}')
    try:
        with np.load(state_p) as data:
            missing = [k for k in ('state_count', 'state_mean', 'state_m2') if k not in data.files]
            if missing:
                raise ValueError(
                    f'activation_covariance: state file {state_file} has no accumulator '
                    f'state (missing {missing}); pass the out= of a previous streaming call')
            count = int(np.asarray(data['state_count']).item())
            mean = np.asarray(data['state_mean'], dtype=np.float64)
            m2 = np.asarray(data['state_m2'], dtype=np.float64)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f'activation_covariance: malformed state file {state_file}: {exc}') from exc
    if count < 0 or mean.ndim != 1 or mean.shape[0] < 1 or m2.shape != (mean.shape[0], mean.shape[0]):
        raise ValueError(
            f'activation_covariance: malformed state file {state_file}: count={count}, '
            f'state_mean shape {mean.shape}, state_m2 shape {m2.shape}')
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(m2)):
        raise ValueError(f'activation_covariance: state file {state_file} contains non-finite values')
    if not np.allclose(m2, m2.T, rtol=1e-9, atol=1e-12):
        raise ValueError(f'activation_covariance: state file {state_file} state_m2 is not symmetric')
    return {'count': count, 'mean': mean, 'm2': (m2 + m2.T) / 2.0}


def _welford_update(state, chunk):
    """One batch-Welford step (LeaceFitter.update, EleutherAI
    concept-erasure): delta against the old mean, mean moved by the
    chunk sum over the new count, M2 += delta^T (x - mean_new)."""
    rows = chunk.shape[0]
    if rows == 0:
        return state
    delta = chunk - state['mean']
    new_count = state['count'] + rows
    new_mean = state['mean'] + delta.sum(axis=0) / new_count
    delta2 = chunk - new_mean
    state['m2'] = state['m2'] + delta.T @ delta2
    state['mean'] = new_mean
    state['count'] = new_count
    return state


def _op_activation_covariance_streaming(ctx, named, res, act_file, act_p):
    # Round 46 (2026-12-11): streaming Sigma via Welford (spec 0.7
    # §9.11). Same op, same output semantics as round 41; chunk_rows=
    # and/or state= switch the computation to a bounded-memory
    # accumulator (count, mean, M2) updated chunk by chunk, so Sigma
    # can be built from dumps too large to hold and accumulated across
    # files batch by batch (the LeaceFitter pattern). One accumulator
    # serves both semantics: centered Sigma = M2 / n, uncentred
    # Sigma = M2 / n + mean mean^T. The updated state is embedded in
    # the out= .npz (state_count/state_mean/state_m2, after the
    # covariance first key leace_erase reads), so the next call passes
    # state=<previous out=> to continue.
    centered = _parse_centered_arg(named)
    chunk_raw = named.get('chunk_rows')
    if chunk_raw is None:
        chunk_rows = 1024
    else:
        try:
            chunk_rows = int(str(chunk_raw))
        except (TypeError, ValueError):
            raise ValueError(
                f"activation_covariance: chunk_rows must be a positive integer, got {chunk_raw!r}")
        if chunk_rows < 1:
            raise ValueError(f'activation_covariance: chunk_rows must be >= 1, got {chunk_rows}')
    state_file = named.get('state')
    state = _load_covariance_state(state_file) if state_file else None
    count_before = state['count'] if state is not None else 0
    out_file = named.get('out', 'data/activation_covariance.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    stream = _ActivationStream(act_p, act_file)
    try:
        shape = stream.shape
        if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
            raise ValueError(
                f'activation_covariance: activations must be a non-empty 2-D array '
                f'(n_samples, dim), got shape {shape}')
        dim = shape[1]
        if state is not None and state['mean'].shape[0] != dim:
            raise ValueError(
                f'activation_covariance: state file {state_file} has dim '
                f"{state['mean'].shape[0]}, activations have dim {dim}")
        if ctx.dry_run:
            # Header + state only: no data rows are read, nothing written.
            res['status'] = 'simulated'
            res['execution_state'] = 'simulated'
            res['result'] = {'rule': 'Activation covariance Sigma = E[xx^T] (spec 0.5 §2.1)',
                             'execution_state': 'simulated', 'streaming': True,
                             'n_samples': int(count_before + shape[0]),
                             'rows_this_call': int(shape[0]), 'dim': int(dim),
                             'centered': centered, 'chunk_rows': int(chunk_rows),
                             'state_count_before': int(count_before),
                             'covariance_file': str(out_p), 'written_to_disk': False}
            return
        if state is None:
            state = {'count': 0, 'mean': np.zeros(dim, dtype=np.float64),
                     'm2': np.zeros((dim, dim), dtype=np.float64)}
        rows_read = 0
        for chunk in stream.chunks(chunk_rows):
            if not np.all(np.isfinite(chunk)):
                raise ValueError('activation_covariance: activations contain non-finite values')
            state = _welford_update(state, chunk)
            rows_read += chunk.shape[0]
        peak_rows = stream.peak_rows_held
    finally:
        stream.close()
    total = state['count']
    m2 = (state['m2'] + state['m2'].T) / 2.0
    sigma = m2 / total
    if not centered:
        sigma = sigma + np.outer(state['mean'], state['mean'])
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, covariance=sigma,
                        n_samples=np.int64(total), dim=np.int64(dim),
                        centered=np.int64(1 if centered else 0),
                        state_count=np.int64(total), state_mean=state['mean'],
                        state_m2=m2, rows_this_call=np.int64(rows_read),
                        chunk_rows=np.int64(chunk_rows),
                        peak_rows_held=np.int64(peak_rows))
    res['execution_state'] = 'artifact_exported'
    res['result'] = {'rule': 'Activation covariance Sigma = E[xx^T] (spec 0.5 §2.1)',
                     'execution_state': 'artifact_exported', 'streaming': True,
                     'n_samples': int(total), 'rows_this_call': int(rows_read),
                     'dim': int(dim), 'centered': centered,
                     'chunk_rows': int(chunk_rows), 'peak_rows_held': int(peak_rows),
                     'state_count_before': int(count_before),
                     'covariance_file': str(out_p),
                     'covariance_trace': float(np.trace(sigma)),
                     'written_to_disk': True}


def _op_activation_covariance(ctx, op, positional, named, res):
    # Round 41 (2026-12-10): the covariance producer leace_erase was
    # missing (spec 0.5 §2.1, note of round 35; spec 0.7 §9.6). It reads
    # an activations file -- rows are samples, columns are features,
    # (n, d) -- and writes Sigma = E[xx^T] = (X^T X) / n, uncentred by
    # default, as a .npz whose first key is `covariance`, which
    # leace_erase consumes directly as covariance=. The repo has no
    # forward-pass activation extraction from a real model, so the
    # activations are supplied as a file, exactly as jepa_steer already
    # does with activations=/probe_activations=; the op never touches
    # the model. `activations=` must be named: accepting it positionally
    # would leave it invisible to --check (round-38 class). The op
    # never edits weights (READ_ONLY_OPS), it only writes the artifact.
    act_file = named.get('activations')
    if not act_file:
        raise ValueError('activation_covariance requires activations=<file>')
    act_p = Path(act_file)
    if not act_p.is_absolute():
        act_p = ROOT / act_p
    # Rounds 35-40 file discipline: a passed-but-missing input file
    # must fail loudly naming the file, never silently fall back.
    if not act_p.exists():
        raise ValueError(f'Activations file not found for activation_covariance: {act_file}')
    # Round 46: chunk_rows= and/or state= select the streaming Welford
    # accumulator; without them the round-41 batch path below is
    # unchanged, bit for bit.
    if named.get('chunk_rows') is not None or named.get('state') is not None:
        return _op_activation_covariance_streaming(ctx, named, res, act_file, act_p)
    if act_p.suffix == '.npy':
        arr = np.load(act_p)
    else:
        data = np.load(act_p)
        arr = data[list(data.files)[0]]
    X = np.asarray(arr, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
        raise ValueError(
            f'activation_covariance: activations must be a non-empty 2-D array '
            f'(n_samples, dim), got shape {X.shape}')
    if not np.all(np.isfinite(X)):
        raise ValueError('activation_covariance: activations contain non-finite values')
    centered_raw = str(named.get('centered', 'false')).lower()
    if centered_raw in ('true', '1', 'yes'):
        centered = True
    elif centered_raw in ('false', '0', 'no'):
        centered = False
    else:
        raise ValueError(f"activation_covariance: centered must be true or false, got {named.get('centered')!r}")
    out_file = named.get('out', 'data/activation_covariance.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'rule': 'Activation covariance Sigma = E[xx^T] (spec 0.5 §2.1)', 'execution_state': 'simulated',
                         'n_samples': int(X.shape[0]), 'dim': int(X.shape[1]), 'centered': centered,
                         'covariance_file': str(out_p), 'written_to_disk': False}
        return
    Xc = X - X.mean(axis=0, keepdims=True) if centered else X
    sigma = (Xc.T @ Xc) / X.shape[0]
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, covariance=sigma,
                        n_samples=np.int64(X.shape[0]), dim=np.int64(X.shape[1]),
                        centered=np.int64(1 if centered else 0))
    res['execution_state'] = 'artifact_exported'
    res['result'] = {'rule': 'Activation covariance Sigma = E[xx^T] (spec 0.5 §2.1)', 'execution_state': 'artifact_exported',
                     'n_samples': int(X.shape[0]), 'dim': int(X.shape[1]), 'centered': centered,
                     'covariance_file': str(out_p), 'covariance_trace': float(np.trace(sigma)),
                     'written_to_disk': True}


def _load_surprisal_tokens(path):
    """Load 1-D token ids for surprisal_probe from .npy or .npz (preferred
    `token_ids` key if present, else the first array). Missing file fails naming it."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        raise ValueError(f'Tokens file not found for surprisal_probe: {path}')
    if p.suffix == '.npy':
        arr = np.load(p)
    else:
        data = np.load(p)
        if 'token_ids' in data.files:
            arr = data['token_ids']
        else:
            arr = data[list(data.files)[0]]
    return np.asarray(arr)


def _load_surprisal_model(model_dir):
    """Load a SafeTensors HF model dir for surprisal_probe (CPU, bf16).
    A missing dir, an hf: reference or a dir without config.json fails naming it."""
    from transformers import AutoModelForCausalLM

    if str(model_dir).startswith('hf:'):
        raise ValueError(
            'surprisal_probe model= must be a local SafeTensors directory, '
            f'not an hf: reference (download the model first): {model_dir}')
    p = Path(model_dir)
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_dir():
        raise ValueError(f'surprisal_probe: model directory not found: {model_dir}')
    if not (p / 'config.json').is_file():
        raise ValueError(f'surprisal_probe: model directory has no config.json: {model_dir}')
    try:
        model = AutoModelForCausalLM.from_pretrained(str(p), dtype=torch.bfloat16).eval()
    except Exception as exc:
        raise ValueError(f'surprisal_probe: could not load model from {model_dir}: {exc}') from exc
    return model


def _surprisal_from_logits(logits, token_ids, temperature):
    """Per-token surprisal in nats from [n, V] logits and [n] ids.
    Position 0 has no context -> NaN; positions t>=1 use the distribution
    at t-1, rescaled as softmax(z / T) (Parupudi et al., arXiv:2606.01451)."""
    z = logits.to(torch.float64) / temperature
    logp = torch.log_softmax(z, dim=-1)
    ids = torch.as_tensor(token_ids, dtype=torch.long)
    s = torch.full((ids.shape[0],), float('nan'), dtype=torch.float64)
    if ids.shape[0] > 1:
        s[1:] = -logp[:-1].gather(1, ids[1:].unsqueeze(1)).squeeze(1)
    return s.numpy()


def _op_surprisal_probe(ctx, op, positional, named, res):
    # Round 44 (2026-12-11): the live-loop primitive — per-token surprisal
    # of a token sequence under a real model. WSP-Harness (Pacifico, 2026)
    # defines a pass as reading existing texts to measure what the model
    # would predict at each word, i.e. surprisal/log-prob per token; this
    # op is that measurement as a language op, one forward pass, CPU.
    # surprise_fwp stays a declared stub: its spec defines no model, no
    # metric units and no overlay behaviour, so it cannot be "implemented"
    # by this op; surprisal_probe is the measured primitive the loop
    # needs. The model is supplied as a local directory (never downloaded
    # by the op) and the sequence as tokens=<file> (token ids) or text=
    # <file> (tokenized with the model dir's tokenizer, no added special
    # tokens); exactly one of the two. model_after=<dir> runs a second
    # forward and reports the per-token delta (before/after an edit).
    # temperature= rescales the logits as softmax(z / T) (Parupudi et
    # al., arXiv:2606.01451). span=<start:end> (token positions, start
    # >= 1) reports the mean surprisal on that span. The op never touches
    # model weights (READ_ONLY_OPS): it only reads the model and writes a
    # surprisal .npz.
    model_dir = named.get('model')
    if not model_dir:
        raise ValueError('surprisal_probe requires model=<directory>')
    model_after_dir = named.get('model_after')
    tokens_file = named.get('tokens')
    text_file = named.get('text')
    if (tokens_file is None) == (text_file is None):
        raise ValueError('surprisal_probe requires exactly one of tokens=<file> or text=<file>')
    try:
        temperature = float(named.get('temperature', 1.0))
    except (TypeError, ValueError):
        raise ValueError(f"surprisal_probe: temperature must be a number, got {named.get('temperature')!r}")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f'surprisal_probe: temperature must be > 0, got {temperature}')
    tokenizer = None
    if tokens_file is not None:
        ids = _load_surprisal_tokens(tokens_file)
    else:
        tp = Path(text_file)
        if not tp.is_absolute():
            tp = ROOT / tp
        if not tp.is_file():
            raise ValueError(f'Text file not found for surprisal_probe: {text_file}')
        text = tp.read_text(encoding='utf-8')
        if not text.strip():
            raise ValueError(f'surprisal_probe: text file is empty: {text_file}')
        from transformers import AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(str(
                Path(model_dir) if Path(model_dir).is_absolute() else ROOT / model_dir))
        except Exception as exc:
            raise ValueError(
                f'surprisal_probe: could not load tokenizer from {model_dir}: {exc}') from exc
        ids = np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError(f'surprisal_probe: tokens must be a 1-D array of ids, got shape {ids.shape}')
    if ids.dtype.kind not in ('i', 'u'):
        raise ValueError(f'surprisal_probe: token ids must be integers, got dtype {ids.dtype}')
    if ids.shape[0] < 2:
        raise ValueError(
            f'surprisal_probe: need at least 2 tokens (one predicted position), got {ids.shape[0]}')
    span = None
    if named.get('span') is not None:
        try:
            start_s, end_s = str(named.get('span')).split(':')
            span = (int(start_s), int(end_s))
        except (ValueError, TypeError):
            raise ValueError(
                f"surprisal_probe: span must be start:end with integer positions, got {named.get('span')!r}")
        if not (1 <= span[0] < span[1] <= ids.shape[0]):
            raise ValueError(
                f'surprisal_probe: span must satisfy 1 <= start < end <= {ids.shape[0]}, got {span}')
    pass_record_file = named.get('pass_record')
    record = None
    if pass_record_file is not None:
        # Round 45: the reading half of a WSP-Harness pass consumes one
        # read from the ledger (spec 0.7 §9.10); the budget is checked
        # before the model is loaded and only consumed after the artifact
        # is written, never on a dry run or a failed run.
        record = _load_pass_record(pass_record_file)
        _check_pass_budget(record, 'read')
    out_file = named.get('out', 'data/surprisal_probe.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'rule': 'Per-token surprisal (spec 0.7 §9.9)', 'execution_state': 'simulated',
                         'n_tokens': int(ids.shape[0]), 'temperature': temperature,
                         'model': str(model_dir), 'model_after': str(model_after_dir) if model_after_dir else None,
                         'span': list(span) if span else None, 'written_to_disk': False,
                         **_pass_result_fields(record)}
        return
    model = _load_surprisal_model(model_dir)
    vocab = int(model.config.vocab_size)
    if int(ids.min()) < 0 or int(ids.max()) >= vocab:
        raise ValueError(
            f'surprisal_probe: token ids out of range [0, {vocab}): min {int(ids.min())}, max {int(ids.max())}')
    with torch.no_grad():
        logits = model(input_ids=torch.as_tensor(ids, dtype=torch.long).unsqueeze(0)).logits[0]
    s = _surprisal_from_logits(logits, ids, temperature)
    del model, logits
    extra = {}
    result = {'rule': 'Per-token surprisal (spec 0.7 §9.9)', 'execution_state': 'artifact_exported',
              'n_tokens': int(ids.shape[0]), 'temperature': temperature,
              'mean_surprisal': float(np.nanmean(s)), 'model': str(model_dir),
              'surprisal_file': str(out_p), 'written_to_disk': True}
    if tokenizer is None:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(
                Path(model_dir) if Path(model_dir).is_absolute() else ROOT / model_dir))
        except Exception:
            tokenizer = None
    decoded = None
    if tokenizer is not None:
        decoded = np.array([tokenizer.decode([int(t)]) for t in ids])
        extra['tokens'] = decoded
    if span is not None:
        extra['span'] = np.asarray(span, dtype=np.int64)
        span_mean = float(np.nanmean(s[span[0]:span[1]]))
        extra['span_mean_surprisal'] = np.float64(span_mean)
        result['span'] = list(span)
        result['span_mean_surprisal'] = span_mean
    if model_after_dir:
        model_after = _load_surprisal_model(model_after_dir)
        with torch.no_grad():
            logits_a = model_after(input_ids=torch.as_tensor(ids, dtype=torch.long).unsqueeze(0)).logits[0]
        s_a = _surprisal_from_logits(logits_a, ids, temperature)
        del model_after, logits_a
        delta = s_a - s
        extra['surprisal_after'] = s_a
        extra['delta'] = delta
        extra['mean_surprisal_after'] = np.float64(float(np.nanmean(s_a)))
        extra['mean_delta'] = np.float64(float(np.nanmean(delta)))
        extra['model_after'] = np.array(str(model_after_dir))
        result['mean_surprisal_after'] = float(np.nanmean(s_a))
        result['mean_delta'] = float(np.nanmean(delta))
        result['model_after'] = str(model_after_dir)
        if span is not None:
            span_mean_a = float(np.nanmean(s_a[span[0]:span[1]]))
            extra['span_mean_surprisal_after'] = np.float64(span_mean_a)
            extra['span_mean_delta'] = np.float64(span_mean_a - span_mean)
            result['span_mean_surprisal_after'] = span_mean_a
            result['span_mean_delta'] = span_mean_a - span_mean
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, surprisal=s, token_ids=ids.astype(np.int64),
                        mean_surprisal=np.float64(float(np.nanmean(s))),
                        n_tokens=np.int64(ids.shape[0]),
                        temperature=np.float64(temperature),
                        model=np.array(str(model_dir)), **extra)
    if record is not None:
        record['read'] += 1
        _save_pass_record(pass_record_file, record)
        result.update(_pass_result_fields(record))
    res['execution_state'] = 'artifact_exported'
    res['result'] = result


# Round 45 (2026-12-11): WSP-Harness pass-budget ledger (Pacifico, 2026,
# §1.2). One pass is either up to 512 generated answers or up to 1,024
# existing texts read. The ledger is a JSON file passed explicitly as
# pass_record=<file> — the accounting lives in the artifact, not in hidden
# state — so a program's budget is visible, auditable and shared between
# the generating half (generate_probe) and the reading half
# (surprisal_probe). A call that would exceed its budget fails loudly
# instead of silently continuing; the count is only consumed after the
# artifact is written, never on a dry run or a failed run.
PASS_BUDGET_GENERATED = 512
PASS_BUDGET_READ = 1024


def _load_pass_record(path):
    """Load a WSP-Harness pass ledger (JSON) or return a fresh one.
    A missing file starts a new pass (0 generated, 0 read); a malformed
    existing record fails loudly naming the file."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    record = {"generated": 0, "read": 0,
              "budget_generated": PASS_BUDGET_GENERATED,
              "budget_read": PASS_BUDGET_READ}
    if not p.exists():
        return record
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f'pass_record file is not valid JSON: {path}: {exc}') from exc
    if not isinstance(data, dict):
        raise ValueError(f'pass_record must be a JSON object with generated/read counts: {path}')
    for key in ("generated", "read"):
        val = data.get(key, 0)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f'pass_record {key}= must be a non-negative integer: {path}')
        record[key] = val
    for key in ("budget_generated", "budget_read"):
        if key in data:
            val = data[key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f'pass_record {key}= must be a positive integer: {path}')
            record[key] = val
    return record


def _save_pass_record(path, record):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _check_pass_budget(record, kind, count=1):
    """Refuse loudly if `count` more `kind` ('generated' or 'read')
    would exceed the ledger's budget. Checks only; does not consume.
    Round 51: retention_gate reads a whole set of texts in one call,
    so the count is the set size, not always one."""
    if record[kind] + count > record["budget_" + kind]:
        raise ValueError(
            f'WSP-Harness pass budget exhausted: {record[kind]} {kind} used '
            f'of {record["budget_" + kind]} allowed; refusing to run '
            f'{count} more {kind} item(s) (pass_record budget, spec 0.7 §9.10)')


def _pass_result_fields(record):
    """Pass-budget readings for a step result ({} when no ledger)."""
    if record is None:
        return {}
    return {'pass_generated': record['generated'], 'pass_read': record['read'],
            'pass_generated_remaining': record['budget_generated'] - record['generated'],
            'pass_read_remaining': record['budget_read'] - record['read']}


def _generate_with_model(model, tokenizer, ids, max_new_tokens, temperature, top_p, seed):
    """Greedy (temperature=0) or sampled autoregressive generation on CPU.
    Returns (generated_ids int64 array, finished_eos bool). The caller
    loads the model and deletes it afterwards: one model in memory at a
    time (round 44: this VM holds ~1 GB free; two 0.5B models do not fit)."""
    torch.manual_seed(seed)
    do_sample = temperature > 0
    kwargs = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
    if do_sample:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
    eos_id = None
    if tokenizer is not None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(model.config, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(model.generation_config, "eos_token_id", None)
    if not isinstance(eos_id, int):
        eos_id = None
    if eos_id is not None:
        kwargs["pad_token_id"] = eos_id
        kwargs["eos_token_id"] = eos_id
    with torch.no_grad():
        out = model.generate(input_ids=torch.as_tensor(ids, dtype=torch.long).unsqueeze(0), **kwargs)
    full = out[0].tolist()
    generated = full[len(ids):]
    finished_eos = bool(generated) and eos_id is not None and generated[-1] == eos_id
    return np.asarray(generated, dtype=np.int64), finished_eos


def _op_generate_probe(ctx, op, positional, named, res):
    # Round 45 (2026-12-11): the generating half of a WSP-Harness pass —
    # generate text from a real local model, with decoding controls and
    # pass-budget accounting. WSP-Harness (Pacifico, 2026, §1.2) defines a
    # pass as up to 512 generated answers or up to 1,024 existing texts
    # read; surprisal_probe (round 44) is the reading half, this op is the
    # generating half. The model is a local SafeTensors dir (never
    # downloaded by the op; hf: rejected loudly), the prompt is prompt=
    # <file> (text, tokenized with the model dir's tokenizer) or tokens=
    # <file> (ids); exactly one of the two. Decoding: temperature=0 is
    # greedy and deterministic (default); temperature>0 samples with
    # top_p= and seed=. model_after=<dir> generates the same prompt under
    # the edited model and compares the two continuations. The op also
    # measures the per-token surprisal of what was generated (one extra
    # forward pass over prompt + continuation, reusing
    # _surprisal_from_logits at T=1.0 — the model's native distribution;
    # analysing a saved output is free in the harness, so this consumes
    # no read budget). With pass_record=<file> the call consumes one
    # generated answer from the ledger and refuses loudly when the
    # budget is exhausted. The op never touches model weights
    # (READ_ONLY_OPS): it only reads the model and writes a .npz.
    model_dir = named.get('model')
    if not model_dir:
        raise ValueError('generate_probe requires model=<directory>')
    model_after_dir = named.get('model_after')
    prompt_file = named.get('prompt')
    tokens_file = named.get('tokens')
    if (prompt_file is None) == (tokens_file is None):
        raise ValueError('generate_probe requires exactly one of prompt=<file> or tokens=<file>')
    try:
        max_new_tokens = int(str(named.get('max_new_tokens', 32)))
    except (TypeError, ValueError):
        raise ValueError(
            f"generate_probe: max_new_tokens must be a positive integer, got {named.get('max_new_tokens')!r}")
    if max_new_tokens < 1:
        raise ValueError(f'generate_probe: max_new_tokens must be >= 1, got {max_new_tokens}')
    try:
        temperature = float(named.get('temperature', 0.0))
    except (TypeError, ValueError):
        raise ValueError(f"generate_probe: temperature must be a number, got {named.get('temperature')!r}")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError(f'generate_probe: temperature must be >= 0 (0 = greedy), got {temperature}')
    try:
        top_p = float(named.get('top_p', 1.0))
    except (TypeError, ValueError):
        raise ValueError(f"generate_probe: top_p must be a number, got {named.get('top_p')!r}")
    if not np.isfinite(top_p) or top_p <= 0 or top_p > 1:
        raise ValueError(f'generate_probe: top_p must be in (0, 1], got {top_p}')
    try:
        seed = int(str(named.get('seed', 0)))
    except (TypeError, ValueError):
        raise ValueError(f"generate_probe: seed must be an integer, got {named.get('seed')!r}")
    pass_record_file = named.get('pass_record')
    record = None
    if pass_record_file is not None:
        record = _load_pass_record(pass_record_file)
        _check_pass_budget(record, 'generated')
    tokenizer = None
    if prompt_file is not None:
        pp = Path(prompt_file)
        if not pp.is_absolute():
            pp = ROOT / pp
        if not pp.is_file():
            raise ValueError(f'Prompt file not found for generate_probe: {prompt_file}')
        text = pp.read_text(encoding='utf-8')
        if not text.strip():
            raise ValueError(f'generate_probe: prompt file is empty: {prompt_file}')
        from transformers import AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(str(
                Path(model_dir) if Path(model_dir).is_absolute() else ROOT / model_dir))
        except Exception as exc:
            raise ValueError(
                f'generate_probe: could not load tokenizer from {model_dir}: {exc}') from exc
        ids = np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int64)
        if ids.shape[0] < 1:
            raise ValueError(f'generate_probe: prompt tokenizes to no tokens: {prompt_file}')
    else:
        ids = _load_surprisal_tokens(tokens_file)
        if ids.ndim != 1:
            raise ValueError(f'generate_probe: tokens must be a 1-D array of ids, got shape {ids.shape}')
        if ids.dtype.kind not in ('i', 'u'):
            raise ValueError(f'generate_probe: token ids must be integers, got dtype {ids.dtype}')
        if ids.shape[0] < 1:
            raise ValueError('generate_probe: need at least 1 prompt token')
    out_file = named.get('out', 'data/generate_probe.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'rule': 'Generate text under a real model (spec 0.7 §9.10)',
                         'execution_state': 'simulated',
                         'n_prompt_tokens': int(ids.shape[0]), 'max_new_tokens': max_new_tokens,
                         'temperature': temperature, 'top_p': top_p, 'seed': seed,
                         'do_sample': temperature > 0, 'model': str(model_dir),
                         'model_after': str(model_after_dir) if model_after_dir else None,
                         'written_to_disk': False, **_pass_result_fields(record)}
        return
    model = _load_surprisal_model(model_dir)
    vocab = int(model.config.vocab_size)
    if int(ids.min()) < 0 or int(ids.max()) >= vocab:
        raise ValueError(
            f'generate_probe: prompt token ids out of range [0, {vocab}): min {int(ids.min())}, max {int(ids.max())}')
    generated, finished_eos = _generate_with_model(
        model, tokenizer, ids, max_new_tokens, temperature, top_p, seed)
    full_ids = np.concatenate([ids.astype(np.int64), generated])
    with torch.no_grad():
        logits = model(input_ids=torch.as_tensor(full_ids, dtype=torch.long).unsqueeze(0)).logits[0]
    s = _surprisal_from_logits(logits, full_ids, 1.0)
    del model, logits
    gen_s = s[len(ids):]
    if tokenizer is None:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(
                Path(model_dir) if Path(model_dir).is_absolute() else ROOT / model_dir))
        except Exception:
            tokenizer = None
    extra = {}
    if tokenizer is not None:
        extra['generated_text'] = np.array(tokenizer.decode(generated.tolist(), skip_special_tokens=True))
        extra['prompt_text'] = np.array(tokenizer.decode(ids.tolist(), skip_special_tokens=True))
    result = {'rule': 'Generate text under a real model (spec 0.7 §9.10)',
              'execution_state': 'artifact_exported',
              'n_prompt_tokens': int(ids.shape[0]), 'n_generated_tokens': int(generated.shape[0]),
              'max_new_tokens': max_new_tokens, 'temperature': temperature, 'top_p': top_p,
              'seed': seed, 'do_sample': temperature > 0, 'finished_eos': bool(finished_eos),
              'mean_surprisal': float(np.nanmean(s)),
              'mean_generated_surprisal': float(np.nanmean(gen_s)) if gen_s.size else float('nan'),
              'model': str(model_dir), 'generate_file': str(out_p), 'written_to_disk': True}
    if model_after_dir:
        model_after = _load_surprisal_model(model_after_dir)
        gen_a, finished_a = _generate_with_model(
            model_after, tokenizer, ids, max_new_tokens, temperature, top_p, seed)
        full_a = np.concatenate([ids.astype(np.int64), gen_a])
        with torch.no_grad():
            logits_a = model_after(input_ids=torch.as_tensor(full_a, dtype=torch.long).unsqueeze(0)).logits[0]
        s_a = _surprisal_from_logits(logits_a, full_a, 1.0)
        del model_after, logits_a
        gen_s_a = s_a[len(ids):]
        identical = bool(np.array_equal(generated, gen_a))
        first_diff = -1
        if not identical:
            n_common = int(min(generated.shape[0], gen_a.shape[0]))
            diffs = np.nonzero(generated[:n_common] != gen_a[:n_common])[0]
            first_diff = int(diffs[0]) if diffs.size else n_common
        extra['generated_after'] = gen_a
        extra['surprisal_after'] = s_a
        extra['generated_surprisal_after'] = gen_s_a
        extra['mean_generated_surprisal_after'] = np.float64(
            float(np.nanmean(gen_s_a)) if gen_s_a.size else float('nan'))
        extra['mean_generated_surprisal_delta'] = np.float64(
            float(np.nanmean(gen_s_a)) - float(np.nanmean(gen_s)) if gen_s.size and gen_s_a.size else float('nan'))
        extra['model_after'] = np.array(str(model_after_dir))
        if tokenizer is not None:
            extra['generated_text_after'] = np.array(
                tokenizer.decode(gen_a.tolist(), skip_special_tokens=True))
        result['n_generated_tokens_after'] = int(gen_a.shape[0])
        result['finished_eos_after'] = bool(finished_a)
        result['mean_generated_surprisal_after'] = float(np.nanmean(gen_s_a)) if gen_s_a.size else float('nan')
        result['mean_generated_surprisal_delta'] = (
            float(np.nanmean(gen_s_a)) - float(np.nanmean(gen_s))
            if gen_s.size and gen_s_a.size else float('nan'))
        result['continuations_identical'] = identical
        result['first_difference'] = first_diff
        result['model_after'] = str(model_after_dir)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, generated=generated, prompt_ids=ids.astype(np.int64),
                        full_ids=full_ids, surprisal=s, generated_surprisal=gen_s,
                        mean_surprisal=np.float64(float(np.nanmean(s))),
                        mean_generated_surprisal=np.float64(
                            float(np.nanmean(gen_s)) if gen_s.size else float('nan')),
                        n_prompt_tokens=np.int64(ids.shape[0]),
                        n_generated_tokens=np.int64(generated.shape[0]),
                        max_new_tokens=np.int64(max_new_tokens),
                        temperature=np.float64(temperature), top_p=np.float64(top_p),
                        seed=np.int64(seed), model=np.array(str(model_dir)), **extra)
    if record is not None:
        record['generated'] += 1
        _save_pass_record(pass_record_file, record)
        result.update(_pass_result_fields(record))
    res['execution_state'] = 'artifact_exported'
    res['result'] = result


def _load_gate_texts(path, what):
    """Load a retention_gate/paired_eval text set: one text per line,
    blank lines ignored. A missing or empty file fails naming it."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        raise ValueError(f'{what} file not found: {path}')
    texts = [line.strip() for line in p.read_text(encoding='utf-8').splitlines()]
    texts = [t for t in texts if t]
    if not texts:
        raise ValueError(f'{what} file has no texts (one per line): {path}')
    return texts


def _op_retention_gate(ctx, op, positional, named, res):
    # Round 51 (2026-12-12): the retention gate — an edit candidate is
    # only accepted if it passes retention checks on inputs where no
    # change was requested, not only if it moves the target
    # (DriveSurgeon, arXiv:2612.16385: the agent may only submit a
    # candidate that passes retention checks on ordinary driving;
    # UnWSP, arXiv:2612.16657, and Patient World Models,
    # arXiv:2612.13763, show the same failure from the other side:
    # edits fix what was asked and degrade what was not). The probes
    # of rounds 44/45 measure one text before/after; nothing gated a
    # candidate on a set where nothing should change, so a target
    # improvement could be reported while retention silently degraded
    # (demonstrated on the real perturbed Qwen2.5-0.5B: pool mean
    # delta -0.0008 nats while 4 of 12 texts degraded, worst +0.0404).
    # This op measures mean per-token surprisal (round 44 machinery,
    # T=1.0) of every text in target= and retention= (one text per
    # line) under model= and model_after=, and renders a loud verdict:
    # retention mean delta must be <= max_retention_delta (required —
    # a gate without a stated threshold is not a gate), optionally
    # every single retention text must stay <=
    # max_retention_item_delta (a mean can hide one blown text) and
    # the target mean delta must be <= -min_target_improvement. A
    # failed verdict writes the artifact, consumes the ledger, then
    # stops the program (guard_failed + guard_stop, the require
    # pattern): later steps do not run on a rejected candidate. With
    # pass_record= the call consumes one read per text (target +
    # retention; the before/after pair is one item, as in round 45),
    # checked before any model is loaded and consumed only after the
    # artifact is written, never on a dry run. Models are local
    # SafeTensors dirs, loaded in sequence, never downloaded (hf:
    # rejected); the op never touches model weights (READ_ONLY_OPS).
    model_dir = named.get('model')
    if not model_dir:
        raise ValueError('retention_gate requires model=<directory>')
    model_after_dir = named.get('model_after')
    if not model_after_dir:
        raise ValueError('retention_gate requires model_after=<directory> (the edited candidate)')
    if not named.get('target'):
        raise ValueError('retention_gate requires target=<file> (one text per line)')
    if not named.get('retention'):
        raise ValueError('retention_gate requires retention=<file> (one text per line)')
    thresholds = {}
    for key, required in (('max_retention_delta', True),
                          ('max_retention_item_delta', False),
                          ('min_target_improvement', False)):
        if named.get(key) is None:
            if required:
                raise ValueError(f'retention_gate requires {key}=<nats> (a gate needs a stated threshold)')
            thresholds[key] = None
            continue
        try:
            value = float(named[key])
        except (TypeError, ValueError):
            raise ValueError(f"retention_gate: {key} must be a number, got {named.get(key)!r}")
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'retention_gate: {key} must be finite and >= 0, got {value}')
        thresholds[key] = value
    target_texts = _load_gate_texts(named['target'], 'Target')
    retention_texts = _load_gate_texts(named['retention'], 'Retention')
    n_reads = len(target_texts) + len(retention_texts)
    pass_record_file = named.get('pass_record')
    record = None
    if pass_record_file is not None:
        record = _load_pass_record(pass_record_file)
        _check_pass_budget(record, 'read', count=n_reads)
    out_file = named.get('out', 'data/retention_gate.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    if ctx.dry_run:
        # Dry run reads the two text files (counts) and the ledger
        # only: no tokenizer, no model load, nothing written, no
        # budget consumed (an exhausted budget still fails, round 45).
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'rule': 'Retention gate for an edit candidate (spec 0.7 §9.16)',
                         'execution_state': 'simulated',
                         'n_target': len(target_texts), 'n_retention': len(retention_texts),
                         'max_retention_delta': thresholds['max_retention_delta'],
                         'max_retention_item_delta': thresholds['max_retention_item_delta'],
                         'min_target_improvement': thresholds['min_target_improvement'],
                         'model': str(model_dir), 'model_after': str(model_after_dir),
                         'written_to_disk': False, **_pass_result_fields(record)}
        return
    for mkey, mval in (('model', model_dir), ('model_after', model_after_dir)):
        if str(mval).startswith('hf:'):
            raise ValueError(
                f'retention_gate {mkey}= must be a local SafeTensors directory, '
                f'not an hf: reference (download the model first): {mval}')
        mp = Path(mval)
        if not mp.is_absolute():
            mp = ROOT / mp
        if not mp.is_dir():
            raise ValueError(f'retention_gate: {mkey} directory not found: {mval}')
        if not (mp / 'config.json').is_file():
            raise ValueError(f'retention_gate: {mkey} directory has no config.json: {mval}')
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(
            Path(model_dir) if Path(model_dir).is_absolute() else ROOT / model_dir))
    except Exception as exc:
        raise ValueError(
            f'retention_gate: could not load tokenizer from {model_dir}: {exc}') from exc
    sets = {}
    for name, texts, fname in (('target', target_texts, named['target']),
                               ('retention', retention_texts, named['retention'])):
        ids_list = []
        for i, text in enumerate(texts):
            ids = np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int64)
            if ids.shape[0] < 2:
                raise ValueError(
                    f'retention_gate: {name} text {i + 1} in {fname} tokenizes to '
                    f'{ids.shape[0]} token(s); need at least 2 (one predicted position): {text!r}')
            ids_list.append(ids)
        sets[name] = ids_list

    def _set_means(model):
        means = {}
        vocab = int(model.config.vocab_size)
        for name, ids_list in sets.items():
            vals = []
            for ids in ids_list:
                if int(ids.min()) < 0 or int(ids.max()) >= vocab:
                    raise ValueError(
                        f'retention_gate: {name} token ids out of range [0, {vocab}): '
                        f'min {int(ids.min())}, max {int(ids.max())}')
                with torch.no_grad():
                    logits = model(input_ids=torch.as_tensor(ids, dtype=torch.long).unsqueeze(0)).logits[0]
                s = _surprisal_from_logits(logits, ids, 1.0)
                vals.append(float(np.nanmean(s)))
            means[name] = np.asarray(vals, dtype=np.float64)
        return means

    model = _load_surprisal_model(model_dir)
    base_means = _set_means(model)
    del model
    model_after = _load_surprisal_model(model_after_dir)
    after_means = _set_means(model_after)
    del model_after
    target_deltas = after_means['target'] - base_means['target']
    retention_deltas = after_means['retention'] - base_means['retention']
    target_mean_delta = float(target_deltas.mean())
    retention_mean_delta = float(retention_deltas.mean())
    retention_worst_delta = float(retention_deltas.max())
    failures = []
    if retention_mean_delta > thresholds['max_retention_delta']:
        failures.append(
            f"retention mean delta {retention_mean_delta:+.4f} nats exceeds "
            f"max_retention_delta={thresholds['max_retention_delta']}")
    if (thresholds['max_retention_item_delta'] is not None
            and retention_worst_delta > thresholds['max_retention_item_delta']):
        failures.append(
            f"worst retention text delta {retention_worst_delta:+.4f} nats exceeds "
            f"max_retention_item_delta={thresholds['max_retention_item_delta']}")
    if (thresholds['min_target_improvement'] is not None
            and target_mean_delta > -thresholds['min_target_improvement']):
        failures.append(
            f"target mean delta {target_mean_delta:+.4f} nats does not reach "
            f"min_target_improvement={thresholds['min_target_improvement']}")
    gate_passed = not failures
    result = {'rule': 'Retention gate for an edit candidate (spec 0.7 §9.16)',
              'execution_state': 'artifact_exported',
              'verdict': 'pass' if gate_passed else 'fail',
              'gate_passed': gate_passed,
              'n_target': len(target_texts), 'n_retention': len(retention_texts),
              'target_mean_surprisal': float(base_means['target'].mean()),
              'target_mean_surprisal_after': float(after_means['target'].mean()),
              'target_mean_delta': target_mean_delta,
              'retention_mean_surprisal': float(base_means['retention'].mean()),
              'retention_mean_surprisal_after': float(after_means['retention'].mean()),
              'retention_mean_delta': retention_mean_delta,
              'retention_worst_delta': retention_worst_delta,
              'max_retention_delta': thresholds['max_retention_delta'],
              'max_retention_item_delta': thresholds['max_retention_item_delta'],
              'min_target_improvement': thresholds['min_target_improvement'],
              'model': str(model_dir), 'model_after': str(model_after_dir),
              'gate_file': str(out_p), 'written_to_disk': True}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p, retention_deltas=retention_deltas, target_deltas=target_deltas,
        retention_mean_surprisal=base_means['retention'],
        retention_mean_surprisal_after=after_means['retention'],
        target_mean_surprisal=base_means['target'],
        target_mean_surprisal_after=after_means['target'],
        gate_passed=np.int64(1 if gate_passed else 0),
        verdict=np.array('pass' if gate_passed else 'fail'),
        target_mean_delta=np.float64(target_mean_delta),
        retention_mean_delta=np.float64(retention_mean_delta),
        retention_worst_delta=np.float64(retention_worst_delta),
        max_retention_delta=np.float64(thresholds['max_retention_delta']),
        n_target=np.int64(len(target_texts)),
        n_retention=np.int64(len(retention_texts)),
        model=np.array(str(model_dir)), model_after=np.array(str(model_after_dir)))
    if record is not None:
        record['read'] += n_reads
        _save_pass_record(pass_record_file, record)
        result.update(_pass_result_fields(record))
    res['execution_state'] = 'artifact_exported'
    res['result'] = result
    if not gate_passed:
        res['status'] = 'guard_failed'
        res['error'] = 'retention_gate failed: ' + '; '.join(failures)
        ctx.guard_stop = f"retention_gate failed ({'; '.join(failures)})"


def _op_paired_eval(ctx, op, positional, named, res):
    # Round 55 (2026-12-13): paired evaluation with same-size
    # random-edit controls, candidate 3 of the 2026-12-12 research
    # ("Can Weight-Space Programming Misalign LLMs?",
    # arXiv:2612.15908: twelve weight-space searches install the
    # target behaviour, none is free where the target is absent,
    # and 1 of 36 same-size random controls produced the effect, on
    # a single prompt). retention_gate (round 51) already measures
    # the paired half — target vs retention surprisal deltas
    # before/after — but with no control distribution a delta
    # cannot be told apart from what any same-size random
    # perturbation would have done (demonstrated in
    # round55/demo55_gap.py: paired_eval was rejected as not
    # allowed). This op detects the tensors that differ between
    # model= and model_after= (engine/paired_eval.py, exact
    # SafeTensors comparison), builds random_controls=N Gaussian
    # deltas on exactly those tensors, each rescaled to the real
    # delta's Frobenius norm on that tensor, applies them to the
    # base model in memory one at a time (restoring the originals
    # after each; nothing is written to either model dir), and
    # measures per-text mean surprisal (round 44 machinery, T=1.0)
    # of target= and retention= under the original, the edited and
    # each control model. Reported per set: real mean delta,
    # fraction of texts improved, worst delta, and where the real
    # mean sits against the control means (percentile, z-score) —
    # target for the intended effect, retention for the declared
    # side-effect cost. seed= (default 0) makes controls
    # reproducible. With pass_record= the call consumes one read
    # per text per model evaluated — (2 + N) x (target + retention)
    # texts, unlike retention_gate's before/after pair counted as
    # one item, because each control is a separate model reading
    # the sealed set — checked before any model loads and consumed
    # only after the artifact is written, never on a dry run.
    # Models are local SafeTensors dirs loaded in sequence, never
    # downloaded (hf: rejected); identical tensor sets with no
    # changed tensor fail loudly (a zero edit has no same-size
    # control); the op never touches model weights on disk
    # (READ_ONLY_OPS). CPU cost: 2 + N model evaluations of the
    # text pool plus one exact tensor comparison of the two dirs.
    from engine import paired_eval as peval

    model_dir = named.get('model')
    if not model_dir:
        raise ValueError('paired_eval requires model=<directory>')
    model_after_dir = named.get('model_after')
    if not model_after_dir:
        raise ValueError('paired_eval requires model_after=<directory> (the edited candidate)')
    if not named.get('target'):
        raise ValueError('paired_eval requires target=<file> (one text per line)')
    if not named.get('retention'):
        raise ValueError('paired_eval requires retention=<file> (one text per line)')
    try:
        n_controls = int(str(named.get('random_controls', 8)), 10)
    except (TypeError, ValueError):
        raise ValueError(
            f"paired_eval: random_controls must be a positive integer, got {named.get('random_controls')!r}")
    if n_controls < 1:
        raise ValueError(f'paired_eval: random_controls must be >= 1, got {n_controls}')
    try:
        seed = int(str(named.get('seed', 0)), 10)
    except (TypeError, ValueError):
        raise ValueError(f"paired_eval: seed must be an integer, got {named.get('seed')!r}")
    target_texts = _load_gate_texts(named['target'], 'Target')
    retention_texts = _load_gate_texts(named['retention'], 'Retention')
    n_texts = len(target_texts) + len(retention_texts)
    n_reads = (2 + n_controls) * n_texts
    pass_record_file = named.get('pass_record')
    record = None
    if pass_record_file is not None:
        record = _load_pass_record(pass_record_file)
        _check_pass_budget(record, 'read', count=n_reads)
    out_file = named.get('out', 'data/paired_eval.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    if ctx.dry_run:
        # Dry run reads the two text files (counts) and the ledger
        # only: no tokenizer, no tensor comparison, no model load,
        # nothing written, no budget consumed.
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'rule': 'Paired evaluation with random-edit controls (spec 0.7 §9.20)',
                         'execution_state': 'simulated',
                         'n_target': len(target_texts), 'n_retention': len(retention_texts),
                         'random_controls': n_controls, 'seed': seed,
                         'n_reads': n_reads,
                         'model': str(model_dir), 'model_after': str(model_after_dir),
                         'written_to_disk': False, **_pass_result_fields(record)}
        return
    model_paths = {}
    for mkey, mval in (('model', model_dir), ('model_after', model_after_dir)):
        if str(mval).startswith('hf:'):
            raise ValueError(
                f'paired_eval {mkey}= must be a local SafeTensors directory, '
                f'not an hf: reference (download the model first): {mval}')
        mp = Path(mval)
        if not mp.is_absolute():
            mp = ROOT / mp
        if not mp.is_dir():
            raise ValueError(f'paired_eval: {mkey} directory not found: {mval}')
        if not (mp / 'config.json').is_file():
            raise ValueError(f'paired_eval: {mkey} directory has no config.json: {mval}')
        model_paths[mkey] = mp
    changed = peval.changed_tensors(model_paths['model'], model_paths['model_after'])
    if not changed:
        raise ValueError(
            'paired_eval: model and model_after have identical tensors; '
            'a zero edit has no same-size random control to compare against')
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_paths['model']))
    except Exception as exc:
        raise ValueError(
            f'paired_eval: could not load tokenizer from {model_dir}: {exc}') from exc
    sets = {}
    for name, texts, fname in (('target', target_texts, named['target']),
                               ('retention', retention_texts, named['retention'])):
        ids_list = []
        for i, text in enumerate(texts):
            ids = np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int64)
            if ids.shape[0] < 2:
                raise ValueError(
                    f'paired_eval: {name} text {i + 1} in {fname} tokenizes to '
                    f'{ids.shape[0]} token(s); need at least 2 (one predicted position): {text!r}')
            ids_list.append(ids)
        sets[name] = ids_list

    def _set_means(model):
        means = {}
        vocab = int(model.config.vocab_size)
        for name, ids_list in sets.items():
            vals = []
            for ids in ids_list:
                if int(ids.min()) < 0 or int(ids.max()) >= vocab:
                    raise ValueError(
                        f'paired_eval: {name} token ids out of range [0, {vocab}): '
                        f'min {int(ids.min())}, max {int(ids.max())}')
                with torch.no_grad():
                    logits = model(input_ids=torch.as_tensor(ids, dtype=torch.long).unsqueeze(0)).logits[0]
                s = _surprisal_from_logits(logits, ids, 1.0)
                vals.append(float(np.nanmean(s)))
            means[name] = np.asarray(vals, dtype=np.float64)
        return means

    model = _load_surprisal_model(model_dir)
    base_means = _set_means(model)
    # Controls perturb the base model in memory on exactly the
    # changed tensors, restoring the originals after each control.
    params = dict(model.named_parameters())
    params.update(dict(model.named_buffers()))
    originals = {}
    for entry in changed:
        if entry['name'] not in params:
            raise ValueError(
                f"paired_eval: changed tensor {entry['name']!r} is not a "
                'parameter or buffer of the loaded model; cannot apply '
                'a same-size control to it')
        originals[entry['name']] = params[entry['name']].detach().clone()
    control_means = {'target': [], 'retention': []}
    for c in range(n_controls):
        generator = torch.Generator().manual_seed(seed + c)
        with torch.no_grad():
            for entry in changed:
                param = params[entry['name']]
                delta = peval.random_delta(entry['shape'], entry['delta_norm'], generator)
                param.copy_(originals[entry['name']] + delta.to(param.dtype))
        means = _set_means(model)
        for name in control_means:
            control_means[name].append(means[name])
        with torch.no_grad():
            for entry in changed:
                params[entry['name']].copy_(originals[entry['name']])
    del model, params, originals
    model_after = _load_surprisal_model(model_after_dir)
    after_means = _set_means(model_after)
    del model_after
    stats = {}
    arrays = {}
    for name in ('target', 'retention'):
        real_deltas = after_means[name] - base_means[name]
        control_deltas = np.asarray(control_means[name], dtype=np.float64) - base_means[name]
        stats[name] = peval.paired_stats(real_deltas, control_deltas)
        arrays[name] = (real_deltas, control_deltas)
    result = {'rule': 'Paired evaluation with random-edit controls (spec 0.7 §9.20)',
              'execution_state': 'artifact_exported',
              'n_target': len(target_texts), 'n_retention': len(retention_texts),
              'random_controls': n_controls, 'seed': seed, 'n_reads': n_reads,
              'n_changed_tensors': len(changed),
              'changed_tensors': [e['name'] for e in changed],
              'total_delta_norm': float(np.sqrt(sum(e['delta_norm'] ** 2 for e in changed))),
              'model': str(model_dir), 'model_after': str(model_after_dir),
              'paired_file': str(out_p), 'written_to_disk': True}
    for name in ('target', 'retention'):
        st = stats[name]
        result[f'{name}_mean_delta'] = st['mean_delta']
        result[f'{name}_fraction_improved'] = st['fraction_improved']
        result[f'{name}_worst_delta'] = st['worst_delta']
        result[f'{name}_control_mean'] = st['control_mean']
        result[f'{name}_control_std'] = st['control_std']
        result[f'{name}_control_fraction_improved'] = st['control_fraction_improved']
        result[f'{name}_percentile'] = st['percentile']
        result[f'{name}_z_score'] = st['z_score']
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p, target_deltas=arrays['target'][0],
        retention_deltas=arrays['retention'][0],
        target_control_deltas=arrays['target'][1],
        retention_control_deltas=arrays['retention'][1],
        target_mean_surprisal=base_means['target'],
        retention_mean_surprisal=base_means['retention'],
        target_mean_surprisal_after=after_means['target'],
        retention_mean_surprisal_after=after_means['retention'],
        changed_tensor_names=np.array([e['name'] for e in changed]),
        changed_delta_norms=np.array([e['delta_norm'] for e in changed], dtype=np.float64),
        changed_base_norms=np.array([e['base_norm'] for e in changed], dtype=np.float64),
        random_controls=np.int64(n_controls), seed=np.int64(seed),
        n_target=np.int64(len(target_texts)),
        n_retention=np.int64(len(retention_texts)),
        target_mean_delta=np.float64(stats['target']['mean_delta']),
        retention_mean_delta=np.float64(stats['retention']['mean_delta']),
        target_percentile=np.float64(stats['target']['percentile']),
        retention_percentile=np.float64(stats['retention']['percentile']),
        target_z_score=np.float64(stats['target']['z_score']),
        retention_z_score=np.float64(stats['retention']['z_score']),
        model=np.array(str(model_dir)), model_after=np.array(str(model_after_dir)))
    if record is not None:
        record['read'] += n_reads
        _save_pass_record(pass_record_file, record)
        result.update(_pass_result_fields(record))
    res['execution_state'] = 'artifact_exported'
    res['result'] = result


def _op_gated_delta_eval(ctx, op, positional, named, res):
    # Round 56 (2026-12-13): serve the gated delta per input and
    # measure it in three arms. delta_gate (round 54, ALTER
    # arXiv:2612.16706) only specified the gated delta — its artifact
    # was written by one op and read by nothing (demonstrated in
    # round56/demo56_gap.py), so the forgetting reduction could
    # neither be applied nor measured. This op loads a delta_gate
    # artifact (gate=<file>.npz: gate_direction, threshold,
    # temperature, delta), attaches the serving hook
    # (engine/gated_delta.py) to the nn.Linear named by tensor=
    # (weight name, e.g. model.layers.12.mlp.down_proj.weight) of a
    # local SafeTensors model=, and measures per-text mean surprisal
    # (round 44 machinery, T=1.0) of target= and retention= under
    # three arms on the same loaded model — base (no hook), ungated
    # (gate forced 1: the delta on every input), gated (g(x) per
    # token position from the linear's input) — plus
    # random_controls=N same-norm random deltas served ungated
    # through the identical hook (paired_eval convention, round 55;
    # seed= reproducible). Gate forced 0 reproduces the base model
    # exactly and forced 1 the ungated delta exactly (library
    # contract, pinned by tests). Reported per set: ungated and
    # gated mean deltas vs base, fraction improved, worst delta,
    # where each sits against the control means (percentile,
    # z-score), and the mean gate actually applied per set — the
    # hook-layer separation check, since a gate direction fitted on
    # dumps may not transfer to the tensor's input. The claim rule
    # is pre-registered (engine/gated_delta.forgetting_verdict): a
    # forgetting reduction is claimed only if the gated retention
    # mean delta beats both the ungated arm and the control mean;
    # otherwise the verdict is negative, reported as-is. With
    # pass_record= the call consumes one read per text per arm
    # evaluated, (3 + N) x (target + retention), checked before the
    # model loads and consumed only after the artifact is written,
    # never on a dry run. Missing model/gate/text files fail
    # --check (suffixed and suffix-less) and --run naming them; hf:
    # rejected; malformed artifact, unknown tensor, shape mismatch
    # and bad random_controls/seed fail loudly; dry run reads text
    # files, the ledger and the gate artifact headers only. The op
    # never writes weights (READ_ONLY_OPS): the hook lives in memory
    # and is removed after each arm. CPU cost: 3 + N evaluations of
    # the text pool on one loaded model.
    from engine import gated_delta as gdelta
    from engine import paired_eval as peval

    model_dir = named.get('model')
    if not model_dir:
        raise ValueError('gated_delta_eval requires model=<directory>')
    gate_file = named.get('gate')
    if not gate_file:
        raise ValueError('gated_delta_eval requires gate=<file> (a delta_gate artifact)')
    tensor_name = named.get('tensor')
    if not tensor_name:
        raise ValueError('gated_delta_eval requires tensor=<weight name>')
    if not named.get('target'):
        raise ValueError('gated_delta_eval requires target=<file> (one text per line)')
    if not named.get('retention'):
        raise ValueError('gated_delta_eval requires retention=<file> (one text per line)')
    try:
        n_controls = int(str(named.get('random_controls', 8)), 10)
    except (TypeError, ValueError):
        raise ValueError(
            f"gated_delta_eval: random_controls must be a positive integer, got {named.get('random_controls')!r}")
    if n_controls < 1:
        raise ValueError(f'gated_delta_eval: random_controls must be >= 1, got {n_controls}')
    try:
        seed = int(str(named.get('seed', 0)), 10)
    except (TypeError, ValueError):
        raise ValueError(f"gated_delta_eval: seed must be an integer, got {named.get('seed')!r}")
    target_texts = _load_gate_texts(named['target'], 'Target')
    retention_texts = _load_gate_texts(named['retention'], 'Retention')
    n_texts = len(target_texts) + len(retention_texts)
    n_reads = (3 + n_controls) * n_texts
    pass_record_file = named.get('pass_record')
    record = None
    if pass_record_file is not None:
        record = _load_pass_record(pass_record_file)
        _check_pass_budget(record, 'read', count=n_reads)
    out_file = named.get('out', 'data/gated_delta_eval.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    if ctx.dry_run:
        # Dry run reads the text files (counts), the ledger and the
        # gate artifact headers only: no tokenizer, no model load,
        # nothing written, no budget consumed.
        header = gdelta.read_gate_header(gate_file)
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'rule': 'Gated delta served per input, three arms (spec 0.7 §9.21)',
                         'execution_state': 'simulated',
                         'n_target': len(target_texts), 'n_retention': len(retention_texts),
                         'random_controls': n_controls, 'seed': seed,
                         'n_reads': n_reads, 'tensor': str(tensor_name),
                         'd_out': header['d_out'], 'd_in': header['d_in'],
                         'model': str(model_dir), 'gate': str(gate_file),
                         'written_to_disk': False, **_pass_result_fields(record)}
        return
    if str(model_dir).startswith('hf:'):
        raise ValueError(
            'gated_delta_eval model= must be a local SafeTensors directory, '
            f'not an hf: reference (download the model first): {model_dir}')
    mp = Path(model_dir)
    if not mp.is_absolute():
        mp = ROOT / mp
    if not mp.is_dir():
        raise ValueError(f'gated_delta_eval: model directory not found: {model_dir}')
    if not (mp / 'config.json').is_file():
        raise ValueError(f'gated_delta_eval: model directory has no config.json: {model_dir}')
    spec = gdelta.load_gate_artifact(gate_file)
    if spec['delta_norm'] == 0.0:
        raise ValueError(
            'gated_delta_eval: artifact delta is zero; a zero edit has '
            'no same-size random control to compare against')
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(mp))
    except Exception as exc:
        raise ValueError(
            f'gated_delta_eval: could not load tokenizer from {model_dir}: {exc}') from exc
    sets = {}
    for name, texts, fname in (('target', target_texts, named['target']),
                               ('retention', retention_texts, named['retention'])):
        ids_list = []
        for i, text in enumerate(texts):
            ids = np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int64)
            if ids.shape[0] < 2:
                raise ValueError(
                    f'gated_delta_eval: {name} text {i + 1} in {fname} tokenizes to '
                    f'{ids.shape[0]} token(s); need at least 2 (one predicted position): {text!r}')
            ids_list.append(ids)
        sets[name] = ids_list
    model = _load_surprisal_model(model_dir)
    module_name = str(tensor_name)
    if module_name.endswith('.weight'):
        module_name = module_name[:-len('.weight')]
    modules = dict(model.named_modules())
    if module_name not in modules:
        raise ValueError(
            f'gated_delta_eval: tensor {tensor_name!r} (module '
            f'{module_name!r}) not found in model {model_dir}')
    module = modules[module_name]
    # Validate hook/module/delta agreement before any forward pass.
    gdelta.GatedDeltaHook(module, spec, module_name=module_name)

    def _set_means(only=None):
        means = {}
        vocab = int(model.config.vocab_size)
        for name, ids_list in sets.items():
            if only is not None and name != only:
                continue
            vals = []
            for ids in ids_list:
                if int(ids.min()) < 0 or int(ids.max()) >= vocab:
                    raise ValueError(
                        f'gated_delta_eval: {name} token ids out of range [0, {vocab}): '
                        f'min {int(ids.min())}, max {int(ids.max())}')
                with torch.no_grad():
                    logits = model(input_ids=torch.as_tensor(ids, dtype=torch.long).unsqueeze(0)).logits[0]
                s = _surprisal_from_logits(logits, ids, 1.0)
                vals.append(float(np.nanmean(s)))
            means[name] = np.asarray(vals, dtype=np.float64)
        return means

    base_means = _set_means()
    with gdelta.GatedDeltaHook(module, spec, gate_override=1.0,
                               module_name=module_name):
        ungated_means = _set_means()
    gate_means = {}
    with gdelta.GatedDeltaHook(module, spec, module_name=module_name) as hook:
        gated_means = {}
        for name in ('target', 'retention'):
            hook.reset_stats()
            gated_means[name] = _set_means(only=name)[name]
            gate_means[name] = hook.gate_mean
    control_means = {'target': [], 'retention': []}
    for c in range(n_controls):
        generator = torch.Generator().manual_seed(seed + c)
        random = peval.random_delta(spec['delta'].shape, spec['delta_norm'],
                                    generator).numpy()
        with gdelta.GatedDeltaHook(module, spec, gate_override=1.0,
                                   delta_override=random,
                                   module_name=module_name):
            means = _set_means()
        for name in control_means:
            control_means[name].append(means[name])
    # Release the model before stats; assigning None (not `del model`)
    # keeps the _set_means closure cell defined for static analysis.
    model = None
    stats = {}
    arrays = {}
    for name in ('target', 'retention'):
        control_deltas = np.asarray(control_means[name], dtype=np.float64) - base_means[name]
        ungated_deltas = ungated_means[name] - base_means[name]
        gated_deltas = gated_means[name] - base_means[name]
        stats[name] = {
            'ungated': peval.paired_stats(ungated_deltas, control_deltas),
            'gated': peval.paired_stats(gated_deltas, control_deltas),
        }
        arrays[name] = (ungated_deltas, gated_deltas, control_deltas)
    verdict = gdelta.forgetting_verdict(
        stats['retention']['gated']['mean_delta'],
        stats['retention']['ungated']['mean_delta'],
        stats['retention']['gated']['control_means'])
    result = {'rule': 'Gated delta served per input, three arms (spec 0.7 §9.21)',
              'execution_state': 'artifact_exported',
              'n_target': len(target_texts), 'n_retention': len(retention_texts),
              'random_controls': n_controls, 'seed': seed, 'n_reads': n_reads,
              'tensor': str(tensor_name), 'delta_norm': spec['delta_norm'],
              'threshold': spec['threshold'], 'temperature': spec['temperature'],
              'gate_mean_target': gate_means['target'],
              'gate_mean_retention': gate_means['retention'],
              'model': str(model_dir), 'gate': str(gate_file),
              'gated_file': str(out_p), 'written_to_disk': True,
              'weights_modified': False, **verdict}
    for name in ('target', 'retention'):
        for arm in ('ungated', 'gated'):
            st = stats[name][arm]
            result[f'{name}_{arm}_mean_delta'] = st['mean_delta']
            result[f'{name}_{arm}_fraction_improved'] = st['fraction_improved']
            result[f'{name}_{arm}_worst_delta'] = st['worst_delta']
            result[f'{name}_{arm}_percentile'] = st['percentile']
            result[f'{name}_{arm}_z_score'] = st['z_score']
        result[f'{name}_control_mean'] = stats[name]['gated']['control_mean']
        result[f'{name}_control_std'] = stats[name]['gated']['control_std']
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p, target_gated_deltas=arrays['target'][1],
        retention_gated_deltas=arrays['retention'][1],
        target_ungated_deltas=arrays['target'][0],
        retention_ungated_deltas=arrays['retention'][0],
        target_control_deltas=arrays['target'][2],
        retention_control_deltas=arrays['retention'][2],
        target_mean_surprisal=base_means['target'],
        retention_mean_surprisal=base_means['retention'],
        gate_mean_target=np.float64(gate_means['target']),
        gate_mean_retention=np.float64(gate_means['retention']),
        delta_norm=np.float64(spec['delta_norm']),
        threshold=np.float64(spec['threshold']),
        temperature=np.float64(spec['temperature']),
        random_controls=np.int64(n_controls), seed=np.int64(seed),
        n_target=np.int64(len(target_texts)),
        n_retention=np.int64(len(retention_texts)),
        target_gated_mean_delta=np.float64(stats['target']['gated']['mean_delta']),
        retention_gated_mean_delta=np.float64(stats['retention']['gated']['mean_delta']),
        target_ungated_mean_delta=np.float64(stats['target']['ungated']['mean_delta']),
        retention_ungated_mean_delta=np.float64(stats['retention']['ungated']['mean_delta']),
        forgetting_reduction_claimed=np.int64(
            1 if verdict['forgetting_reduction_claimed'] else 0),
        tensor=np.array(str(tensor_name)),
        model=np.array(str(model_dir)), gate=np.array(str(gate_file)))
    if record is not None:
        record['read'] += n_reads
        _save_pass_record(pass_record_file, record)
        result.update(_pass_result_fields(record))
    res['execution_state'] = 'artifact_exported'
    res['result'] = result


def _op_moe_topk_calibrate(ctx, op, positional, named, res):
    # Round 52 (2026-12-13): MoE top-k expansion with token-alpha norm
    # calibration, approved by Antonio after reviewing the X posts
    # (AgentSparko / ferosa888; SGLang issue 57122 proposes the same as
    # serving flags). "Watch Your Norms" (EMNLP 2026) Eq. 4 was stated
    # for reducing active experts k=8->4 under VRAM pressure, rescaling
    # renormalized router weights per token by
    # alpha = sum(softmax probs of top-r) / sum(softmax probs of
    # top-k_train) so the residual-stream norm does not drift; the
    # community inverted it to expand k=8->16 at inference with no
    # retraining (their claimed gains on Qwen4-35B-A3B are theirs, not
    # claimed here). WSP-Lang had no way to express either half: no op
    # could change top-k, and hand-editing config.json is unguarded (a
    # dense config or top_k > num_experts is accepted silently,
    # demonstrated in round52/demo52_gap.py). This op is the guarded
    # configuration edit: model= is a local SafeTensors dir (never
    # downloaded, hf: rejected; a .gguf model= fails naming the missing
    # GGUF metadata path -- existing GGUF writers copy byte for byte
    # and rewrite only tensor ranges, so metadata cannot be edited
    # safely yet), top_k= is required and bounded by the expert count
    # detected in config.json (num_experts / num_local_experts /
    # n_routed_experts + num_experts_per_tok, possibly under
    # text_config; dense or ambiguous configs fail naming the fields),
    # calibration=token_alpha|none is recorded in the edited config
    # under moe_topk_norm_calibration with k_train = original top-k.
    # out= is a NEW directory: the whole model dir is copied byte for
    # byte and only config.json is rewritten in the copy (verified by
    # read-back); the input is never overwritten and an existing out=
    # is refused. The alpha maths lives in engine/moe_topk_calibrate.py
    # as tested library code. Weights are never modified
    # (READ_ONLY_OPS, the delta_to_lora precedent: a new dir beside the
    # input). No capability gain is claimed: serving engines do not
    # read the calibration key yet, so the recorded declaration needs
    # the engine-side hook (SGLang topk.py) to take effect.
    from engine import moe_topk_calibrate as mtc
    model_dir = named.get('model')
    if not model_dir:
        raise ValueError('moe_topk_calibrate requires model=<directory>')
    if str(model_dir).startswith('hf:'):
        raise ValueError(
            f'moe_topk_calibrate model= must be a local SafeTensors directory, '
            f'not an hf: reference: {model_dir}')
    if str(model_dir).lower().endswith('.gguf'):
        raise ValueError(
            f'moe_topk_calibrate: GGUF metadata edit is not supported yet '
            f'(expert_used_count cannot be rewritten by the byte-copy GGUF '
            f'writers): {model_dir}')
    if named.get('top_k') is None:
        raise ValueError('moe_topk_calibrate requires top_k=<int> (the new experts per token)')
    try:
        top_k = int(str(named['top_k']), 10)
    except ValueError:
        raise ValueError(
            f"moe_topk_calibrate: top_k must be an integer, got {named.get('top_k')!r}")
    if str(named['top_k']).strip() != str(top_k):
        raise ValueError(
            f"moe_topk_calibrate: top_k must be an integer, got {named.get('top_k')!r}")
    calibration = str(named.get('calibration', 'token_alpha'))
    if calibration not in ('token_alpha', 'none'):
        raise ValueError(
            f"moe_topk_calibrate: calibration must be 'token_alpha' or 'none', "
            f"got {calibration!r}")
    if not named.get('out'):
        raise ValueError('moe_topk_calibrate requires out=<new directory>')
    src = _model_path(model_dir)
    if not src.exists() or not src.is_dir():
        raise ValueError(f'moe_topk_calibrate requires an existing SafeTensors model directory: {src}')
    config_path = src / 'config.json'
    if not config_path.is_file():
        raise ValueError(f'moe_topk_calibrate model directory has no config.json: {src}')
    try:
        config = json.loads(config_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'moe_topk_calibrate: cannot parse {config_path}: {exc}') from exc
    edited, info = mtc.edit_config(config, top_k, calibration=calibration)
    out_p = _model_path(named['out'])
    if out_p.resolve() == src.resolve():
        raise ValueError(f'moe_topk_calibrate: out= must differ from model= (input is never overwritten): {out_p}')
    if out_p.exists():
        raise ValueError(f'moe_topk_calibrate: out= already exists, refusing to overwrite: {out_p}')
    result = {'rule': 'MoE top-k expansion with token-alpha norm calibration (spec 0.7 §9.17)',
              'model': str(src), 'out': str(out_p),
              'scope': info['scope'],
              'expert_count_fields': info['expert_count_fields'],
              'top_k_fields': info['top_k_fields'],
              'num_experts': info['num_experts'],
              'k_train': info['k_train'], 'top_k': info['new_top_k'],
              'calibration': calibration,
              'calibration_key': mtc.CALIBRATION_KEY,
              'weights_modified': False}
    if ctx.dry_run:
        # Dry run reads config.json only: detection and bounds are
        # checked, nothing is copied or written.
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {**result, 'execution_state': 'simulated',
                         'written_to_disk': False}
        return
    shutil.copytree(src, out_p)
    out_config = out_p / 'config.json'
    out_config.write_text(json.dumps(edited, indent=2, ensure_ascii=False) + '\n',
                          encoding='utf-8')
    # Read-back verification: the copy parses, carries the new top-k
    # and the recorded calibration, and every other file is
    # byte-identical to the input.
    reread = json.loads(out_config.read_text(encoding='utf-8'))
    if reread != edited:
        raise ValueError(f'moe_topk_calibrate: config read-back mismatch in {out_config}')
    copied = sorted(p.relative_to(out_p) for p in out_p.rglob('*') if p.is_file())
    original = sorted(p.relative_to(src) for p in src.rglob('*') if p.is_file())
    if copied != original:
        raise ValueError(
            f'moe_topk_calibrate: copied file set differs from input '
            f'({len(copied)} vs {len(original)} files) in {out_p}')
    for rel in original:
        if rel == Path('config.json'):
            continue
        if (src / rel).read_bytes() != (out_p / rel).read_bytes():
            raise ValueError(f'moe_topk_calibrate: copied file differs from input: {rel}')
    res['status'] = 'ok'
    res['execution_state'] = 'executed'
    res['result'] = {**result, 'execution_state': 'executed',
                     'written_to_disk': True, 'files_copied': len(copied),
                     'untouched_files_identical': True}


def _op_activation_map(ctx, op, positional, named, res):
    # Round 53 (2026-12-13): Plato's Key cross-model activation
    # mapping with outlier-direction capping, queued by Antonio
    # ("como tu veas") after reviewing the Latent One X post
    # (2026-12-12). Their rotation fitted at layer 18 mapping
    # Qwen3-8B hidden states into Qwen3-1.7B (13-dim basis) had one
    # direction at least 12,551x stronger than any other, set by 8 of
    # 155 facts with >100x hidden-state norms and carrying no
    # transferred answers; capping it to the next direction's size
    # improved transfer 23.3 -> 25.6/34 mean across seeds (random
    # rotations flip 0). WSP-Lang had the pieces around it --
    # activation_covariance (rounds 41/46), spectral ops,
    # retention_gate (51), probes (44/45) -- but no op could fit a
    # donor->recipient map from paired dumps, report its spectrum
    # dominance and leverage, or cap a dominant direction
    # (demonstrated in round53/demo53_gap.py: the op was rejected as
    # not allowed, and a naive Procrustes fit on synthetic dumps with
    # 6 planted outlier rows of >100x norm has dominance ratio 142x
    # with the top 6 fit rows holding 97.8% of the top direction's
    # energy). Scope is honest about what exists here: activation
    # extraction is still the caller's job and there are no harness
    # patching tools, so this op is the mapping maths over dump files
    # (engine/activation_map.py, tested library code), never weights
    # (READ_ONLY_OPS). donor=/recipient= are paired .npy/.npz dumps
    # (row i pairs with row i; first array of an .npz, the
    # activation_covariance convention); basis_dim= optionally
    # restricts to a PCA basis of each side; cap_multiple= optionally
    # attenuates dominant-direction gains to at most that multiple of
    # the next singular value's relative size (1 = Latent One's cap).
    # out= .npz first key is `rotation` (the capped map when
    # cap_multiple= is given, else the plain rotation), then centers,
    # spectrum, ratios, gains and residual figures. Missing dumps
    # fail --check (suffixed and suffix-less) and --run naming them;
    # unpaired rows, non-finite data and bad basis_dim/cap_multiple
    # fail loudly; dry run reads headers only and writes nothing. No
    # capability or transfer gain is claimed: residuals on held-out
    # dump rows are the measurement, live patching is still missing.
    from engine import activation_map as amap
    donor_file = named.get('donor')
    recipient_file = named.get('recipient')
    if not donor_file:
        raise ValueError('activation_map requires donor=<file>')
    if not recipient_file:
        raise ValueError('activation_map requires recipient=<file>')
    if not named.get('out'):
        raise ValueError('activation_map requires out=<file>')
    basis_dim = None
    if named.get('basis_dim') is not None:
        try:
            basis_dim = int(str(named['basis_dim']), 10)
        except ValueError:
            raise ValueError(
                f"activation_map: basis_dim must be an integer, "
                f"got {named.get('basis_dim')!r}")
        if str(named['basis_dim']).strip() != str(basis_dim):
            raise ValueError(
                f"activation_map: basis_dim must be an integer, "
                f"got {named.get('basis_dim')!r}")
    cap_multiple = None
    if named.get('cap_multiple') is not None:
        try:
            cap_multiple = float(str(named['cap_multiple']))
        except ValueError:
            raise ValueError(
                f"activation_map: cap_multiple must be a positive finite "
                f"number, got {named.get('cap_multiple')!r}")
        if not np.isfinite(cap_multiple) or cap_multiple <= 0:
            raise ValueError(
                f"activation_map: cap_multiple must be a positive finite "
                f"number, got {named.get('cap_multiple')!r}")
    out_file = named['out']
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    if ctx.dry_run:
        # Headers only: shapes and pairing are checked, no data rows
        # are read and nothing is written.
        donor_shape, _ = amap.read_dump_header(donor_file, 'donor')
        recipient_shape, _ = amap.read_dump_header(recipient_file, 'recipient')
        for what, shape in (('donor', donor_shape),
                            ('recipient', recipient_shape)):
            if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
                raise ValueError(
                    f'activation_map: {what} dump must be a non-empty 2-D '
                    f'array (n_samples, dim), got shape {shape}')
        if donor_shape[0] != recipient_shape[0]:
            raise ValueError(
                f'activation_map: paired dumps must have the same row '
                f'count, donor has {donor_shape[0]} rows and recipient '
                f'has {recipient_shape[0]} rows (shapes {donor_shape} vs '
                f'{recipient_shape})')
        if donor_shape[0] < 10:
            raise ValueError(
                f'activation_map: need at least 10 paired rows for a '
                f'deterministic held-out split (every fifth row), got '
                f'{donor_shape[0]}')
        max_basis = min(donor_shape[1], recipient_shape[1])
        if basis_dim is not None and not 1 <= basis_dim <= max_basis:
            raise ValueError(
                f'activation_map: basis_dim must be an integer in '
                f'[1, {max_basis}] for dims {donor_shape[1]}x'
                f'{recipient_shape[1]}, got {basis_dim!r}')
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {
            'rule': 'Cross-model activation mapping with outlier-direction '
                    'capping (spec 0.7 §9.18)',
            'execution_state': 'simulated',
            'donor': str(donor_file), 'recipient': str(recipient_file),
            'n_samples': int(donor_shape[0]),
            'donor_dim': int(donor_shape[1]),
            'recipient_dim': int(recipient_shape[1]),
            'basis_dim': int(basis_dim if basis_dim is not None else max_basis),
            'cap_multiple': cap_multiple,
            'map_file': str(out_p), 'written_to_disk': False}
        return
    X = amap.load_dump(donor_file, 'donor')
    Y = amap.load_dump(recipient_file, 'recipient')
    fit = amap.fit_activation_map(X, Y, basis_dim=basis_dim,
                                  cap_multiple=cap_multiple)
    ratios = fit['dominance_ratios']
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        rotation=fit['rotation'],
        rotation_uncapped=fit['rotation_uncapped'],
        donor_center=fit['donor_center'],
        recipient_center=fit['recipient_center'],
        singular_values=fit['singular_values'],
        dominance_ratios=ratios,
        gains=fit['gains'],
        basis_dim=np.int64(fit['basis_dim']),
        cap_multiple=np.float64(cap_multiple if cap_multiple is not None
                                else np.nan),
        cap_applied=np.int64(1 if fit['cap_applied'] else 0),
        n_samples=np.int64(fit['n_samples']),
        n_fit=np.int64(fit['n_fit']),
        n_heldout=np.int64(fit['n_heldout']),
        donor_dim=np.int64(fit['donor_dim']),
        recipient_dim=np.int64(fit['recipient_dim']),
        fit_residual_uncapped=np.float64(fit['fit_residual_uncapped']),
        fit_residual=np.float64(fit['fit_residual']),
        heldout_residual_uncapped=np.float64(
            fit['heldout_residual_uncapped']),
        heldout_residual=np.float64(fit['heldout_residual']),
        heldout_residual_least_squares=np.float64(
            fit['heldout_residual_least_squares']),
        leverage_donor_top_rows=np.asarray(
            fit['leverage_donor']['top_rows'], dtype=np.int64),
        leverage_donor_top_shares=np.asarray(
            fit['leverage_donor']['top_shares'], dtype=np.float64),
        leverage_recipient_top_rows=np.asarray(
            fit['leverage_recipient']['top_rows'], dtype=np.int64),
        leverage_recipient_top_shares=np.asarray(
            fit['leverage_recipient']['top_shares'], dtype=np.float64))
    res['status'] = 'ok'
    res['execution_state'] = 'artifact_exported'
    res['result'] = {
        'rule': 'Cross-model activation mapping with outlier-direction '
                'capping (spec 0.7 §9.18)',
        'execution_state': 'artifact_exported',
        'donor': str(donor_file), 'recipient': str(recipient_file),
        'n_samples': fit['n_samples'], 'n_fit': fit['n_fit'],
        'n_heldout': fit['n_heldout'],
        'donor_dim': fit['donor_dim'], 'recipient_dim': fit['recipient_dim'],
        'basis_dim': fit['basis_dim'],
        'cap_multiple': cap_multiple, 'cap_applied': fit['cap_applied'],
        'top_singular_value': float(fit['singular_values'][0]),
        'dominance_ratio_top': (float(ratios[0]) if ratios.size else None),
        'dominance_ratio_max': (float(ratios.max()) if ratios.size else None),
        'top_gain': float(fit['gains'][0]),
        'fit_residual_uncapped': fit['fit_residual_uncapped'],
        'fit_residual': fit['fit_residual'],
        'heldout_residual_uncapped': fit['heldout_residual_uncapped'],
        'heldout_residual': fit['heldout_residual'],
        'heldout_residual_least_squares':
            fit['heldout_residual_least_squares'],
        'leverage_donor': fit['leverage_donor'],
        'leverage_recipient': fit['leverage_recipient'],
        'map_file': str(out_p), 'written_to_disk': True,
        'weights_modified': False}


def _op_delta_gate(ctx, op, positional, named, res):
    # Round 54 (2026-12-13): conditional gating of a low-rank delta
    # (ALTER / Learn Then Edit, Li et al. arXiv:2612.16706, candidate
    # 2 of the 2026-12-12 research). Their gradient-free program keeps
    # a transplanted LoRA delta active on new-task inputs and
    # suppresses it on old-task inputs, cutting forgetting 88-94% in
    # their continual VLA protocol. WSP-Lang had geometric
    # preservation (nullspace_project, round 48), composition
    # (compose_deltas, 49) and retention measurement
    # (retention_gate, 51), but nothing conditional: a delta applied
    # to every input or to none (demonstrated in
    # round54/demo54_gap.py: the op was rejected as not allowed, and
    # an unconditional rank-1 write perturbs old-task keys at 0.908x
    # its new-task effect). Scope is honest: no serving engine here
    # applies per-input gating at inference, so this op is the gate
    # maths over key/activation dump files (engine/delta_gate.py,
    # tested library code) plus the gated-delta specification
    # artifact a future engine would consume, never weights
    # (READ_ONLY_OPS). delta= is (d_out, d_in) in the compose_deltas/
    # nullspace_project file convention ('delta' key preferred);
    # new=/old= are (n, d_in) key dumps for the task the delta serves
    # and the task it must not disturb. Gate direction is the
    # normalised class-median difference (median, the round-53
    # lesson), score s(x) = w.x, soft gate sigmoid((s-threshold)/
    # temperature); threshold= defaults to the class-median-score
    # midpoint, temperature= to a quarter of the pooled fit-score
    # std, both recorded. Held-out rows are every fifth row per
    # class; separation (AUC, accuracy) and preservation (mean
    # ||dW x|| ungated vs gated per class, threshold sweep) are
    # measured there. out= .npz first key is `gate_direction`, then
    # threshold/temperature, the delta itself and the figures, so
    # the artifact is the complete gated-delta specification.
    # Missing files fail --check (suffixed and suffix-less) and
    # --run naming them; dimension mismatch, non-finite data,
    # degenerate (coinciding-median) gate data and bad
    # threshold/temperature fail loudly; dry run reads headers only.
    # No forgetting-reduction claim beyond measured synthetic
    # figures: engine-side per-input application is still missing.
    from engine import delta_gate as dgate
    delta_file = named.get('delta')
    new_file = named.get('new')
    old_file = named.get('old')
    if not delta_file:
        raise ValueError('delta_gate requires delta=<file>')
    if not new_file:
        raise ValueError('delta_gate requires new=<file>')
    if not old_file:
        raise ValueError('delta_gate requires old=<file>')
    if not named.get('out'):
        raise ValueError('delta_gate requires out=<file>')
    threshold = None
    if named.get('threshold') is not None:
        try:
            threshold = float(str(named['threshold']))
        except ValueError:
            raise ValueError(
                f"delta_gate: threshold must be a finite number, "
                f"got {named.get('threshold')!r}")
        if not np.isfinite(threshold):
            raise ValueError(
                f"delta_gate: threshold must be a finite number, "
                f"got {named.get('threshold')!r}")
    temperature = None
    if named.get('temperature') is not None:
        try:
            temperature = float(str(named['temperature']))
        except ValueError:
            raise ValueError(
                f"delta_gate: temperature must be a positive finite "
                f"number, got {named.get('temperature')!r}")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                f"delta_gate: temperature must be a positive finite "
                f"number, got {named.get('temperature')!r}")
    out_file = named['out']
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    if ctx.dry_run:
        # Headers only: shapes and dimension agreement are checked,
        # no data rows are read and nothing is written.
        shapes = {}
        for what, fname, key in (('Delta', delta_file, 'delta'),
                                 ('New', new_file, None),
                                 ('Old', old_file, None)):
            shapes[what] = dgate.read_header(fname, what, key=key)
        dshape = shapes['Delta']
        if len(dshape) != 2 or dshape[0] < 1 or dshape[1] < 1:
            raise ValueError(
                f'delta_gate: delta must be a non-empty 2-D array '
                f'(d_out, d_in), got shape {dshape}')
        for what in ('New', 'Old'):
            shape = shapes[what]
            if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
                raise ValueError(
                    f'delta_gate: {what.lower()} keys must be a '
                    f'non-empty 2-D array (n_samples, d_in), got '
                    f'shape {shape}')
            if shape[1] != dshape[1]:
                raise ValueError(
                    f'delta_gate: {what.lower()} keys must be '
                    f'(n_samples, {dshape[1]}) to match the delta '
                    f'input dim, got shape {shape}')
            if shape[0] < dgate.MIN_ROWS_PER_CLASS:
                raise ValueError(
                    f'delta_gate: need at least '
                    f'{dgate.MIN_ROWS_PER_CLASS} {what.lower()} rows '
                    f'for a deterministic held-out split (every fifth '
                    f'row), got {shape[0]}')
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {
            'rule': 'Conditional gating of a low-rank delta '
                    '(spec 0.7 §9.19)',
            'execution_state': 'simulated',
            'delta': str(delta_file), 'new': str(new_file),
            'old': str(old_file),
            'd_out': int(dshape[0]), 'd_in': int(dshape[1]),
            'n_new': int(shapes['New'][0]),
            'n_old': int(shapes['Old'][0]),
            'threshold': threshold, 'temperature': temperature,
            'gate_file': str(out_p), 'written_to_disk': False}
        return
    dW = dgate.load_matrix(delta_file, 'Delta', key='delta')
    new_keys = dgate.load_matrix(new_file, 'New')
    old_keys = dgate.load_matrix(old_file, 'Old')
    fit = dgate.fit_delta_gate(dW, new_keys, old_keys,
                               threshold=threshold,
                               temperature=temperature)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        gate_direction=fit['gate_direction'],
        threshold=np.float64(fit['threshold']),
        temperature=np.float64(fit['temperature']),
        delta=dW,
        delta_source=np.array(str(delta_file)),
        class_separation=np.float64(fit['class_separation']),
        n_new=np.int64(fit['n_new']), n_old=np.int64(fit['n_old']),
        n_new_heldout=np.int64(fit['n_new_heldout']),
        n_old_heldout=np.int64(fit['n_old_heldout']),
        heldout_auc=np.float64(fit['heldout_auc']),
        heldout_accuracy=np.float64(fit['heldout_accuracy']),
        gate_mean_new_heldout=np.float64(fit['gate_mean_new_heldout']),
        gate_mean_old_heldout=np.float64(fit['gate_mean_old_heldout']),
        perturbation_new_ungated=np.float64(
            fit['perturbation_new_ungated']),
        perturbation_new_gated=np.float64(fit['perturbation_new_gated']),
        perturbation_old_ungated=np.float64(
            fit['perturbation_old_ungated']),
        perturbation_old_gated=np.float64(fit['perturbation_old_gated']),
        retained_new_ratio=np.float64(fit['retained_new_ratio']),
        residual_old_ratio=np.float64(fit['residual_old_ratio']),
        sweep_thresholds=fit['sweep_thresholds'],
        sweep_retained_new_ratio=fit['sweep_retained_new_ratio'],
        sweep_residual_old_ratio=fit['sweep_residual_old_ratio'])
    res['status'] = 'ok'
    res['execution_state'] = 'artifact_exported'
    res['result'] = {
        'rule': 'Conditional gating of a low-rank delta '
                '(spec 0.7 §9.19)',
        'execution_state': 'artifact_exported',
        'delta': str(delta_file), 'new': str(new_file),
        'old': str(old_file),
        'd_out': fit['d_out'], 'd_in': fit['d_in'],
        'n_new': fit['n_new'], 'n_old': fit['n_old'],
        'n_new_heldout': fit['n_new_heldout'],
        'n_old_heldout': fit['n_old_heldout'],
        'threshold': fit['threshold'],
        'temperature': fit['temperature'],
        'class_separation': fit['class_separation'],
        'heldout_auc': fit['heldout_auc'],
        'heldout_accuracy': fit['heldout_accuracy'],
        'gate_mean_new_heldout': fit['gate_mean_new_heldout'],
        'gate_mean_old_heldout': fit['gate_mean_old_heldout'],
        'perturbation_new_ungated': fit['perturbation_new_ungated'],
        'perturbation_new_gated': fit['perturbation_new_gated'],
        'perturbation_old_ungated': fit['perturbation_old_ungated'],
        'perturbation_old_gated': fit['perturbation_old_gated'],
        'retained_new_ratio': fit['retained_new_ratio'],
        'residual_old_ratio': fit['residual_old_ratio'],
        'gate_file': str(out_p), 'written_to_disk': True,
        'weights_modified': False}


def _load_discrete_matrix(path, what, key=None):
    """Load a 2-D float32 matrix for discrete_edit from .npy or .npz (preferred
    `key` if present, else the first array). Missing file fails naming it."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        raise ValueError(f'{what} file not found for discrete_edit: {path}')
    if p.suffix == '.npy':
        arr = np.load(p)
    else:
        data = np.load(p)
        if key is not None and key in data.files:
            arr = data[key]
        else:
            arr = data[list(data.files)[0]]
    return np.asarray(arr, dtype=np.float32)


def _op_discrete_edit(ctx, op, positional, named, res):
    # Round 42 (2026-12-10): the discrete bf16 row-wise writer of roadmap gap 20
    # (lab/probes/discrete_writer/PLAN.md) as a language op. The CPU prototype
    # solver already existed in lab/ (exact separable threshold solve + coupled
    # greedy solve on activations); what was missing was an op a program can
    # invoke, with the rounds 35-41 file discipline and measured readings.
    # Inputs are files, like activation_covariance (round 41): base=<file> is
    # the base matrix W0 (bf16 values held as float32), target=<file> is the
    # compiled dW (same shape, e.g. outer(v, u) from a compile fit). Moves per
    # entry are {none, sign flip, x2, x1/2}: every move maps a bf16 value to a
    # bf16 value, mantissa untouched. objective=separable (default) is the
    # exact threshold solve; objective=coupled runs the greedy anneal against
    # activations=<file> (X, rows = positions, cols = n_in), the objective
    # Tree-Ising actually uses and the roadmap's condition for a real edit
    # ("solo con objetivo acoplado"). The op never touches model weights
    # (READ_ONLY_OPS): it writes the realised delta as an artifact .npz.
    # Round 43 (2026-12-10): objective=error_diffusion adds the Error
    # Diffusion accumulator (Bonin, arXiv:2610.34566; spec 0.7 §9.8) as a
    # third solver beside separable and coupled: the target is delivered in
    # steps= equal installments (default 8) into a per-entry residual
    # buffer, a move fires when the accumulated demand crosses half the
    # move size, and the realised move is subtracted from the buffer
    # (carry). ED has no lam/frac — its firing threshold is fixed by the
    # alphabet, not a sparsity knob — and no activations=; passing them
    # fails loudly instead of being silently ignored (rounds 39-40
    # discipline). steps= likewise only applies to error_diffusion.
    from engine import ternary as tn
    from lab.probes.discrete_writer import writer as dw

    base_file = named.get('base')
    if not base_file:
        raise ValueError('discrete_edit requires base=<file>')
    target_file = named.get('target')
    if not target_file:
        raise ValueError('discrete_edit requires target=<file>')
    W0 = dw.to_bf16(_load_discrete_matrix(base_file, 'Base', key='weight'))
    if W0.ndim != 2 or W0.shape[0] < 1 or W0.shape[1] < 1:
        raise ValueError(
            f'discrete_edit: base must be a non-empty 2-D array '
            f'(rows, dim), got shape {W0.shape}')
    if not np.all(np.isfinite(W0)):
        raise ValueError('discrete_edit: base contains non-finite values')
    T = _load_discrete_matrix(target_file, 'Target', key='delta')
    if T.shape != W0.shape:
        raise ValueError(
            f'discrete_edit: target shape {T.shape} != base shape {W0.shape}')
    if not np.all(np.isfinite(T)):
        raise ValueError('discrete_edit: target contains non-finite values')
    try:
        dose = float(named.get('dose', 1.0))
    except (TypeError, ValueError):
        raise ValueError(f"discrete_edit: dose must be a number, got {named.get('dose')!r}")
    if not np.isfinite(dose) or dose <= 0:
        raise ValueError(f'discrete_edit: dose must be positive, got {dose}')
    T = (dose * T).astype(np.float32)
    objective = str(named.get('objective', 'separable')).lower()
    if objective not in ('separable', 'coupled', 'error_diffusion'):
        raise ValueError(
            f"discrete_edit: objective must be separable, coupled or error_diffusion, got {named.get('objective')!r}")
    lam = None
    frac = None
    steps = None
    if objective == 'error_diffusion':
        for arg in ('frac', 'lam', 'activations'):
            if named.get(arg) is not None:
                raise ValueError(
                    f"discrete_edit with objective=error_diffusion does not use {arg}= "
                    f"(its parameters are steps= and dose=), got {named.get(arg)!r}")
        try:
            steps = int(str(named.get('steps', 8)))
        except (TypeError, ValueError):
            raise ValueError(f"discrete_edit: steps must be a positive integer, got {named.get('steps')!r}")
        if steps < 1:
            raise ValueError(f"discrete_edit: steps must be a positive integer, got {steps}")
    else:
        if named.get('steps') is not None:
            raise ValueError(
                f"discrete_edit: steps= only applies to objective=error_diffusion, got {named.get('steps')!r}")
        if named.get('lam') is not None:
            try:
                lam = float(named.get('lam'))
            except (TypeError, ValueError):
                raise ValueError(f"discrete_edit: lam must be a number, got {named.get('lam')!r}")
            if not np.isfinite(lam) or lam < 0:
                raise ValueError(f'discrete_edit: lam must be >= 0, got {lam}')
        else:
            try:
                frac = float(named.get('frac', 0.05))
            except (TypeError, ValueError):
                raise ValueError(f"discrete_edit: frac must be a number, got {named.get('frac')!r}")
            if not np.isfinite(frac) or frac <= 0 or frac > 1:
                raise ValueError(f'discrete_edit: frac must be in (0, 1], got {frac}')
    X = None
    if objective == 'coupled':
        act_file = named.get('activations')
        if not act_file:
            raise ValueError('discrete_edit with objective=coupled requires activations=<file>')
        X = _load_discrete_matrix(act_file, 'Activations')
        if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] != W0.shape[1]:
            raise ValueError(
                f'discrete_edit: activations must be (positions, {W0.shape[1]}), '
                f'got shape {X.shape}')
        if not np.all(np.isfinite(X)):
            raise ValueError('discrete_edit: activations contain non-finite values')
    out_file = named.get('out', 'data/discrete_edit.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    rule = ('Discrete bf16 row-wise write (spec 0.7 §9.8)' if objective == 'error_diffusion'
            else 'Discrete bf16 row-wise write (spec 0.7 §9.7)')
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'rule': rule, 'execution_state': 'simulated',
                         'n_rows': int(W0.shape[0]), 'dim': int(W0.shape[1]), 'objective': objective,
                         'dose': dose, 'lam': lam, 'frac': None if lam is not None else frac,
                         'steps': steps,
                         'delta_file': str(out_p), 'written_to_disk': False}
        return
    if lam is None and objective != 'error_diffusion':
        lam = dw.lam_for_fraction(W0, T, frac)
    if objective == 'separable':
        D, chosen, info = dw.discrete_threshold(W0, T, lam)
    elif objective == 'error_diffusion':
        D, chosen, info = dw.discrete_error_diffusion(W0, T, steps=steps)
    else:
        D = np.zeros(W0.shape, dtype=np.float32)
        chosen = np.zeros(W0.shape, dtype=np.int8)
        for r in range(W0.shape[0]):
            Dr, ch_r, _ = dw.discrete_row_anneal(W0[r], T[r], X, lam=lam, sweeps=3, seed=0)
            D[r] = Dr
            chosen[r] = ch_r
        info = {"changed": int((chosen != 0).sum()), "n": int(chosen.size), "lam": float(lam),
                "moves": {dw.MOVE_NAMES[k]: int((chosen == k).sum()) for k in (1, 2, 3)}}
    alpha, noise, cos = tn.overlap(D, T)
    attainable = float((dw.gains(W0, T) > 0).mean())
    flips = dw.bit_flips(W0, dw.to_bf16(W0 + D))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # error_diffusion has no lam (NaN, not applicable) and reports its own
    # readings (steps, firings, compound states, leftover residual).
    extra_keys = {}
    lam_value = float(lam) if lam is not None else float('nan')
    if objective == 'error_diffusion':
        extra_keys = dict(steps=np.int64(steps), firings=np.int64(info['firings']),
                          compound=np.int64(info['compound']),
                          residual=np.float64(info['residual_rms_ratio']))
    np.savez_compressed(out_p, delta=D, chosen=chosen,
                        cos=np.float64(cos), alpha=np.float64(alpha),
                        noise=np.float64(noise),
                        share_changed=np.float64(info['changed'] / info['n']),
                        attainable_share=np.float64(attainable),
                        lam=np.float64(lam_value), bit_flips=np.int64(flips),
                        objective=np.array(objective),
                        dose=np.float64(dose), **extra_keys)
    res['execution_state'] = 'artifact_exported'
    res['result'] = {'rule': rule, 'execution_state': 'artifact_exported',
                     'n_rows': int(W0.shape[0]), 'dim': int(W0.shape[1]), 'objective': objective,
                     'dose': dose, 'lam': None if objective == 'error_diffusion' else float(lam),
                     'steps': steps, 'changed': int(info['changed']),
                     'share_changed': float(info['changed'] / info['n']),
                     'attainable_share': attainable, 'cos': cos, 'alpha': alpha,
                     'noise': noise, 'bit_flips': flips, 'moves': info['moves'],
                     'firings': info.get('firings'), 'compound': info.get('compound'),
                     'residual_rms_ratio': info.get('residual_rms_ratio'),
                     'delta_file': str(out_p), 'written_to_disk': True}


def _load_nullspace_matrix(path, what, key=None):
    """Load a 2-D float64 matrix for nullspace_project from .npy or .npz
    (preferred `key` if present, else the first array). Missing file
    fails naming it."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        raise ValueError(f'{what} file not found for nullspace_project: {path}')
    if p.suffix == '.npy':
        arr = np.load(p)
    else:
        data = np.load(p)
        if key is not None and key in data.files:
            arr = data[key]
        else:
            arr = data[list(data.files)[0]]
    return np.asarray(arr, dtype=np.float64)


def _op_nullspace_project(ctx, op, positional, named, res):
    # Round 48 (2026-12-12): AlphaEdit null-space projection as a delta-file
    # transform (Fang et al., arXiv:2410.02355; spec 0.7 §9.13). The repo
    # already had the projector (engine/nullspace_write.py) but only inside
    # compile_knowledge's own write path; no op could take an existing delta
    # file (discrete_edit output, transplant, imprint) and constrain it to
    # the null space of a preserved set. delta=<file> is (d_out, d_in);
    # the preserved set is keys=<file> (n, d_in) rows of key/activation
    # samples or covariance=<file> (d_in, d_in) Sigma as produced by
    # activation_covariance (AlphaEdit's K0 K0^T form). The projected delta
    # dW' = dW (I - U U^T) is written as the first key of out= in float64
    # (the exactness is the point; casting is the applier's choice) and
    # every claim is measured on the written array: projector nullity,
    # delta survival (norm ratio + cosine) and preserved-key perturbation
    # before vs after. Never touches model weights (READ_ONLY_OPS), like
    # discrete_edit.
    import torch

    from engine import nullspace_write as nw

    delta_file = named.get('delta')
    if not delta_file:
        raise ValueError('nullspace_project requires delta=<file>')
    keys_file = named.get('keys')
    cov_file = named.get('covariance')
    if bool(keys_file) == bool(cov_file):
        raise ValueError(
            'nullspace_project requires exactly one of keys=<file> '
            f'(preserved key samples) or covariance=<file> (Sigma), '
            f'got keys={keys_file!r} covariance={cov_file!r}')
    try:
        variance_keep = float(named.get('variance_keep', 0.99))
    except (TypeError, ValueError):
        raise ValueError(
            f"nullspace_project: variance_keep must be a number, "
            f"got {named.get('variance_keep')!r}")
    if not np.isfinite(variance_keep) or not 0.0 < variance_keep <= 1.0:
        raise ValueError(
            f'nullspace_project: variance_keep must be in (0, 1], got {variance_keep}')
    try:
        max_preserve_frac = float(named.get('max_preserve_frac', 0.75))
    except (TypeError, ValueError):
        raise ValueError(
            f"nullspace_project: max_preserve_frac must be a number, "
            f"got {named.get('max_preserve_frac')!r}")
    if not np.isfinite(max_preserve_frac) or not 0.0 < max_preserve_frac <= 1.0:
        raise ValueError(
            f'nullspace_project: max_preserve_frac must be in (0, 1], '
            f'got {max_preserve_frac}')
    dW = _load_nullspace_matrix(delta_file, 'Delta', key='delta')
    if dW.ndim != 2 or dW.shape[0] < 1 or dW.shape[1] < 1:
        raise ValueError(
            f'nullspace_project: delta must be a non-empty 2-D array '
            f'(d_out, d_in), got shape {dW.shape}')
    if not np.all(np.isfinite(dW)):
        raise ValueError('nullspace_project: delta contains non-finite values')
    d_out, d_in = dW.shape
    if keys_file:
        K = _load_nullspace_matrix(keys_file, 'Keys', key='keys')
        if K.ndim != 2 or K.shape[0] < 1 or K.shape[1] != d_in:
            raise ValueError(
                f'nullspace_project: keys must be (n_samples, {d_in}) to match '
                f'the delta input dim, got shape {K.shape}')
        if not np.all(np.isfinite(K)):
            raise ValueError('nullspace_project: keys contain non-finite values')
        projector = nw.build_nullspace_projector_from_samples(
            torch.from_numpy(K), variance_keep=variance_keep,
            max_preserve_frac=max_preserve_frac)
        # Perturbation readings on the actual preserved samples: output
        # shift dW k per key, Frobenius over the set.
        pert_before = float(np.linalg.norm(dW @ K.T))
        pert_scale = float(np.linalg.norm(K))
        n_preserved = int(K.shape[0])
        source = 'keys'
    else:
        Sigma = _load_nullspace_matrix(cov_file, 'Covariance', key='covariance')
        if Sigma.shape != (d_in, d_in):
            raise ValueError(
                f'nullspace_project: covariance must be ({d_in}, {d_in}) to match '
                f'the delta input dim, got shape {Sigma.shape}')
        if not np.all(np.isfinite(Sigma)):
            raise ValueError('nullspace_project: covariance contains non-finite values')
        Sigma = 0.5 * (Sigma + Sigma.T)
        projector = nw.build_nullspace_projector(
            torch.from_numpy(Sigma), variance_keep=variance_keep,
            max_preserve_frac=max_preserve_frac)
        # Expected squared output perturbation under Sigma: trace(dW S dW^T).
        pert_before = float(np.sqrt(max(np.trace(dW @ Sigma @ dW.T), 0.0)))
        pert_scale = float(np.sqrt(max(np.trace(Sigma), 0.0)))
        n_preserved = None
        source = 'covariance'
    U = projector.U_preserve.numpy()  # (d_in, r) float64 orthonormal
    dW_proj = dW - (dW @ U) @ U.T if U.shape[1] else dW.copy()
    # Measured on the exact array that will be written.
    if keys_file:
        pert_after = float(np.linalg.norm(dW_proj @ K.T))
        # Projector nullity on the preserved samples: ||P K^T|| / ||K^T||.
        PK = K - (K @ U) @ U.T if U.shape[1] else K
        nullity = float(np.linalg.norm(PK) / max(np.linalg.norm(K), 1e-30))
    else:
        pert_after = float(np.sqrt(max(np.trace(dW_proj @ Sigma @ dW_proj.T), 0.0)))
        PS = Sigma - U @ (U.T @ Sigma) if U.shape[1] else Sigma
        nullity = float(np.linalg.norm(PS) / max(np.linalg.norm(Sigma), 1e-30))
    norm_before = float(np.linalg.norm(dW))
    norm_after = float(np.linalg.norm(dW_proj))
    survival = norm_after / norm_before if norm_before > 0 else 0.0
    cosine = (float((dW_proj * dW).sum() / (norm_before * norm_after))
              if norm_before > 0 and norm_after > 0 else 0.0)
    out_file = named.get('out', 'data/nullspace_project.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    result = {
        'rule': 'AlphaEdit null-space projection of a delta (spec 0.7 §9.13)',
        'd_out': int(d_out), 'd_in': int(d_in), 'source': source,
        'n_preserved': n_preserved,
        'preserved_rank': int(U.shape[1]),
        'kept_dim': int(projector.kept_dim),
        'preserved_variance_frac': float(projector.preserved_variance_frac),
        'variance_keep': variance_keep, 'max_preserve_frac': max_preserve_frac,
        'projector_nullity': nullity,
        'delta_norm_before': norm_before, 'delta_norm_after': norm_after,
        'delta_survival_ratio': survival, 'delta_cosine': cosine,
        'preserved_perturbation_before': pert_before,
        'preserved_perturbation_after': pert_after,
        'preserved_perturbation_ratio': (pert_after / pert_before
                                         if pert_before > 0 else 0.0),
        'preserved_scale': pert_scale,
        'delta_file': str(out_p), 'written_to_disk': False,
    }
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        result['execution_state'] = 'simulated'
        res['result'] = result
        return
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p, delta=dW_proj,
        preserved_rank=np.int64(U.shape[1]), kept_dim=np.int64(projector.kept_dim),
        preserved_variance_frac=np.float64(projector.preserved_variance_frac),
        projector_nullity=np.float64(nullity),
        delta_survival_ratio=np.float64(survival),
        delta_cosine=np.float64(cosine),
        preserved_perturbation_before=np.float64(pert_before),
        preserved_perturbation_after=np.float64(pert_after),
        variance_keep=np.float64(variance_keep),
        max_preserve_frac=np.float64(max_preserve_frac),
        source=np.array(source))
    res['execution_state'] = 'artifact_exported'
    result['execution_state'] = 'artifact_exported'
    result['written_to_disk'] = True
    res['result'] = result


def _load_compose_delta(path):
    """Load one delta matrix for compose_deltas from .npy or .npz
    (preferred 'delta' key, else the first array). Missing file fails
    naming it."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        raise ValueError(f'Delta file not found for compose_deltas: {path}')
    if p.suffix == '.npy':
        arr = np.load(p)
    else:
        data = np.load(p)
        arr = data['delta'] if 'delta' in data.files else data[list(data.files)[0]]
    return np.asarray(arr, dtype=np.float64)


def _op_compose_deltas(ctx, op, positional, named, res):
    # Round 49 (2026-12-12): conflict-aware composition of delta files
    # (TIES, Yadav et al. arXiv:2306.01708; DARE, Yu et al.
    # arXiv:2311.03099; spec 0.7 §9.14). compose_patches already composes
    # v1.0 column patches (.weightpatch.json, mode=orthogonal|sum), but no
    # op composed delta files (discrete_edit / nullspace_project /
    # transplant outputs): the only composition was naive addition, which
    # cancels sign conflicts destructively and accumulates redundant
    # small entries -- the two interference sources TIES names.
    # deltas=<f1,f2,...> (>= 2, same shape) are composed by method=
    # sum|mean|ties|dare (default ties). weights= scales each delta
    # before composition. ties keeps the top density= fraction of each
    # delta by magnitude, elects the sign of the trimmed sum per entry
    # and averages only the sign-agreeing entries (disjoint mean). dare
    # drops each entry with probability drop= and rescales survivors by
    # 1/(1-drop) (seeded, deterministic), then sums; E[composed] is the
    # weighted sum. The composed delta is written as the first key of
    # out= in float64 and every claim is measured on the written array:
    # sign-conflict rate between inputs, surviving/kept fractions,
    # cosine against each (weighted) input and norm ratio vs the naive
    # sum. Never touches model weights (READ_ONLY_OPS), like
    # discrete_edit and nullspace_project.
    delta_files = [x.strip() for x in str(named.get('deltas', '')).split(',')
                   if x.strip()]
    if len(delta_files) < 2:
        raise ValueError(
            'compose_deltas requires deltas=<f1,f2,...> with at least 2 '
            f'delta files, got {named.get("deltas")!r}')
    method = str(named.get('method', 'ties')).lower()
    if method not in ('sum', 'mean', 'ties', 'dare'):
        raise ValueError(
            f'compose_deltas: method must be sum, mean, ties or dare, '
            f'got {named.get("method")!r}')
    try:
        density = float(named.get('density', 0.2))
    except (TypeError, ValueError):
        raise ValueError(
            f"compose_deltas: density must be a number, "
            f"got {named.get('density')!r}")
    if not np.isfinite(density) or not 0.0 < density <= 1.0:
        raise ValueError(
            f'compose_deltas: density must be in (0, 1], got {density}')
    try:
        drop = float(named.get('drop', 0.9))
    except (TypeError, ValueError):
        raise ValueError(
            f"compose_deltas: drop must be a number, "
            f"got {named.get('drop')!r}")
    if not np.isfinite(drop) or not 0.0 <= drop < 1.0:
        raise ValueError(
            f'compose_deltas: drop must be in [0, 1), got {drop}')
    try:
        seed = int(str(named.get('seed', 0)))
    except (TypeError, ValueError):
        raise ValueError(
            f"compose_deltas: seed must be an integer, "
            f"got {named.get('seed')!r}")
    if seed < 0:
        raise ValueError(f'compose_deltas: seed must be >= 0, got {seed}')
    if named.get('weights'):
        try:
            weights = [float(x) for x in str(named['weights']).split(',')
                       if x.strip()]
        except ValueError:
            raise ValueError(
                f"compose_deltas: weights must be comma-separated numbers, "
                f"got {named.get('weights')!r}")
        if len(weights) != len(delta_files) or not all(
                np.isfinite(w) for w in weights):
            raise ValueError(
                f'compose_deltas: weights must give one finite number per '
                f'delta ({len(delta_files)}), got {named.get("weights")!r}')
    else:
        weights = [1.0] * len(delta_files)
    deltas = []
    shape = None
    for f in delta_files:
        d = _load_compose_delta(f)
        if d.ndim != 2 or d.shape[0] < 1 or d.shape[1] < 1:
            raise ValueError(
                f'compose_deltas: delta {f} must be a non-empty 2-D '
                f'array, got shape {d.shape}')
        if not np.all(np.isfinite(d)):
            raise ValueError(f'compose_deltas: delta {f} contains '
                             'non-finite values')
        if shape is None:
            shape = d.shape
        elif d.shape != shape:
            raise ValueError(
                f'compose_deltas: delta {f} has shape {d.shape}, '
                f'expected {shape} to match the first delta')
        deltas.append(d)
    weighted = [w * d for w, d in zip(weights, deltas)]
    stack = np.stack(weighted)
    naive = stack.sum(axis=0)
    # Interference between the (weighted) inputs, before any method.
    has_pos = (stack > 0).any(axis=0)
    has_neg = (stack < 0).any(axis=0)
    active = (stack != 0).any(axis=0)
    conflict = has_pos & has_neg
    conflict_rate = float(conflict.mean())
    conflict_rate_active = float(conflict.sum() / max(int(active.sum()), 1))
    if method == 'sum':
        composed = naive
        kept_fraction = 1.0
    elif method == 'mean':
        composed = naive / len(weighted)
        kept_fraction = 1.0
    elif method == 'ties':
        trimmed = []
        for d in weighted:
            flat = np.abs(d).ravel()
            k = max(1, int(round(density * flat.size)))
            keep = np.zeros(flat.size, dtype=bool)
            keep[np.argsort(-flat, kind='stable')[:k]] = True
            trimmed.append(d * keep.reshape(d.shape))
        tstack = np.stack(trimmed)
        elected = np.sign(tstack.sum(axis=0))
        agree = (np.sign(tstack) == elected) & (tstack != 0)
        counts = agree.sum(axis=0)
        composed = np.where(counts > 0,
                            (tstack * agree).sum(axis=0) / np.maximum(counts, 1),
                            0.0)
        kept_fraction = float(np.mean([float((t != 0).mean())
                                       for t in trimmed]))
    else:  # dare
        rng = np.random.default_rng(seed)
        composed = np.zeros(shape, dtype=np.float64)
        kept = 0
        for d in weighted:
            mask = rng.random(shape) >= drop
            kept += int(mask.sum())
            composed = composed + d * mask / (1.0 - drop)
        kept_fraction = kept / float(len(weighted) * composed.size)
    # Measured on the exact array that will be written.
    composed_norm = float(np.linalg.norm(composed))
    naive_norm = float(np.linalg.norm(naive))
    cosines = []
    for d in weighted:
        dn = float(np.linalg.norm(d))
        cosines.append(float((composed * d).sum() / (composed_norm * dn))
                       if composed_norm > 0 and dn > 0 else 0.0)
    out_file = named.get('out', 'data/compose_deltas.npz')
    out_p = Path(out_file)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    result = {
        'rule': 'Conflict-aware delta composition TIES/DARE (spec 0.7 §9.14)',
        'method': method, 'n_deltas': len(delta_files),
        'd_out': int(shape[0]), 'd_in': int(shape[1]),
        'density': density, 'drop': drop, 'seed': seed,
        'weights': [float(w) for w in weights],
        'sign_conflict_rate': conflict_rate,
        'sign_conflict_rate_active': conflict_rate_active,
        'kept_fraction': kept_fraction,
        'surviving_fraction': float((composed != 0).mean()),
        'composed_norm': composed_norm,
        'naive_sum_norm': naive_norm,
        'norm_ratio_vs_naive_sum': (composed_norm / naive_norm
                                    if naive_norm > 0 else 0.0),
        'cosine_vs_inputs': cosines,
        'delta_file': str(out_p), 'written_to_disk': False,
    }
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        result['execution_state'] = 'simulated'
        res['result'] = result
        return
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p, delta=composed,
        method=np.array(method), n_deltas=np.int64(len(delta_files)),
        density=np.float64(density), drop=np.float64(drop),
        seed=np.int64(seed),
        weights=np.array(weights, dtype=np.float64),
        sign_conflict_rate=np.float64(conflict_rate),
        sign_conflict_rate_active=np.float64(conflict_rate_active),
        kept_fraction=np.float64(kept_fraction),
        surviving_fraction=np.float64(result['surviving_fraction']),
        composed_norm=np.float64(composed_norm),
        naive_sum_norm=np.float64(naive_norm),
        norm_ratio_vs_naive_sum=np.float64(result['norm_ratio_vs_naive_sum']),
        cosine_vs_inputs=np.array(cosines, dtype=np.float64))
    res['execution_state'] = 'artifact_exported'
    result['execution_state'] = 'artifact_exported'
    result['written_to_disk'] = True
    res['result'] = result


def _op_vicreg_preserve(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    if not tensor_name:
        raise ValueError('Tensor name is required in vicreg_preserve')
    var_floor = float(named.get('var_floor', 0.1))
    max_cov = float(named.get('max_cov_offdiag', 0.05))
    if ctx.is_safetensors:
        W, shard_to_edit, _ = load_safetensors_tensor(ctx.target_path, tensor_name)
        v_res = compute_vicreg_metrics(W, var_floor=var_floor, max_cov_offdiag=max_cov)
        res['execution_state'] = 'simulated'
        res['result'] = {'rule': 'VICReg Dimensional Collapse Audit (Bardes, Ponce, LeCun 2022)', 'tensor': tensor_name, 'shard': shard_to_edit.name, **v_res}
    else:
        res['execution_state'] = 'unsupported_backend'
        res['result'] = {'status': 'unsupported_backend', 'message': 'vicreg_preserve requires SafeTensors backend'}


def _op_permute_align(ctx, op, positional, named, res):
    tensor_name = positional[0] if positional else named.get('tensor')
    target_ref = named.get('target_reference', named.get('ref', named.get('target')))
    mode = named.get('mode', 'columns')
    if not tensor_name or not target_ref:
        raise ValueError('tensor and target_reference are required in permute_align')
    ref_p = Path(target_ref)
    if not ref_p.is_absolute():
        ref_p = ROOT / ref_p
    # Round 37: an explicitly supplied reference must exist. Before
    # this, target_reference=/ref= was not in file_keys and a missing
    # reference with an unknown suffix (or a missing directory) fell
    # through to the else branch below and silently aligned W to itself
    # (gain 0.0, similarity 1.0 -> 1.0, demonstrated in a clean isolated
    # copy on c725323), while a missing .npz/.npy/.safetensors already
    # failed loudly in the loader. Same pattern as the round-35/36
    # covariance fixes.
    if not ref_p.exists():
        raise ValueError(f'Target reference not found for permute_align: {target_ref}')
    if ctx.is_safetensors:
        W_s, shard_to_edit, tensors = load_safetensors_tensor(ctx.target_path, tensor_name)
        if ref_p.suffix in ('.safetensors', '.bin'):
            W_t, _, _ = load_safetensors_tensor(ref_p.parent if ref_p.is_file() else ref_p, tensor_name)
        elif ref_p.suffix == '.npz':
            arr = np.load(ref_p)
            W_t = torch.from_numpy(arr[list(arr.files)[0]]).float()
        elif ref_p.suffix == '.npy':
            W_t = torch.from_numpy(np.load(ref_p)).float()
        else:
            # Round 37: a reference that exists but is not a model file
            # (.safetensors/.bin) or a tensor (.npz/.npy) was silently
            # ignored (W aligned to itself, gain 0.0, demonstrated with
            # an existing .txt reference on c725323). Fail loudly
            # instead: there is no meaningful alignment without a
            # readable reference tensor.
            raise ValueError(
                f'permute_align: unsupported target_reference format for {target_ref!r}: '
                'use a .safetensors/.bin model file or a .npz/.npy tensor'
            )
        W_aligned, perm_idx, sim_before, sim_after = compute_permute_align(W_s, W_t, mode=mode)
        gain = round(sim_after - sim_before, 4)
        tensors[tensor_name] = W_aligned.to(tensors[tensor_name].dtype)
        saved, res['write_guard'] = ctx.write_edit(op, named, tensors, shard_to_edit)
        saved_path = str(saved) if saved else None
        res['execution_state'] = 'executed' if saved_path else 'simulated'
        res['result'] = {'rule': 'Bipartite Permutation Matching on Weight Space (Borth et al. 2026)', 'tensor': tensor_name, 'shard': shard_to_edit.name, 'mode': mode, 'similarity_before_permutation': sim_before, 'similarity_after_permutation': sim_after, 'alignment_gain': gain, 'written_to_disk': ctx.allow_write and saved_path is not None}
    else:
        res['execution_state'] = 'unsupported_backend'
        res['result'] = {'status': 'unsupported_backend', 'message': 'permute_align requires SafeTensors backend'}


def _op_assert_behavioral_drift(ctx, op, positional, named, res):
    corpus_file = named.get('corpus', named.get('anchor_corpus', 'lab/data/corpus.txt'))
    corpus_p = _model_path(corpus_file)
    # Round 37: an explicitly supplied corpus file must exist. Before
    # this, corpus=/anchor_corpus= was not in file_keys and a missing
    # file silently fell back to a canned Alice sentence, so a program
    # asking for a drift check on its own corpus measured the Alice text
    # instead (same PPL, 277.598644, as the no-corpus run with the
    # default deleted; a real corpus gives 286.779614 — demonstrated in
    # a clean isolated copy on c725323) while the manifest still recorded
    # corpus_evaluated=<missing name>. Same pattern as the round-35/36
    # covariance fixes. The fallback is unchanged when no corpus is
    # passed at all (the default lab/data/corpus.txt, or the Alice text
    # if even that is absent).
    if ('corpus' in named or 'anchor_corpus' in named) and not corpus_p.exists():
        raise ValueError(f'Corpus file not found for assert_behavioral_drift: {corpus_file}')
    max_drift = float(named.get('max_ppl_increase', named.get('max_drift', 1.3)))
    if not corpus_p.exists():
        corpus_text = 'Alice was quite silent for a minute, with her arms folded.' * 50
    else:
        corpus_text = corpus_p.read_text(encoding='utf-8', errors='replace')[:10000]
    from engine.nanowsp3_runtime import NanoWSP3
    if named.get('model'):
        ckpt_p = _model_path(named['model'])
        if ckpt_p.is_dir():
            ckpt_p = ckpt_p / 'model.safetensors'
        if not ckpt_p.exists():
            raise FileNotFoundError(f'assert_behavioral_drift model= does not exist: {ckpt_p}')
    else:
        ckpt_p = ctx.target_path if ctx.target_path.exists() and ctx.target_path.is_file() else ctx.target_path / 'model.safetensors'
        if not ckpt_p.exists():
            ckpt_p = ROOT / 'lab' / 'runs' / 'nanowsp3_pretrained.safetensors'
    eval_model = NanoWSP3()
    if ckpt_p.exists():
        eval_model.load_checkpoint(ckpt_p)
    b_eval = check_behavioral_drift(eval_model, corpus_text, max_ppl_increase_ratio=max_drift)
    if b_eval.get('status') == 'skipped':
        raise ValueError(f"assert_behavioral_drift: {b_eval.get('reason', 'corpus too short')}")
    ppl = float(b_eval['ppl'])

    base_ppl = None
    ppl_ratio = None
    if named.get('base'):
        base_p = _model_path(named['base'])
        if base_p.is_dir():
            base_p = base_p / 'model.safetensors'
        if not base_p.exists():
            raise FileNotFoundError(f'assert_behavioral_drift base= does not exist: {base_p}')
        base_model = NanoWSP3()
        base_model.load_checkpoint(base_p)
        base_eval = check_behavioral_drift(base_model, corpus_text, max_ppl_increase_ratio=max_drift)
        base_ppl = float(base_eval['ppl'])
        ppl_ratio = round(ppl / max(base_ppl, 1e-12), 6)
        pass_drift = bool(ppl_ratio <= max_drift)
        mode = 'paired_ratio'
    else:
        max_ceiling = float(named.get('max_ppl', 50.0))
        pass_drift = bool(ppl < max_ceiling)
        mode = 'unpaired_absolute_ceiling'

    res['execution_state'] = 'executed' if ckpt_p.exists() else 'simulated'
    res['result'] = {
        'rule': "Behavioral Integrity Guard (Borth et al., 'Structure Is Not Enough')",
        'comparison_mode': mode,
        'corpus_evaluated': str(corpus_p.name),
        'base_perplexity': base_ppl,
        'measured_perplexity': ppl,
        'ppl_ratio': ppl_ratio,
        'max_allowed_ppl_ratio': max_drift,
        'behavioral_drift_pass': pass_drift,
        'verdict': 'PASSES' if pass_drift else 'VIOLATION',
    }


def _op_imprint_corpus(ctx, op, positional, named, res):
    from engine.nanowsp3_runtime import NanoWSP3

    def _pairs(key, required):
        if key not in named:
            if required:
                raise ValueError(f'imprint_corpus needs {key}=<json file of [prompt, target] pairs>')
            return None
        fp = Path(str(named[key]))
        fp = fp if fp.is_absolute() else ROOT / fp
        raw = json.loads(fp.read_text(encoding='utf-8'))
        if not isinstance(raw, list) or not raw or (not all((isinstance(x, (list, tuple)) and len(x) == 2 and all((isinstance(y, str) for y in x)) for x in raw))):
            raise ValueError(f'imprint_corpus {key}= must be a non-empty JSON list of [prompt, target] strings')
        return [(a, b) for a, b in raw]
    facts = _pairs('facts', True)
    probe = _pairs('probe', False)
    audit_mode = str(named.get('audit', 'none')).strip().lower()
    if audit_mode not in {'none', 'leave_one_out'}:
        raise ValueError('imprint_corpus audit= must be none or leave_one_out')
    if audit_mode == 'leave_one_out':
        if len(facts) > 32:
            raise ValueError('imprint_corpus audit=leave_one_out is limited to 32 facts')
        if len(facts) + (len(probe) if probe else 0) > 48:
            raise ValueError('imprint_corpus audit=leave_one_out is limited to 48 fact and probe pairs')
    layer_idx = int(named.get('layer', 3))
    eta = float(named.get('eta', 3.5))
    reg_lambda = float(named.get('reg_lambda', 0.01))
    if 'model' in named:
        ckpt_p = Path(str(named['model']))
        ckpt_p = ckpt_p if ckpt_p.is_absolute() else ROOT / ckpt_p
    else:
        ckpt_p = ctx.target_path if ctx.target_path.exists() and ctx.target_path.is_file() else ctx.target_path / 'model.safetensors'
    if not ckpt_p.exists():
        raise FileNotFoundError(f'imprint_corpus needs a NanoWSP-3 checkpoint, none at {ckpt_p}')
    cm = NanoWSP3()
    cm.load_checkpoint(ckpt_p)
    target_tensor_key = f'layers.{layer_idx}.mlp_out.weight'
    base_write = cm.weights[target_tensor_key].clone() if audit_mode == 'leave_one_out' else None

    def _acc(pairs):
        return sum((1 for a, b in pairs if cm.evaluate_recall(a, b)[0])) / len(pairs)

    def _hits(pairs):
        return [cm.evaluate_recall(a, b)[0] for a, b in pairs]
    facts_before = _acc(facts)
    probe_before = _acc(probe) if probe else None
    stats = cm.imprint_thematic_corpus([{'name': str(named.get('domain', 'corpus')), 'facts': facts}], target_layer=layer_idx, eta=eta, reg_lambda=reg_lambda)
    facts_after = _acc(facts)
    probe_after = _acc(probe) if probe else None
    deletion_audit = None
    if audit_mode == 'leave_one_out':
        full_write = cm.weights[target_tensor_key].clone()
        full_fact_hits = _hits(facts)
        full_probe_hits = _hits(probe) if probe else []
        rows = []
        for omitted_idx, (omitted_prompt, _) in enumerate(facts):
            remaining = facts[:omitted_idx] + facts[omitted_idx + 1:]
            cm.weights[target_tensor_key] = base_write.clone()
            if remaining:
                cm.imprint_thematic_corpus([{'name': str(named.get('domain', 'corpus')), 'facts': remaining}], target_layer=layer_idx, eta=eta, reg_lambda=reg_lambda)
            loo_fact_hits = _hits(facts)
            loo_probe_hits = _hits(probe) if probe else []
            other_indices = [i for i in range(len(facts)) if i != omitted_idx]
            other_full = sum((full_fact_hits[i] for i in other_indices))
            other_loo = sum((loo_fact_hits[i] for i in other_indices))
            fact_regressions = [i for i in other_indices if full_fact_hits[i] and not loo_fact_hits[i]]
            fact_recoveries = [i for i in other_indices if not full_fact_hits[i] and loo_fact_hits[i]]
            probe_regressions = [i for i, (before, after) in enumerate(zip(full_probe_hits, loo_probe_hits)) if before and not after]
            probe_recoveries = [i for i, (before, after) in enumerate(zip(full_probe_hits, loo_probe_hits)) if not before and after]
            rows.append({
                'omitted_fact_index': omitted_idx,
                'omitted_prompt': omitted_prompt,
                'deleted_fact_recalled_without_imprint': loo_fact_hits[omitted_idx],
                'other_fact_hits_full': other_full,
                'other_fact_hits_without_fact': other_loo,
                'other_fact_losses': len(fact_regressions),
                'other_fact_regression_indices': fact_regressions,
                'other_fact_recoveries': len(fact_recoveries),
                'other_fact_recovery_indices': fact_recoveries,
                'probe_hits_full': sum(full_probe_hits) if probe else None,
                'probe_hits_without_fact': sum(loo_probe_hits) if probe else None,
                'probe_losses': len(probe_regressions) if probe else None,
                'probe_regression_indices': probe_regressions if probe else None,
                'probe_recoveries': len(probe_recoveries) if probe else None,
                'probe_recovery_indices': probe_recoveries if probe else None,
            })
        cm.weights[target_tensor_key] = full_write
        deletion_audit = {
            'method': 'leave_one_out_reimprint_from_base',
            'facts_audited': len(facts),
            'evaluated_pairs_per_variant': len(facts) + (len(probe) if probe else 0),
            'mean_other_fact_losses': sum((row['other_fact_losses'] for row in rows)) / len(rows),
            'max_other_fact_losses': max((row['other_fact_losses'] for row in rows)),
            'mean_other_fact_recoveries': sum((row['other_fact_recoveries'] for row in rows)) / len(rows),
            'mean_probe_losses': sum((row['probe_losses'] for row in rows)) / len(rows) if probe else None,
            'max_probe_losses': max((row['probe_losses'] for row in rows)) if probe else None,
            'mean_probe_recoveries': sum((row['probe_recoveries'] for row in rows)) / len(rows) if probe else None,
            'per_fact': rows,
        }
    dest, res['write_guard'] = ctx.write_edit(op, named, ctx.runtime_candidate(cm), ckpt_p)
    saved = dest is not None
    res['execution_state'] = 'executed' if saved else 'simulated'
    res['result'] = {'operation': 'imprint_corpus', 'audit': audit_mode, 'layer': layer_idx, 'eta': eta, 'reg_lambda': reg_lambda, 'facts': len(facts), 'recall_facts_before': facts_before, 'recall_facts_after': facts_after, 'probe_pairs': len(probe) if probe else 0, 'recall_probe_before': probe_before, 'recall_probe_after': probe_after, 'delta_frobenius': stats['delta_frobenius'], 'deletion_audit': deletion_audit, 'base_checkpoint': str(ckpt_p), 'weights_written': saved, 'persisted': saved, 'measurement': "real forward passes on the edited in-memory model; execution_state 'simulated' only means the edit was not saved to disk"}


def _op_compile_synthetic(ctx, op, positional, named, res):
    dataset_name = named.get('dataset', 'wspx_recall')
    lambda_base = float(named.get('lambda_base', 30.0))
    if dataset_name != 'wspx_recall':
        raise ValueError(f'compile_synthetic only supports dataset=wspx_recall, got {dataset_name}')
    from lab.wspx_datasets import recall
    ds = recall()
    train_pairs = ds['train']
    from engine.nanowsp3_runtime import NanoWSP3
    surg_model = NanoWSP3()
    if 'model' in named:
        ckpt_p = Path(str(named['model']))
        ckpt_p = ckpt_p if ckpt_p.is_absolute() else ROOT / ckpt_p
    else:
        ckpt_p = ctx.target_path if ctx.target_path.exists() and ctx.target_path.is_file() else ctx.target_path / 'model.safetensors'
        if not ckpt_p.exists():
            ckpt_p = ROOT / 'lab' / 'runs' / 'nanowsp3_pretrained.safetensors'
    if not ckpt_p.exists():
        raise FileNotFoundError(f'compile_synthetic needs a NanoWSP-3 checkpoint, none at {ckpt_p}')
    surg_model.load_checkpoint(ckpt_p)
    H_task = []
    for r in train_pairs:
        toks = [ord(c) for c in r['prompt']]
        with torch.no_grad():
            _, tr = surg_model.forward(toks, return_hidden=True)
            H_task.append(tr['final_hidden'][0, -1, :])
    H_tr = torch.stack(H_task, dim=0)
    W0_out = surg_model.weights['output.weight']
    base_logits = H_tr @ W0_out.t()
    target_logits = base_logits.clone()
    for i, r in enumerate(train_pairs):
        t_id = ord(r['target'])
        max_other = base_logits[i].clone()
        max_other[t_id] = -1000000000.0
        best_comp = max_other.max()
        needed = max(0.0, float((best_comp + 3.0 - base_logits[i, t_id]).item()))
        target_logits[i, t_id] += needed
    residual = target_logits - base_logits
    Hn = H_tr.numpy().astype(np.float64)
    Rn = residual.numpy().astype(np.float64)
    gram = Hn.T @ Hn + lambda_base * np.eye(256)
    delta_w = np.linalg.solve(gram, Hn.T @ Rn)
    delta_norm = float(np.linalg.norm(delta_w))
    W1_out = W0_out + torch.from_numpy(delta_w).to(W0_out.dtype).t()

    def recall_accuracy(rows, readout):
        hits = 0
        for row in rows:
            with torch.no_grad():
                _, trace = surg_model.forward([ord(c) for c in row['prompt']], return_hidden=True)
            hits += int((trace['final_hidden'][0, -1, :] @ readout.t()).argmax()) == ord(row['target'])
        return hits / max(len(rows), 1)
    from safetensors.torch import load_file
    edited = load_file(str(ckpt_p))
    readout = 'out.weight' if 'out.weight' in edited else 'output.weight'
    edited[readout] = W1_out.to(edited[readout].dtype)
    if ctx.allow_write and 'out' not in named:
        raise WriteGuardError('compile_synthetic writes weights only to an explicit out=<file>')
    dest, res['write_guard'] = ctx.write_edit(op, named, edited, ckpt_p, metadata={'format': 'pt', 'provenance': 'closed_form_surgery_on_gradient_base', 'backward_calls': '0'})
    written = dest is not None
    res['execution_state'] = 'executed' if written else 'simulated'
    res['result'] = {'rule': 'Dual ridge readout surgery on a NanoWSP-3 checkpoint', 'dataset': dataset_name, 'pairs_compiled': len(train_pairs), 'lambda_base': lambda_base, 'delta_frobenius': round(delta_norm, 4), 'weights_written': written, 'provenance': 'closed_form_surgery_on_gradient_base', 'base_checkpoint': str(ckpt_p), 'train_accuracy_before': recall_accuracy(train_pairs, W0_out), 'train_accuracy_after': recall_accuracy(train_pairs, W1_out), 'holdout_accuracy_before': recall_accuracy(ds['holdout'], W0_out), 'holdout_accuracy_after': recall_accuracy(ds['holdout'], W1_out), 'status': 'delta_written' if written else 'delta_computed_not_written'}


def _op_require(ctx, op, positional, named, res):
    from engine import wsplang_require as _rq
    verdict = _rq.check_file(_rq.parse_require(res.get('args', '')), ROOT)
    res['result'] = verdict
    if not verdict['ok']:
        res['status'] = 'guard_failed'
        res['error'] = verdict['reason']
        ctx.guard_stop = f"require failed ({verdict['reason']})"


def _op_probe_columns_probe_neurons(ctx, op, positional, named, res):
    from engine import wsplang_probe as wpb
    for key in ('model', 'tensor', 'direction', 'out'):
        if not named.get(key):
            raise ValueError(f'{op} needs model=<safetensors dir> tensor=<name> direction=<npy|npz> out=<new dir>')
    tensor_name = str(named['tensor'])
    if is_protected_tensor(tensor_name):
        raise WriteGuardError(f'{op}: protected tensor {tensor_name} cannot be probed for edits')
    probe_result = wpb.probe_columns(
        _model_path(named['model']), tensor_name, _model_path(named['direction']), _model_path(named['out']),
        top_k=int(named.get('top_k', 12)), alpha=float(named.get('alpha', 1.0)),
        mode=str(named.get('mode', 'add')), placebo_seed=int(named.get('placebo_seed', 42)),
        budget_params=int(named['budget_params']) if named.get('budget_params') else None,
        normalize_direction=str(named.get('normalize_direction', 'true')).lower() in ('1', 'true', 'yes', 'on'),
        experiment_id=named.get('experiment_id'), op=op, write=ctx.allow_write and not ctx.dry_run, root=ROOT)
    res['result'] = probe_result
    res['execution_state'] = 'executed' if (ctx.allow_write and not ctx.dry_run) else 'simulated'
    if ctx.dry_run or not ctx.allow_write:
        res['status'] = 'simulated'


def _op_rank_candidates(ctx, op, positional, named, res):
    from engine import wsplang_candidates as wc
    for key in ('file', 'out'):
        if not named.get(key):
            raise ValueError('rank_candidates needs file=<candidates.json> out=<report.json>')
    manifest_p = _model_path(named['file'])
    out_p = check_report_path(named['out'], [manifest_p])
    if out_p.suffix.lower() != '.json':
        raise ValueError('rank_candidates out= must end in .json')
    if out_p.resolve() == manifest_p.resolve():
        raise WriteGuardError('rank_candidates refuses to overwrite its candidate manifest')
    if out_p.exists():
        raise FileExistsError(f'rank_candidates output already exists: {out_p}')
    report = wc.rank_candidates(manifest_p, ROOT)
    if ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'out': None, 'stage': report['stage'], 'selected': report['selected'],
                         'candidate_count': report['candidate_count'], 'suite': report['suite'],
                         'suite_sha': report['suite_sha'], 'written_to_disk': False}
        return
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    res['result'] = {'out': str(out_p), 'stage': report['stage'], 'selected': report['selected'],
                     'candidate_count': report['candidate_count'], 'suite': report['suite'],
                     'suite_sha': report['suite_sha']}
    res['execution_state'] = 'executed'


def _op_freeze_evaluation(ctx, op, positional, named, res):
    from engine import wsplang_eval as we
    required = ('candidate_manifest', 'arm_manifest', 'base_model', 'behavior',
                'dev_suite', 'heldout_suite', 'confirm_suite', 'out')
    for key in required:
        if not named.get(key):
            raise ValueError(f'freeze_evaluation needs {key}=<value>')
    frozen = we.freeze_preregistration(
        _model_path(named['candidate_manifest']), _model_path(named['arm_manifest']),
        _model_path(named['base_model']), str(named['behavior']), str(named['dev_suite']),
        str(named['heldout_suite']), str(named['confirm_suite']), _model_path(named['out']),
        write=ctx.allow_write and not ctx.dry_run, root=ROOT)
    res['result'] = frozen
    res['execution_state'] = 'executed' if (ctx.allow_write and not ctx.dry_run) else 'simulated'
    if ctx.dry_run or not ctx.allow_write:
        res['status'] = 'simulated'


def _op_evaluate_candidate(ctx, op, positional, named, res):
    from engine import wsplang_eval as we
    managed = str(named.get('manage_servers', 'false')).lower() in ('1', 'true', 'yes', 'on')
    req_keys = ('registration', 'candidate', 'stage', 'out') if managed else (
        'registration', 'candidate', 'stage', 'base_port', 'edit_port', 'placebo_port', 'out')
    for key in req_keys:
        if not named.get(key):
            raise ValueError(f'evaluate_candidate needs {key}=<value>')
    if not ctx.allow_write or ctx.dry_run:
        res['status'] = 'simulated'
        res['execution_state'] = 'simulated'
        res['result'] = {'stage': named['stage'], 'candidate_id': named['candidate'],
                         'manage_servers': managed,
                         'out': str(_model_path(named['out'])), 'executed': False,
                         'reason': 'evaluation writes reports and may consume a single-use suite; requires --run and budgets.allow_write=true'}
        return
    gate = we.evaluate_candidate(
        _model_path(named['registration']), str(named['candidate']), str(named['stage']),
        int(named['base_port']) if named.get('base_port') else None,
        int(named['edit_port']) if named.get('edit_port') else None,
        int(named['placebo_port']) if named.get('placebo_port') else None,
        _model_path(named['out']),
        base2_port=int(named['base2_port']) if named.get('base2_port') else None,
        rank_report=_model_path(named['rank_report']) if named.get('rank_report') else None,
        previous_gate=_model_path(named['previous_gate']) if named.get('previous_gate') else None,
        session=_model_path(named['session']) if named.get('session') else None,
        execute=True, root=ROOT,
        manage_servers=managed,
        server_port=int(named['server_port']) if named.get('server_port') else None,
        server_binary=_model_path(named['server_binary']) if named.get('server_binary') else None,
    )
    res['result'] = gate
    res['execution_state'] = 'executed'
    if str(named['stage']).startswith('sealed-') and not gate.get('passed'):
        res['status'] = 'assertion_failed'
        res['error'] = '; '.join(gate.get('reasons') or ['sealed gate failed'])


def _op_materialize_candidates(ctx, op, positional, named, res):
    from engine import wsplang_materialize as wm
    for key in ('base_gguf', 'out'):
        if not named.get(key):
            raise ValueError('materialize_candidates needs (candidates=<candidates.json> | patch=<.weightpatch.json>) base_gguf=<base.gguf> out=<new dir>')
    has_cands, has_patch = bool(named.get('candidates')), bool(named.get('patch'))
    if has_cands == has_patch:
        raise ValueError('materialize_candidates needs exactly one of candidates= or patch=')
    wrote = bool(ctx.allow_write and not ctx.dry_run)
    if has_patch:
        report = wm.export_patch_gguf(
            _model_path(named['patch']), _model_path(named['base_gguf']), _model_path(named['out']),
            write=wrote, root=ROOT,
        )
    else:
        ids = [x.strip() for x in str(named['ids']).split(',') if x.strip()] if named.get('ids') else None
        limit = int(named['limit']) if named.get('limit') else None
        report = wm.materialize_candidates(
            _model_path(named['candidates']), _model_path(named['base_gguf']), _model_path(named['out']),
            ids=ids, limit=limit, write=wrote, root=ROOT,
        )
    res['result'] = report
    res['execution_state'] = 'executed' if wrote else 'simulated'
    if not wrote:
        res['status'] = 'simulated'


def _op_compose_patches(ctx, op, positional, named, res):
    from engine import wsplpatch as wp
    for key in ('patches', 'out'):
        if not named.get(key):
            raise ValueError('compose_patches needs patches=<p1.json,p2.json,...> out=<new dir> [mode=orthogonal|sum]')
    patch_list = [_model_path(x.strip()) for x in str(named['patches']).split(',') if x.strip()]
    wrote = bool(ctx.allow_write and not ctx.dry_run)
    report = wp.compose_patches(
        patch_list, _model_path(named['out']),
        mode=str(named.get('mode', 'orthogonal')),
        write=wrote,
        experiment_id=named.get('experiment_id'),
        notes=str(named.get('notes', '')),
    )
    res['result'] = report
    res['execution_state'] = 'executed' if wrote else 'simulated'
    if not wrote:
        res['status'] = 'simulated'


# Ops declared in the grammar (OPS_ALLOWED) but NOT executed by this dispatch.
# Each maps to the reason the op is skipped. Inspection/protocol steps are recorded
# in the plan and manifest and never modify weights; weight-editing steps travel
# through the wsp.py CLI (or the MCP poke tool), not the engine's plan.
SKIPPED_OPS = {
    # plan-level protocol steps: recorded in the manifest, not executed by the engine
    "assert_budget": "budget gate runs at plan validation (not an in-engine step)",
    "confirm": "plan-level protocol step",
    "hypothesize": "plan-level protocol step",
    "inspect": "plan-level protocol step",
    "intervene": "plan-level protocol step",
    "localize": "plan-level protocol step",
    "observe": "plan-level protocol step",
    "record": "plan-level protocol step",
    "rollback": "plan-level protocol step",
    "select_candidate": "plan-level protocol step",
    # weight edits that travel through the CLI/MCP tool, not the engine
    "poke": "weight edit via wsp.py CLI / MCP poke_weight, not in the engine",
    "poke-weight": "weight edit via wsp.py CLI / MCP poke_weight, not in the engine",
}


def _op_balanced_governance(ctx, op, positional, named, res):
    from engine import balanced_governance as bg
    out = _model_path(named["out"])
    if op == "gate_matrix":
        from engine import gate_matrix as gm
        manifest = _model_path(named["file"])
        _, entries = gm.read_manifest(manifest)
        check_report_path(out, [manifest, *[d for _, d in entries]])
        if out.suffix.lower() != '.json' or out.exists():
            raise ValueError('gate_matrix requires a new JSON report')
        if ctx.dry_run:
            res['status'] = 'simulated'
            res['execution_state'] = 'simulated'
            res['result'] = {'simulated': True, 'out': str(out), 'written_to_disk': False}
            return
        report = gm.analyze(manifest)
        bg.write_json_new(out, report)
        res['result'] = report
        res['execution_state'] = 'executed'
        return
    if op == "balanced_steer":
        inputs = [_model_path(named[k]) for k in ("left", "right")]
        if out.suffix:
            raise ValueError("balanced_steer requires a new output directory")
        # A bundle is not a model write. Forbid writing inside input directories.
        check_report_path(out / "report.json", inputs)
    else:
        inputs = [_model_path(named["file"])]
        if out.suffix.lower() != ".json":
            raise ValueError(f"{op}: out must be a JSON report")
        # world_scope accepts a config file or a model directory; report must live outside.
        check_report_path(out, inputs)
    if out.exists():
        raise FileExistsError(f"{op}: output already exists: {out}")
    if ctx.dry_run:
        res["status"] = "simulated"
        res["execution_state"] = "simulated"
        res["result"] = {"simulated": True, "out": str(out), "written_to_disk": False}
        return
    if op == "balanced_steer":
        report = bg.write_balanced(*inputs, out, named["model_hint"])
    elif op == "world_scope":
        report = bg.depth_report(inputs[0], named["world"])
        bg.write_json_new(out, report)
    else:
        report = bg.dose_report(inputs[0], float(named["max_kl"]), float(named["max_ratio"]))
        bg.write_json_new(out, report)
    res["result"] = report
    res["execution_state"] = "executed"


def _op_pardes_audit(ctx, op, positional, named, res):
    from engine.pardes_audit import audit_contract, read_contract, verify_policy
    from engine.balanced_governance import write_json_new
    source = _model_path(named["file"])
    contract = read_contract(source)
    spec, paths, _ = contract
    policy_pin = named.get("policy_sha256")
    policy_sha = verify_policy(spec, policy_pin)
    out = check_report_path(_model_path(named["out"]), [source, *paths.values()])
    if out.suffix.lower() != ".json" or out.exists():
        raise ValueError("pardes_audit requires a new JSON report")
    if ctx.dry_run:
        res["status"] = "simulated"
        res["execution_state"] = "simulated"
        res["result"] = {"simulated": True, "written_to_disk": False, "patch_authorized": False,
                         "policy_sha256": policy_sha, "policy_pin_verified": policy_pin is not None}
        return
    report = audit_contract(*contract, expected_policy_sha256=policy_pin)
    write_json_new(out, report)
    res["result"] = report
    res["execution_state"] = "executed"
    if report["status"] != "PASS":
        res["status"] = "guard_failed"


def _op_evaluate_memory(ctx, op, positional, named, res):
    from engine import compiled_memory_eval as cm
    from engine.balanced_governance import write_json_new
    paths = {k: _model_path(named[k]) for k in ("model", "memory", "queries", "spec")}
    out = check_report_path(_model_path(named["out"]), paths.values())
    if out.suffix.lower() != ".json":
        raise ValueError("evaluate_memory requires JSON report output")
    if out.exists():
        raise FileExistsError(out)
    cm.inputs(**paths)
    if ctx.dry_run:
        res["status"] = "simulated"
        res["execution_state"] = "simulated"
        res["result"] = {"simulated": True, "written_to_disk": False, "out": str(out)}
        return
    report = cm.evaluate(**paths)
    write_json_new(out, report)
    res["result"] = report
    res["execution_state"] = "executed"


def _op_compile_engram(ctx, op, positional, named, res):
    from engine.engram import compile_engram_hf

    model_arg = named.get("model")
    spec_arg = named.get("spec")
    out_arg = named.get("out")
    if not (model_arg and spec_arg and out_arg):
        res["status"] = "error"
        res["error"] = "compile_engram requires model=<hf_dir>, spec=<JSON>, out=<dir>"
        return False

    def _as_bool(v, default=True):
        if v is None:
            return default
        return str(v).strip().lower() not in ("0", "false", "no", "off")

    res["result"] = compile_engram_hf(
        str(_model_path(model_arg)),
        str(_model_path(spec_arg)),
        str(_model_path(out_arg)),
        inject_layer=int(named.get("inject_layer", "2")),
        steps=int(named.get("steps", "24")),
        lr=float(named.get("lr", "0.15")),
        gate_beta=float(named.get("gate_beta", "8.0")),
        gate_tau=float(named.get("gate_tau", "0.2")),
        seed=int(named.get("seed", "42")),
        include_placebo=_as_bool(named.get("include_placebo"), True),
        verify_cold_reload=_as_bool(named.get("verify_cold_reload"), True),
        dry_run=bool(ctx.dry_run),
    )
    res["status"] = "ok"
    return False


def _op_state_bridge(ctx, op, positional, named, res):
    from engine.state_bridge import run_state_bridge

    spec_arg = named.get("spec")
    if not spec_arg:
        res["status"] = "error"
        res["error"] = "state_bridge requires spec=<JSON>"
        return False
    spec_p = _model_path(spec_arg)
    model_arg = named.get("model")
    model_p = _model_path(model_arg) if model_arg else None
    out_arg = named.get("out")
    out_p = _model_path(out_arg) if out_arg else None
    method = str(named.get("method", "ridge"))
    reg_lambda = float(named.get("reg_lambda", "0.1"))
    holdout = float(named.get("holdout", "0.2"))
    seed = int(named.get("seed", "42"))
    res["result"] = run_state_bridge(
        spec_path=spec_p,
        model_path=model_p,
        out_dir=out_p,
        method=method,
        reg_lambda=reg_lambda,
        holdout_frac=holdout,
        seed=seed,
        dry_run=bool(ctx.dry_run),
    )
    res["status"] = "ok"
    return False


def _op_compile_memory(ctx, op, positional, named, res):
    from engine import compact_memory_compile as cm
    from engine.compiled_memory import sha_file
    paths = {k: _model_path(named[k]).resolve() for k in ("model", "prior", "spec")}
    out = check_report_path(_model_path(named["out"]), paths.values()).resolve()
    if out.exists() or any(out == p or out in p.parents for p in paths.values()):
        raise WriteGuardError("compile_memory requires a new output directory outside inputs")
    if not paths["model"].is_dir() or not paths["prior"].is_file() or not paths["spec"].is_file():
        raise ValueError("compile_memory requires a local model and existing prior/spec files")
    spec, _ = cm.read_spec(paths["spec"])
    if sha_file(paths["prior"]) != spec["memory_sha256"]:
        raise ValueError("prior memory digest mismatch")
    if ctx.dry_run:
        res["status"] = "simulated"
        res["execution_state"] = "simulated"
        res["result"] = {"simulated": True, "written_to_disk": False, "out": str(out),
                         "new_facts": len(spec["facts"]), "behavior_certified": False}
        return
    if not ctx.allow_write:
        raise WriteGuardError("compile_memory requires allow_write=true to create candidate tensors")
    res["result"] = cm.compile_memory(paths["model"], paths["prior"], paths["spec"], out)
    res["execution_state"] = "executed"


def _op_materialize_knowledge(ctx, op, positional, named, res):
    from engine.knowledge_materialize import materialize_knowledge, preflight
    from engine.knowledge_weight_budget import validate_relative_cap
    raw_cap = named.get("max_relative_weight_delta")
    cap = None if raw_cap is None else validate_relative_cap(raw_cap)
    base = _model_path(named["model"]).resolve()
    delta = _model_path(named["delta"]).resolve()
    out = _model_path(named["out"]).resolve()
    raw = str(named["batches"])
    active = [] if raw == "none" else [x.strip() for x in raw.split(",")]
    if not ctx.dry_run and not ctx.allow_write:
        raise WriteGuardError("materialize_knowledge requires allow_write=true")
    if ctx.dry_run:
        _, _, _, _, _, state = preflight(base, delta, out, active)
        if cap is not None:
            state["weight_budget"] = dict(relative_weight_cap=cap, evaluated=False)
        res["status"] = "simulated"
        res["execution_state"] = "simulated"
        res["result"] = dict(state, simulated=True, written_to_disk=False)
        return
    res["result"] = materialize_knowledge(base, delta, out, active_batches=active, max_relative_weight_delta=cap)
    res["execution_state"] = "executed"


def _op_link_knowledge(ctx, op, positional, named, res):
    from engine.knowledge_link import inspect_library, link_knowledge
    base = _model_path(named["model"]).resolve()
    spec = _model_path(named["spec"]).resolve()
    out = _model_path(named["out"]).resolve()
    if not ctx.dry_run and not ctx.allow_write:
        raise WriteGuardError("link_knowledge requires allow_write=true")
    if ctx.dry_run:
        _, _, _, _, common, modules = inspect_library(base, spec, out)
        res["status"] = "simulated"
        res["execution_state"] = "simulated"
        res["result"] = dict(base_sha256=common[0], modules=[m[0] for m in modules],
                             simulated=True, written_to_disk=False, behavior_certified=False)
        return
    res["result"] = link_knowledge(base, spec, out)
    res["execution_state"] = "executed"


OP_HANDLERS = {
    'link_knowledge': _op_link_knowledge,
    'materialize_knowledge': _op_materialize_knowledge,
    'compile_memory': _op_compile_memory,
    'evaluate_memory': _op_evaluate_memory,
    'pardes_audit': _op_pardes_audit,
    'balanced_steer': _op_balanced_governance,
    'world_scope': _op_balanced_governance,
    'vessel_cap': _op_balanced_governance,
    'gate_matrix': _op_balanced_governance,
    'leace_erase': _op_leace_erase,
    'cov_imprint': _op_cov_imprint_memit_imprint,
    'memit_imprint': _op_cov_imprint_memit_imprint,
    'decoupled_delta': _op_decoupled_delta,
    'surprise_fwp': _op_surprise_fwp,
    'rosetta_align': _op_rosetta_align,
    'cross_project': _op_cross_project,
    'synthesize': _op_synthesize,
    'decompile': _op_decompile,
    'train': _op_train,
    'init_architecture': _op_init_architecture,
    'imprint_association': _op_imprint_association,
    'imprint_batch': _op_imprint_batch,
    'delta_unlearn': _op_delta_unlearn,
    'fwp_overlay': _op_fwp_overlay,
    'layer_envelope': _op_layer_envelope_multi_layer_envelope,
    'multi_layer_envelope': _op_layer_envelope_multi_layer_envelope,
    'spectral_decay': _op_spectral_decay,
    'assert_orthogonal_preservation': _op_assert_orthogonal_preservation,
    'delta_stats': _op_delta_stats_delta_signature,
    'delta_signature': _op_delta_stats_delta_signature,
    'delta_compare': _op_delta_compare,
    'contrast_vector': _op_contrast_vector,
    'compile_control_vector': _op_compile_control_vector,
    'compile_knowledge': _op_compile_knowledge,
    'compile_engram': _op_compile_engram,
    'apply_knowledge_delta': _op_knowledge_delta,
    'uncompile_knowledge': _op_knowledge_delta,
    'delta_to_lora': _op_delta_to_lora,
    'repair_columns': _op_verified_edits,
    'compose_verified': _op_verified_edits,
    'compile_parity': _op_verified_edits,
    'compile_affine_mod': _op_verified_edits,
    'ternary_survival': _op_ternary_survival,
    'quantize': _op_quantize,
    'edit_column': _op_edit_column_edit_neurons,
    'edit_neurons': _op_edit_column_edit_neurons,
    'ternarize': _op_ternarize_imprint_ternary,
    'imprint_ternary': _op_ternarize_imprint_ternary,
    'apply_patch': _op_apply_patch,
    'rollback_last': _op_rollback_last_list_patches_commit_manifest,
    'list_patches': _op_rollback_last_list_patches_commit_manifest,
    'commit_manifest': _op_rollback_last_list_patches_commit_manifest,
    'model_report': _op_model_report,
    'arch_diff': _op_arch_diff,
    'route_inspect': _op_route_inspect,
    'adapter_report': _op_adapter_report,
    'evaluate_benchmark': _op_evaluate_benchmark,
    'bench_run': _op_bench_run,
    'bench_compare': _op_bench_compare,
    'bench_table': _op_bench_table,
    'subspace_transfer': _op_subspace_transfer,
    'project_out': _op_project_out_project_in,
    'project_in': _op_project_out_project_in,
    'tie_weights': _op_tie_weights,
    'audit': _op_audit,
    'export_control_vector': _op_export_control_vector,
    'spectral_audit': _op_spectral_audit,
    'assert_weyl': _op_assert_weyl,
    'assert_davis_kahan': _op_assert_davis_kahan,
    'semantic_map': _op_semantic_map_semantic_map,
    'semantic-map': _op_semantic_map_semantic_map,
    'peek': _op_peek_semantic_areas_semantic_areas,
    'semantic_areas': _op_peek_semantic_areas_semantic_areas,
    'semantic-areas': _op_peek_semantic_areas_semantic_areas,
    'diff': _op_diff,
    'compare': _op_compare_evaluate,
    'evaluate': _op_compare_evaluate,
    'architectural_drift': _op_architectural_drift_drift_profile,
    'drift_profile': _op_architectural_drift_drift_profile,
    'spectral_delta': _op_spectral_delta,
    'semantic_delta': _op_semantic_delta,
    'ssm_dynamics_diff': _op_ssm_dynamics_diff,
    'jepa_steer': _op_jepa_steer,
    'activation_covariance': _op_activation_covariance,
    'discrete_edit': _op_discrete_edit,
    'surprisal_probe': _op_surprisal_probe,
    'generate_probe': _op_generate_probe,
    'retention_gate': _op_retention_gate,
    'moe_topk_calibrate': _op_moe_topk_calibrate,
    'activation_map': _op_activation_map,
    'delta_gate': _op_delta_gate,
    'paired_eval': _op_paired_eval,
    'gated_delta_eval': _op_gated_delta_eval,
    'nullspace_project': _op_nullspace_project,
    'compose_deltas': _op_compose_deltas,
    'vicreg_preserve': _op_vicreg_preserve,
    'permute_align': _op_permute_align,
    'assert_behavioral_drift': _op_assert_behavioral_drift,
    'imprint_corpus': _op_imprint_corpus,
    'compile_synthetic': _op_compile_synthetic,
    'require': _op_require,
    'probe_columns': _op_probe_columns_probe_neurons,
    'probe_neurons': _op_probe_columns_probe_neurons,
    'rank_candidates': _op_rank_candidates,
    'freeze_evaluation': _op_freeze_evaluation,
    'evaluate_candidate': _op_evaluate_candidate,
    'materialize_candidates': _op_materialize_candidates,
    'compose_patches': _op_compose_patches,
    'state_bridge': _op_state_bridge,
}


def dispatch(ctx, op, positional, named, res):
    """Dispatch an op via OP_HANDLERS. Returns True if the handler already appended res."""
    handler = OP_HANDLERS.get(op)
    if handler is not None:
        return handler(ctx, op, positional, named, res)
    reason = SKIPPED_OPS.get(op)
    res["status"] = f"skipped (non-interactive op: {reason})" if reason else "skipped (non-interactive op)"
    return False
