"""Discovery-only compilation into existing SwiGLU units of a frozen causal decoder."""

import itertools
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F

from engine.pretrained_decoder import Decoder
from engine.native_distribution import paired_metrics, passes
from engine.repair_bundle import write_bundle
from engine import repair_patch
from engine.verified_model import Examples, distinct, read_json
from engine.wsplpatch import sha256_file


def affine_law(rows, labels):
    m = len(labels)
    if not 3 <= m <= 8 or len(set(labels)) != m:
        raise ValueError("expected 3..8 distinct output tokens")
    facts = []
    for row in rows:
        a, b = row["operands"]
        if any(type(v) is not int or not 0 <= v < m for v in (a, b)):
            raise ValueError("operand outside declared domain")
        facts.append((a, b, labels.index(row["target"])))
    laws = [
        law
        for law in itertools.product(range(m), repeat=3)
        if all((law[0] * a + law[1] * b + law[2]) % m == y for a, b, y in facts)
    ]
    if len(laws) != 1 or not all(laws[0][:2]):
        raise ValueError("observations must identify a unique two-operand affine law")
    return laws[0]


def validate_modular(cfg, law=None):
    labels = cfg["output_tokens"]
    if law is None:
        law = affine_law(cfg["discovery"], labels)
    m = len(labels)
    known = {tuple(row["operands"]) for row in cfg["discovery"]}
    for split, familiar in (("heldout", False), ("familiar", True)):
        seen = set()
        for row in cfg[split]:
            a, b = row["operands"]
            if any(type(v) is not int or not 0 <= v < m for v in (a, b)):
                raise ValueError("invalid acceptance operands")
            if ((a, b) in known) != familiar or row["target"] != labels[(law[0] * a + law[1] * b + law[2]) % m]:
                raise ValueError("wrong semantic split or inconsistent answer")
            seen.add((a, b))
        required = known if familiar else set(itertools.product(range(m), repeat=2)) - known
        if not required or required != seen:
            raise ValueError("incomplete pair coverage")
    return law


def operand_baselines(cfg):
    """Learn a majority answer for each symbol solely from discovery, fixing ties by token ID."""
    results = {}
    for axis in (0, 1):
        counts = defaultdict(Counter)
        for row in cfg["discovery"]:
            counts[row["operands"][axis]][row["target"]] += 1
        majority = {v: min(c, key=lambda token: (-c[token], token)) for v, c in counts.items()}
        rows = cfg["heldout"] + cfg["familiar"]
        correct = sum(majority.get(r["operands"][axis]) == r["target"] for r in rows)
        results[("left", "right")[axis]] = dict(correct=correct, total=len(rows), accuracy=correct / len(rows))
    return results


class Units:
    def __init__(self, rt, indices):
        self.mlp = rt.mlp
        self.index = indices.to(rt.device)
        self.names = ("gate_proj", "up_proj", "down_proj")
        self.original = [
            m.weight.detach().index_select(axis, self.index).cpu()
            for m, axis in zip((self.mlp.gate_proj, self.mlp.up_proj, self.mlp.down_proj), (0, 0, 1))
        ]

    def install(self, values):
        for name, axis, t in zip(self.names, (0, 0, 1), values):
            w = getattr(self.mlp, name).weight
            w.index_copy_(axis, self.index, t.to(w))

    def placebo(self, values, rng, dtype):
        down = self.original[-1].float()
        change = values[-1] - down
        noise = torch.randn(down.shape, generator=rng)
        noise *= change.norm(dim=0) / noise.norm(dim=0).clamp_min(1e-20)
        randomized = (down + noise).to(dtype).float()
        ratio = (randomized - down).norm() / change.norm().clamp_min(1e-20)
        if not 0.99 <= ratio <= 1.01:
            raise ValueError("random native column displacement has wrong norm")
        return [*values[:2], randomized]


def select_units(impact, count, reserved=()):
    """Deterministic low-impact allocation without reusing earlier native units."""
    if impact.ndim != 1 or not torch.isfinite(impact).all() or count < 1:
        raise ValueError("invalid unit impact or count")
    reserved = tuple(reserved)
    if len(set(reserved)) != len(reserved) or any(type(i) is not int or not 0 <= i < len(impact) for i in reserved):
        raise ValueError("invalid reserved units")
    if len(impact) - len(reserved) < count:
        raise ValueError("not enough unreserved native units")
    mask = torch.ones(len(impact), dtype=torch.bool, device=impact.device)
    if reserved:
        mask[list(reserved)] = False
    order = impact.argsort(stable=True)
    return order[mask[order]][:count]


def ridge(design, response, strength):
    # Dual form for few examples and thousands of hidden dimensions.
    if design.shape[0] > design.shape[1]:
        gram = design.T @ design
        # Same regularization scale as the dual formulation.
        gram.diagonal().add_(strength * design.square().sum().div(design.shape[0]).clamp_min(1e-9))
        return torch.linalg.solve(gram, design.T @ response)
    gram = design @ design.T
    gram.diagonal().add_(strength * gram.diagonal().mean().clamp_min(1e-9))
    return design.T @ torch.linalg.solve(gram, response)


def ordered_operands(examples, rows):
    lookup = {tuple(r["ids"]): r["operands"] for r in rows}
    return torch.tensor([lookup[tuple(seq)] for batch, _ in examples.batches for seq in batch.tolist()])


def proposals(rt, cache, screen, ordered, cfg, law):
    x, neg = cache["input"].double(), screen["input"].double()
    design = torch.cat([x, neg])
    labels = cfg["output_tokens"] if law else list(set(r["target"] for r in cfg["discovery"]))
    if not law and len(labels) != 1:
        raise ValueError("native conditional repair needs a single discovery target")
    m = len(labels)
    targets = torch.ones(len(x), 1, dtype=torch.double)
    if law:
        targets = torch.cat([F.one_hot(ordered[:, i], m) for i in (0, 1)], 1).double()
    wanted = torch.cat([targets, torch.zeros(len(neg), targets.shape[1], dtype=torch.double)])
    wanted = torch.cat([wanted, torch.ones(len(design), 1, dtype=torch.double)], 1)
    words = (
        labels
        if not law
        else [labels[(law[0] * a + law[1] * b + law[2]) % m] for a, b in itertools.product(range(m), repeat=2)]
    )
    directions = rt.head.weight[torch.tensor(words, device=rt.device)].float().cpu()
    directions = F.normalize(directions, dim=1)
    amplitude = cache["residual"].norm(dim=1).median().item()
    negative_weights = cfg.get("negative_weights", [1.0])
    if not negative_weights or any(not 1 <= w <= 64 for w in negative_weights):
        raise ValueError("invalid negative weights")
    penalties = cfg.get("ridge_penalties", [0.0001, 0.01, 0.1])
    if not penalties or any(not 0 < p <= 10 for p in penalties):
        raise ValueError("invalid ridge penalties")
    for penalty, neg_weight in itertools.product(penalties, negative_weights):
        scales = torch.ones(len(design), 1, dtype=torch.double)
        scales[len(x):] = neg_weight ** .5
        fitted = ridge(design * scales, wanted * scales, penalty)
        const = fitted[:, -1]
        for cutoff in (1.15, 1.35, 1.55) if law else (0.45, 0.7, 0.9):
            scores = (
                [fitted[:, 0]]
                if not law
                else [fitted[:, a] + fitted[:, m + b] for a, b in itertools.product(range(m), repeat=2)]
            )
            domain = fitted[:, :m].sum(1) if law else fitted[:, 0]
            for guard in cfg.get("domain_guards", [0.]):
                if not 0 <= guard <= 4:
                    raise ValueError("invalid domain guard")
                gate = 24 * (torch.stack(scores) - cutoff * const + guard * (domain - const))
                up = (domain if cfg.get("domain_gate", False) else const).expand_as(gate)
                for strength in (0.1, 0.3, 1.0, 3.0):
                    if strength < cfg.get("min_strength", 0):
                        continue
                    down = strength * amplitude * directions.T / (24 * (2 - cutoff if law else 1 - cutoff))
                    yield ([v.to(rt.dtype).float() for v in (gate, up, down)],
                           dict(ridge=penalty, cutoff=cutoff, strength=strength, negative_weight=neg_weight, guard=guard))



def screen_logits(rt, cache, units, values, readout):
    gate, up, down = values
    x = cache["input"]
    z = F.silu(x @ gate.T) * (x @ up.T)
    old = cache["activations"][:, units.index.cpu()]
    residual = cache["residual"] - old @ units.original[-1].float().T + z @ down.T
    normalized = rt.norm(residual.to(device=rt.device, dtype=rt.dtype)).float().cpu()
    displacement = (residual - cache["residual"]).square().mean().sqrt().item()
    return normalized @ readout.T, displacement


def screen_predict(rt, cache, units, values, vocabulary, readout):
    logits, displacement = screen_logits(rt, cache, units, values, readout)
    return vocabulary[logits.argmax(-1)], displacement


@torch.inference_mode()
def run(source, spec, stage, budgets, modular=True, *, reserved_units=(), prior_discovery=()):
    cfg = read_json(spec)
    # Previous discovery examples are screening constraints, never previous sealed labels.
    prior_keys = {tuple(row["ids"]) for row in prior_discovery}
    if len(prior_keys) != len(prior_discovery):
        raise ValueError("duplicate prior discovery prompts")
    cfg["preservation"] = cfg["preservation"] + list(prior_discovery)
    if cfg.get("method", "native_gate") != "native_gate":
        raise ValueError("Hugging Face repair supports method=native_gate")
    tolerance = cfg.get("max_preservation_loss", 0.02)
    if isinstance(tolerance, bool) or not 0 <= tolerance <= 1:
        raise ValueError("invalid preservation tolerance")
    law = affine_law(cfg["discovery"], cfg["output_tokens"]) if modular else None
    device = cfg.get("device", "cpu")
    rt = Decoder(source, device)
    splits = {
        s: Examples(cfg[s], rt.config)
        for s in ["discovery", "preservation", "heldout", "sealed_preservation"] + (["familiar"] if modular else [])
    }
    for name in ("selection", "selection_preservation"):
        if name in cfg:
            if "probabilistic_preservation" not in cfg:
                raise ValueError("selection splits require probabilistic preservation")
            splits[name] = Examples(cfg[name], rt.config)
    distinct(splits.values())
    if "selection" in splits and modular:
        known = {tuple(row["operands"]) for row in cfg["discovery"]}
        if any(tuple(row["operands"]) not in known or row["target"] != cfg["output_tokens"][(law[0]*row["operands"][0]+law[1]*row["operands"][1]+law[2])%len(cfg["output_tokens"])] for row in cfg["selection"]):
            raise ValueError("selection task must use only discovery pairs and correct labels")
    if modular and any(
        type(token) is not int or not 0 <= token < rt.config.vocab_size for token in cfg["output_tokens"]
    ):
        raise ValueError("invalid output token")
    if modular and len(cfg["output_tokens"]) ** 2 > rt.mlp.up_proj.out_features:
        raise ValueError("not enough native MLP units for this modulus")
    x = rt.cache(splits["discovery"])
    ctrl = rt.cache(splits["preservation"])
    if not (ctrl["pred"] == ctrl["labels"]).any():
        raise ValueError("no correctly predicted screening controls")
    count = len(cfg["output_tokens"]) ** 2 if modular else 1
    impact = ctrl["activations"].square().mean(0).sqrt()
    # Norms in chunks to avoid a full float32 copy of the 9B projection.
    impact *= torch.cat([w.float().norm(dim=0).cpu() for w in rt.mlp.down_proj.weight.split(256, dim=1)])
    indices = select_units(impact, count, reserved_units)
    units = Units(rt, indices)
    prior_mask = torch.tensor(
        [tuple(seq) in prior_keys for batch, _ in splits["preservation"].batches for seq in batch.tolist()],
        dtype=torch.bool,
    )
    prior_hits = prior_mask & (ctrl["pred"] == ctrl["labels"])
    ordered = ordered_operands(splits["discovery"], cfg["discovery"]) if modular else None
    selection = rt.cache(splits["selection"]) if "selection" in splits else None
    validation = rt.cache(splits["selection_preservation"]) if "selection_preservation" in splits else None
    caches = [c for c in (x, ctrl, selection, validation) if c is not None]
    vocab = torch.cat([t for c in caches for t in (c["top"].flatten(), c["labels"])]).unique()
    readout = rt.head.weight[vocab.to(rt.device)].float().cpu()
    baseline = (x["pred"] == x["labels"]).float().mean().item()
    root_hash = repair_patch.model_id(source)
    report = dict(
        passed=False,
        source_sha256=root_hash,
        spec_sha256=sha256_file(spec),
        method="compile_affine_mod" if modular else "native_gate",
        seed=7349,
        base_discovery=baseline,
        selected_units=units.index.tolist(),
        reserved_units=sorted(reserved_units),
        prior_discovery_hits=int(prior_hits.sum()),
        candidates=[],
    )
    minimum, margin = (0.90, 0.20) if modular else (0.0, 0.05)
    best = None
    probability = cfg.get("probabilistic_preservation")
    shortlist = []
    if probability is not None:
        if set(probability) != {"screen", "sealed", "shortlist"} or type(probability["shortlist"]) is not int or not 1 <= probability["shortlist"] <= 8:
            raise ValueError("invalid probabilistic preservation configuration")
        # Validate thresholds before candidate generation.
        zero = dict(mean_kl=0., p95_kl=0., delta_nll=0.)
        for phase in ("screen", "sealed"):
            passes(zero, probability[phase])
        def logp(runtime, cache):
            return F.log_softmax(runtime.norm(cache["residual"].to(device=runtime.device, dtype=runtime.dtype)).float().cpu() @ readout.T, dim=-1)
        base_logp = logp(rt, ctrl)
        validation_logp = logp(rt, validation) if validation is not None else None
    for values, params in proposals(rt, x, ctrl, ordered, cfg, law):
        rng = torch.Generator().manual_seed(7349)
        random = units.placebo(values, rng, rt.dtype)
        pred, _ = screen_predict(rt, x, units, values, vocab, readout)
        placebo, _ = screen_predict(rt, x, units, random, vocab, readout)
        control_logits, disturbance = screen_logits(rt, ctrl, units, values, readout)
        control = vocab[control_logits.argmax(-1)]
        accuracy = (pred == x["labels"]).float().mean().item()
        placebo_acc = (placebo == x["labels"]).float().mean().item()
        loss = ((ctrl["pred"] == ctrl["labels"]) & (control != ctrl["labels"])).float().mean().item()
        gap = accuracy - max(baseline, placebo_acc)
        lost_prior = int((prior_hits & (control != ctrl["labels"])).sum())
        eligible = accuracy >= minimum and gap >= margin and loss <= tolerance and lost_prior == 0
        report["candidates"].append(
            dict(
                **params,
                accuracy=accuracy,
                placebo=placebo_acc,
                control_loss=loss,
                lost_prior_discovery=lost_prior,
                control_rms=disturbance,
                eligible=eligible,
            )
        )
        key = (accuracy, -loss, -disturbance if cfg.get("domain_gate", False) else 0, gap, -params["strength"])
        if probability is not None:
            # Conditional KL on the screening vocabulary is only a ranking proxy.
            # Exact full-vocabulary KL is checked separately below.
            proxy = float((base_logp.exp() * (base_logp - F.log_softmax(control_logits, -1))).sum(-1).mean().clamp_min(0))
            report["candidates"][-1]["conditional_screen_kl"] = proxy
            validation_proxy = proxy
            select_acc = accuracy
            if selection is not None:
                select_pred, _ = screen_predict(rt, selection, units, values, vocab, readout)
                select_acc = float((select_pred == selection["labels"]).float().mean())
                eligible &= select_acc >= minimum
            if validation is not None:
                logits, _ = screen_logits(rt, validation, units, values, readout)
                lp = F.log_softmax(logits, -1)
                divergence = (validation_logp.exp()*(validation_logp-lp)).sum(-1).clamp_min(0)
                validation_proxy = float(divergence.mean())
                validation_loss = float(((validation["pred"] == validation["labels"]) & (vocab[logits.argmax(-1)] != validation["labels"])).float().mean())
                eligible &= validation_loss <= tolerance
                report["candidates"][-1]["validation_proxy_kl"] = validation_proxy
                report["candidates"][-1]["validation_loss"] = validation_loss
            report["candidates"][-1]["selection_accuracy"] = select_acc
            report["candidates"][-1]["eligible"] = eligible
            if eligible:
                key = (-max(proxy, validation_proxy), min(accuracy, select_acc), -loss, -disturbance, gap, -params["strength"]) if validation is not None else (accuracy, -proxy, -loss, -disturbance, gap, -params["strength"])
                shortlist.append((key, values, random, params))
                shortlist.sort(key=lambda t: t[0], reverse=True)
                del shortlist[probability["shortlist"]:]
        elif eligible and (best is None or key > best[0]):
            best = key, values, random, params
    if probability is not None:
        report["exact_screen"] = []
        for candidate in shortlist:
            _, values, _, params = candidate
            metrics = paired_metrics(rt, units, values, splits["preservation"])
            ok = passes(metrics, probability["screen"]) and metrics["lost_original_hits"] / metrics["total"] <= tolerance
            record = dict(params=params, metrics=metrics, passed=ok)
            if ok and "selection_preservation" in splits:
                independent = paired_metrics(rt, units, values, splits["selection_preservation"])
                ok &= passes(independent, probability["screen"]) and independent["lost_original_hits"]/independent["total"] <= tolerance
                record.update(validation=independent, passed=ok)
            if ok and "selection" in splits:
                try:
                    units.install(values)
                    score = splits["selection"].measure(rt)
                finally:
                    units.install(units.original)
                ok &= score["accuracy"] >= minimum
                record.update(selection=score, passed=ok)
            report["exact_screen"].append(record)
            if ok:
                best = candidate
                break
    if best is None:
        report["reason"] = "no discovery candidate passed"
        return report
    _, values, random, params = best
    report["selected"] = params
    if law:
        validate_modular(cfg, law)
        report["law"] = list(law)
        report["distinct_pairs"] = {
            k: len({tuple(r["operands"]) for r in cfg[k]}) for k in ("discovery", "heldout", "familiar")
        }
        report["single_operand"] = operand_baselines(cfg)
    task_names = ["heldout", "familiar"] if modular else ["heldout"]
    controls = splits["sealed_preservation"]
    base_hits = {k: splits[k].hits(rt) for k in task_names}
    original_controls = controls.hits(rt)
    if not original_controls:
        raise ValueError("no correct sealed controls")
    units.install(random)
    placebo_hits = {k: splits[k].hits(rt) for k in task_names}
    units.install(values)
    weights = {rt.prefix + "." + n + ".weight": getattr(rt.mlp, n).weight for n in units.names}
    files = repair_patch.export(source, weights, stage / "patches", cfg.get("name", "native-edit"))
    destination = stage / "model"
    repair_patch.clone_model(source, destination)
    session = repair_patch.PatchSession(source, destination, budgets)
    report["edits"] = [session.apply(stage / f) for f in files]
    orig, indices = units.original, units.index.cpu()
    del rt, weights, units
    reloaded = Decoder(destination, device)
    hits = {k: splits[k].hits(reloaded) for k in task_names}
    retained = original_controls & controls.hits(reloaded)
    # Verify real full-vocabulary predictions, not only the screening approximation.
    prior_before = {tuple(seq) for batch, _ in splits["preservation"].batches for seq in batch.tolist()
                    if tuple(seq) in prior_keys}
    prior_expected = {tuple(seq) for seq, hit in zip(
        [seq for batch, _ in splits["preservation"].batches for seq in batch.tolist()], prior_hits.tolist()) if hit}
    prior_retained = prior_expected & splits["preservation"].hits(reloaded) if prior_expected else set()
    report["prior_discovery_retained"] = len(prior_retained)
    report["prior_discovery_total"] = len(prior_before)
    # Causal removal in the reloaded native model. The model file stays intact.
    accepted_values = Units(reloaded, indices).original if probability is not None else None
    Units(reloaded, indices).install(orig)
    if probability is not None:
        metrics = paired_metrics(reloaded, Units(reloaded, indices), accepted_values, controls)
        report["sealed_distribution"] = metrics
        report["distribution_passed"] = passes(metrics, probability["sealed"])
    removed = {k: splits[k].hits(reloaded) for k in task_names}
    passed = ((len(original_controls) - len(retained)) / len(controls.prompts) <= tolerance
              and prior_retained == prior_expected
              and report.get("distribution_passed", True))
    report["tasks"] = {}
    for k in task_names:
        scored = {
            arm: splits[k].counts(h[k])
            for arm, h in (("base", base_hits), ("candidate", hits), ("placebo", placebo_hits), ("ablated", removed))
        }
        row = scored["candidate"]["accuracy"]
        passed &= (
            row >= minimum
            and row - max(scored[a]["accuracy"] for a in ("base", "placebo", "ablated")) + 1e-12 >= margin
            and base_hits[k] == removed[k]
        )
        report["tasks"][k] = scored
    if "min_format_accuracy" in cfg:
        floor = cfg["min_format_accuracy"]
        if isinstance(floor, bool) or not 0 < floor <= 1:
            raise ValueError("invalid format accuracy floor")
        report["formats"] = {}
        for k in task_names:
            groups = defaultdict(set)
            for row in cfg[k]:
                if not isinstance(row.get("format"), str) or not row["format"]:
                    raise ValueError("all acceptance rows need format labels")
                groups[row["format"]].add(tuple(row["ids"]))
            for name, keys in groups.items():
                scores = {arm: len(keys & h[k]) / len(keys) for arm, h in (
                    ("base", base_hits), ("candidate", hits), ("placebo", placebo_hits), ("ablated", removed))}
                ok = scores["candidate"] >= floor and scores["candidate"] - max(
                    scores[a] for a in ("base", "placebo", "ablated")) + 1e-12 >= margin
                report["formats"][k + ":" + name] = dict(total=len(keys), **scores, passed=ok)
                passed &= ok
    report.update(
        passed=passed,
        preservation_before=controls.counts(original_controls),
        preservation_after=controls.counts(retained),
    )
    if passed:
        report["model_sha256"] = repair_patch.model_id(destination)
        write_bundle(stage, root_hash, cfg, files, minimum, margin, report["tasks"], hits)
    return report
