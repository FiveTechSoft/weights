"""PaRDeS-inspired evidence aggregation, not a proof of semantic equivalence.

Checks pinned report bytes against explicit scalar criteria. Neither hashes nor
caller-supplied metrics establish evaluator trust, preregistration chronology,
or permission to write a model. No model weights or evidence files are modified.
"""
import hashlib
import json
import math
from pathlib import Path
import re

LEVELS = ("letter", "allegory", "moral", "anagogy")
OPS = {"eq", "ge", "le"}


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"nonfinite JSON constant: {value}")


def _decode(raw):
    return json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _scalar(value):
    return (type(value) in (str, bool, int)
            or (type(value) is float and math.isfinite(value)))


def _number(value):
    return type(value) in (int, float) and _scalar(value)


def read_contract(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    spec = _decode(raw)
    if not isinstance(spec, dict) or set(spec) != {"version", "intent", "scope", "reports", "levels"}:
        raise ValueError("invalid contract fields")
    if type(spec["version"]) is not int or spec["version"] != 1:
        raise ValueError("unsupported contract version")
    if any(not isinstance(spec[k], str) or not spec[k].strip() for k in ("intent", "scope")):
        raise ValueError("explicit intent and scope required")
    reports = spec["reports"]
    if not isinstance(reports, dict) or not reports:
        raise ValueError("pinned evidence required")
    paths = {}
    for name, record in reports.items():
        if (not name or not isinstance(record, dict) or set(record) != {"file", "sha256"}
                or not isinstance(record["file"], str) or not record["file"]
                or not isinstance(record["sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])):
            raise ValueError("invalid evidence entry")
        rel = Path(record["file"])
        target = (path.parent / rel).resolve()
        if rel.is_absolute() or path.parent not in target.parents or target == path:
            raise ValueError("evidence must be a separate file inside the contract directory")
        paths[name] = target
    levels = spec["levels"]
    if not isinstance(levels, dict) or set(levels) != set(LEVELS):
        raise ValueError("all four levels required")
    used = set()
    for level in LEVELS:
        checks = levels[level]
        if not isinstance(checks, list) or not checks:
            raise ValueError(f"empty level: {level}")
        names = set()
        for check in checks:
            if not isinstance(check, dict) or set(check) != {"id", "report", "path", "op", "value"}:
                raise ValueError("invalid check fields")
            name, report, keys, op, expected = (check[k] for k in ("id","report","path","op","value"))
            if (not isinstance(name,str) or not name.strip() or name in names
                    or not isinstance(report,str) or report not in reports
                    or not isinstance(keys,list) or not keys
                    or any(not isinstance(k,str) or not k for k in keys)
                    or not isinstance(op,str) or op not in OPS or not _scalar(expected)
                    or (op != "eq" and not _number(expected))):
                raise ValueError(f"invalid check in {level}")
            names.add(name)
            used.add(report)
    if used != set(reports):
        raise ValueError("unused evidence report")
    return spec, paths, _sha(raw)


def _lookup(report, keys):
    value = report
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise ValueError("metric path missing")
        value = value[key]
    if not _scalar(value):
        raise ValueError("metric must be a finite JSON scalar")
    return value


def _compare(actual, op, expected):
    if op == "eq":
        if _number(actual) and _number(expected):
            return actual == expected
        if type(actual) is not type(expected):
            raise ValueError("metric type mismatch")
        return actual == expected
    if not _number(actual):
        raise ValueError("numeric metric required")
    return actual >= expected if op == "ge" else actual <= expected


def policy_digest(spec):
    """Bind the intended criteria independently of not-yet-produced report bytes."""
    policy = dict(spec, reports={k: {"file": v["file"]} for k, v in spec["reports"].items()})
    return _sha(json.dumps(policy, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                           allow_nan=False).encode("ascii"))


def verify_policy(spec, expected=None):
    actual = policy_digest(spec)
    if expected is not None and (not isinstance(expected, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected) or actual != expected):
        raise ValueError("intent policy digest mismatch")
    return actual


def audit(path, *, expected_policy_sha256=None):
    return audit_contract(*read_contract(path), expected_policy_sha256=expected_policy_sha256)


def audit_contract(spec, paths, contract_sha, *, expected_policy_sha256=None):
    """Use exactly the contract snapshot whose report paths were validated."""
    policy_sha = verify_policy(spec, expected_policy_sha256)
    evidence, provenance, errors = {}, {}, {}
    for name, file in paths.items():
        expected = spec["reports"][name]["sha256"]
        provenance[name] = {"expected_sha256": expected, "verified": False}
        try:
            raw = file.read_bytes()
            actual = _sha(raw)
            provenance[name]["actual_sha256"] = actual
            if actual != expected:
                raise ValueError("evidence digest mismatch")
            evidence[name] = _decode(raw)
            provenance[name]["verified"] = True
        except (OSError, ValueError, UnicodeError) as exc:
            errors[name] = str(exc)
    levels = {}
    for level in LEVELS:
        rows = []
        for check in spec["levels"][level]:
            row = dict(check)
            try:
                if check["report"] in errors:
                    raise ValueError(errors[check["report"]])
                actual = _lookup(evidence[check["report"]], check["path"])
                row["actual"] = actual
                row["status"] = "PASS" if _compare(actual, check["op"], check["value"]) else "FAIL"
            except ValueError as exc:
                row.update(status="INCONCLUSIVE", reason=str(exc))
            rows.append(row)
        levels[level] = {"status": _verdict(rows), "checks": rows}
    verdict = _verdict(list(levels.values()))
    return dict(status=verdict, contract_sha256=contract_sha, intent=spec["intent"],
                scope=spec["scope"], evidence=provenance, levels=levels,
                policy_sha256=policy_sha, policy_pin_verified=expected_policy_sha256 is not None,
                weights_written=False, patch_authorized=False, behavior_certified=False,
                interpretation="pinned report criteria only; evaluator provenance, chronology and generalization not certified")


def _verdict(rows):
    if any(r["status"] == "INCONCLUSIVE" for r in rows):
        return "INCONCLUSIVE"
    return "FAIL" if any(r["status"] == "FAIL" for r in rows) else "PASS"
