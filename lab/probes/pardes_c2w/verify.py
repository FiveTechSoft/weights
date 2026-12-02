"""Verify the two retrospective contracts against exact archived evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import tempfile
import zipfile

from engine.pardes_audit import audit

ARCHIVES = {
    "compact": "5a6432549377daaa8075f84fef87b4d59955182ca5f3fb1d9fa64e6bace25ab8",
    "transport": "c7d33e41c4e20e9fc2a0eb7af6f3ce3e48465a6441b130bcebe708863fbdc7e7",
    "runtime": "fd647919083454101018b6a89f0faaed53e67c13ee367acff6550de1bf2f8ec4",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(z, name):
    return json.loads(z.read(name))


def compact_records(z, report):
    from safetensors.torch import load
    import torch

    single_raw = z.read("compact_A.safetensors")
    all_raw = z.read("compact.safetensors")
    require(sha(single_raw) == report["single_sha256"], "single memory digest")
    require(sha(all_raw) == report["checkpoint_sha256"], "all-arm memory digest")
    single, full = load(single_raw), load(all_raw)
    require(set(single) == {"conv", "bias", "relation", "hidden_A"}, "single keys")
    require(all(torch.equal(v, full[k]) for k, v in single.items()), "single tensor subset")
    require(len(single_raw) == 122312, "memory size")
    require(sum(v.numel() for v in single.values()) == 30506, "parameter count")
    rows = read(z, "unlabeled.json")
    require(len(rows) == len(set(map(tuple, rows))) == 289, "query count")
    comparisons = read(z, "comparisons.json")
    require(len(comparisons) == len({(c["id"], c["arm"]) for c in comparisons}) == 1445,
            "comparison count")
    require(all(c["passed"] is True and c["identical_greedy"] is True for c in comparisons),
            "stored comparison failed")
    return {"comparisons": len(comparisons),
            "max_abs": max(c["max_abs"] for c in comparisons),
            "single_file_bytes": len(single_raw), "parameters": 30506}


def runtime_records(report):
    rows = report["records"]
    require(len(rows) == len({r["row"] for r in rows}) == 289, "runtime rows")
    require(all(r["exact"] is True for r in rows), "runtime equality")
    require(all(type(r["active"]) is bool for r in rows), "runtime activity type")
    active = sum(r["active"] for r in rows)
    require(active == report["active"] == 160, "runtime activity count")
    require(len(rows) - active == report["inactive"] == 129, "runtime inactive count")
    return {"exact": len(rows), "active": active, "inactive": len(rows) - active}


def transport_records(z, report):
    manifest, scores = read(z, "manifest.json"), read(z, "oracle.json")
    require(len(manifest) == len({r["id"] for r in manifest}) == 60, "transport rows")
    require(set(scores) == {"A", "B"}, "transport worlds")
    ids = {r["id"] for r in manifest}
    gates, ranks, count = {}, {}, 0
    for w, arms in scores.items():
        require(set(arms) == {"base", "teacher", "transported", "neutral", "wrong", "random"},
                "transport arms")
        ranks[w] = {}
        for arm, records in arms.items():
            require(set(records) == ids, "transport record IDs")
            count += len(records)
            for row in manifest:
                s = records[row["id"]]
                require(s["correct"] is (s["prediction"] == row["labels"][w]),
                        "transport label mismatch")
            for family, n in (("fit", 40), ("unseen", 20)):
                rr = [r["id"] for r in manifest if r["family"] == family]
                require(len(rr) == n, "transport split")
                hits = sum(records[i]["correct"] for i in rr)
                margin = statistics.median(records[i]["margin"] - arms["base"][i]["margin"] for i in rr)
                m = report["metrics"][w][arm][family]
                require(hits == m["hits"] and abs(margin - m["median_margin_delta"]) < 1e-10,
                        "transport metric mismatch")
                if family == "unseen":
                    ranks[w][arm] = statistics.median(records[i]["rank"] for i in rr)
        metric = report["metrics"][w]
        t = metric["transported"]
        gates[w + "_fit"] = t["fit"]["hits"] >= 36
        gates[w + "_unseen"] = t["unseen"]["hits"] >= 14
        gates[w + "_margin"] = t["unseen"]["median_margin_delta"] > 0
        for arm in ("base", "neutral", "wrong", "random"):
            gates[w + "_vs_" + arm] = t["unseen"]["hits"] - metric[arm]["unseen"]["hits"] >= 10
    require(count == 720 and gates == report["gates"] and sum(gates.values()) == 2,
            "transport gate parity")
    return {"records": count, "gates_passed": sum(gates.values()), "gates_total": len(gates),
            "unseen_median_ranks": ranks}


def run(paths):
    reports, details = {}, {}
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="pardes-c2w-") as tmp:
        tmp = Path(tmp)
        for name, digest in ARCHIVES.items():
            raw = paths[name].read_bytes()
            require(sha(raw) == digest, f"{name} archive digest")
            with zipfile.ZipFile(paths[name]) as z:
                (tmp / (name + ".json")).write_bytes(z.read("report.json"))
                report = read(z, "report.json")
                reports[name] = report
                if name == "compact":
                    details[name] = compact_records(z, report)
                elif name == "runtime":
                    details[name] = runtime_records(report)
                else:
                    details[name] = transport_records(z, report)
        require(reports["runtime"]["memory_sha256"] == reports["compact"]["single_sha256"],
                "cross-report memory identity")
        result = {}
        for name, expected in (("compact30", "PASS"), ("transport", "FAIL")):
            file = name + "-contract.json"
            shutil.copyfile(root / file, tmp / file)
            report = audit(tmp / file)
            require(report["status"] == expected, "audit verdict mismatch")
            require(all(v["verified"] for v in report["evidence"].values()), "report digest mismatch")
            require(not report["policy_pin_verified"] and not report["patch_authorized"],
                    "retrospective scope violated")
            result[name] = report
    return {"audits": result, "record_checks": details, "new_model_inference": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ARCHIVES:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(vars(args)), indent=2, allow_nan=False))
