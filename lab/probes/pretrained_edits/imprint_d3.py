"""Fixed D3 cohort and relation-centroid intervention, no model writes."""
from collections import Counter, defaultdict
import hashlib
import json

import numpy as np

from lab.probes.pretrained_edits import imprint_real_pilot as p

CASE_SHA = "1703f356eb9985e3dc92501985fd6c294c31c64afda8337cf51b7bfd45df7eee"
PERM_SHA = "c799f0bf82f42a368c2418e7fcdb875c2120716dd9a0d395d35c8fe5236d6cd4"
CAL_SHA = "fe361f0f93be5d04e4ecf70d7db7986bf2a7f76a2dd07297619193a39f9fa1fb"
RELATIONS = ("P37","P27","P937","P108","P178","P30","P159")


def sha(values):
    return hashlib.sha256(json.dumps(values,separators=(",",":")).encode()).hexdigest()


def cohort(rows,pd,pr,excluded):
    groups, counts = defaultdict(list), defaultdict(Counter)
    for i,row in enumerate(rows):
        r,label = row["relation"],row["labels"][1]
        if (i not in excluded and r in p.V2_TARGET_REL and pd[i]==row["labels"][0]
                and pr[i]!=label and counts[r][label]<5):
            groups[r].append(i)
            counts[r][label]+=1
    relations = sorted((r for r,g in groups.items() if len(g)>=10),key=lambda r:(p.digest(r),r))
    if tuple(relations)!=RELATIONS:
        raise ValueError("D3 relation identity mismatch")
    selected = [groups[r][j] for j in range(10) for r in relations]
    if sha([rows[i]["case_id"] for i in selected])!=CASE_SHA:
        raise ValueError("D3 case identity mismatch")
    permutation = list(range(70))
    for r in relations:
        ix = sorted([j for j,i in enumerate(selected) if rows[i]["relation"]==r],
                    key=lambda j:(rows[selected[j]]["labels"][1],selected[j]))
        for j,k in zip(ix,ix[5:]+ix[:5]):
            permutation[j]=k
    if (sha(permutation)!=PERM_SHA or sorted(permutation)!=list(range(70))
            or any(rows[i]["labels"][1]==rows[selected[j]]["labels"][1]
                   or rows[i]["relation"]!=rows[selected[j]]["relation"]
                   for i,j in zip(selected,permutation))):
        raise ValueError("D3 control identity/collision mismatch")
    unavailable = set(excluded)|set(selected)
    calibration = [i for r in relations for i in [
        i for i,row in enumerate(rows) if i not in unavailable and row["relation"]==r
        and pd[i]==row["labels"][0] and pr[i]==row["labels"][1]][:7]]
    if len(calibration)!=49 or sha([rows[i]["case_id"] for i in calibration])!=CAL_SHA:
        raise ValueError("D3 calibration identity mismatch")
    return selected,calibration,np.asarray(permutation,dtype=np.int64)


def relation_targets(mapped, mapped_cal, recipient_cal, relations, cal_relations, permutation):
    """Return fixed targets; actual replacement is restricted to the map image."""
    t,a,b = (np.asarray(x,dtype=np.float64) for x in (mapped,mapped_cal,recipient_cal))
    ix = np.asarray(permutation)
    if (t.ndim!=2 or a.ndim!=2 or a.shape!=b.shape or t.shape[1]!=a.shape[1]
            or len(t)!=len(relations) or len(a)!=len(cal_relations)
            or ix.shape!=(len(t),) or not np.issubdtype(ix.dtype,np.integer)
            or sorted(ix.tolist())!=list(range(len(t)))
            or any(relations[i]!=relations[j] or i==j for i,j in enumerate(ix))
            or not all(np.isfinite(x).all() for x in (t,a,b))):
        raise ValueError("invalid D3 target geometry")
    mu_a,mu_b = np.empty_like(t),np.empty_like(t)
    rr,cr = np.asarray(relations),np.asarray(cal_relations)
    for rel in set(relations):
        mask = cr==rel
        if not mask.any():
            raise ValueError("missing relation calibration")
        mu_a[rr==rel] = a[mask].mean(0)
        mu_b[rr==rel] = b[mask].mean(0)
    centered = mu_b+(t-mu_a)
    return dict(centered_aligned=centered,centered_shuffled=centered[ix],
                recipient_mean=mu_b,uncentered_aligned=t,uncentered_shuffled=t[ix])
