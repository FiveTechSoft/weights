"""Source-bound affine feature bridge, not a directional or native weight patch."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def binding_check(binding):
    keys={"source_sha256","target_sha256","feature","layer","hook","visit"}
    if not isinstance(binding,dict) or set(binding)!=keys:
        raise ValueError("invalid interface binding")
    for k in ("source_sha256","target_sha256"):
        if not isinstance(binding[k],str) or not re.fullmatch(r"[a-f0-9]{64}",binding[k]):
            raise ValueError("invalid source/target fingerprint")
    if any(not isinstance(binding[k],str) or not binding[k].strip() for k in ("feature","hook")):
        raise ValueError("explicit feature and hook convention required")
    if any(type(binding[k]) is not int or binding[k]<0 for k in ("layer","visit")):
        raise ValueError("invalid physical layer or visit")
    return dict(binding)


def matrix(value):
    a=np.asarray(value)
    if a.ndim!=2 or not all(a.shape) or a.dtype.kind!="f" or not np.isfinite(a).all():
        raise ValueError("finite nonempty floating matrix required")
    return np.ascontiguousarray(a,dtype=np.float64)


def group_key(g):
    if type(g) not in (int,str) or isinstance(g,str) and not g.strip():
        raise ValueError("group identifiers must be integers or nonempty strings")
    return canonical(g).decode("ascii")


def split(groups,train_groups,test_groups,n):
    if len(groups)!=n:
        raise ValueError("group row count mismatch")
    labels=[group_key(g) for g in groups]
    tr=[group_key(g) for g in train_groups]
    te=[group_key(g) for g in test_groups]
    if (not tr or not te or len(set(tr))!=len(tr) or len(set(te))!=len(te)
            or set(tr)&set(te) or set(labels)!=set(tr)|set(te)):
        raise ValueError("groups must be disjoint, unique and cover all rows")
    fit=np.array([i for i,g in enumerate(labels) if g in set(tr)],dtype=np.int64)
    test=np.array([i for i,g in enumerate(labels) if g in set(te)],dtype=np.int64)
    if len(fit)<2 or not len(test):
        raise ValueError("insufficient split rows")
    return fit,test,labels


def solve(x,y,method,reg):
    mx,my=x.mean(0),y.mean(0)
    a,b=x-mx,y-my
    if method=="ridge":
        if a.shape[1]<=len(a):
            w=np.linalg.solve(a.T@a+reg*np.eye(a.shape[1]),a.T@b)
        else:
            w=a.T@np.linalg.solve(a@a.T+reg*np.eye(len(a)),b)
    elif method=="procrustes":
        if a.shape[1]>b.shape[1]:
            raise ValueError("M1 Procrustes requires source dimension <= target dimension")
        u,_,vh=np.linalg.svd(a.T@b,full_matrices=False)
        w=u@vh
    else:
        raise ValueError("unknown alignment method")
    return dict(W=w,b=my-mx@w,source_mean=mx,target_mean=my)


def predict(x,p):
    return x@p["W"]+p["b"]


def metrics(x,y,p):
    centered=y-p["target_mean"]
    estimated=predict(x,p)-p["target_mean"]
    den=float(np.linalg.norm(centered))
    err=float(np.linalg.norm(estimated-centered))
    if not den:
        raise ValueError("zero target variation relative to fit mean")
    norms=np.linalg.norm(centered,axis=1)*np.linalg.norm(estimated,axis=1)
    cos=np.divide(np.sum(centered*estimated,axis=1),norms,out=np.zeros(len(y)),where=norms>0)
    return dict(relative_error=err/den,r2=1-(err/den)**2,mean_cosine=float(cos.mean()),rows=len(x))


def fit_bridge(X,Y,groups,train_groups,test_groups,binding,*,method="ridge",reg_lambda=1e-6,seed=20261202):
    binding=binding_check(binding)
    x,y=matrix(X),matrix(Y)
    if len(x)!=len(y) or method not in ("ridge","procrustes"):
        raise ValueError("paired matrices and supported method required")
    if type(reg_lambda) not in (float,int) or not np.isfinite(reg_lambda) or reg_lambda<=0 or type(seed) is not int or seed<0:
        raise ValueError("invalid regularization or seed")
    tr,te,labels=split(groups,train_groups,test_groups,len(x))
    p=solve(x[tr],y[tr],method,reg_lambda)
    rng=np.random.default_rng(seed)
    perm=rng.permutation(len(tr))
    if np.array_equal(perm,np.arange(len(tr))):
        perm=np.roll(perm,1)
    wrong=solve(x[tr],y[tr][perm],method,reg_lambda)
    w=rng.normal(size=p["W"].shape)
    w*=np.linalg.norm(p["W"])/np.linalg.norm(w)
    random=dict(W=w,b=p["target_mean"]-p["source_mean"]@w,target_mean=p["target_mean"])
    if not all(np.isfinite(v).all() for v in p.values()):
        raise ValueError("nonfinite solution")
    provenance=hashlib.sha256()
    for a in (x,y):
        provenance.update(canonical(list(a.shape)))
        provenance.update(a.astype("<f8",copy=False).tobytes())
    partition=dict(groups=labels,train_groups=[group_key(g) for g in train_groups],
                   test_groups=[group_key(g) for g in test_groups])
    manifest=dict(version=1,binding=binding,method=method,reg_lambda=float(reg_lambda),seed=seed,
                  source_dim=x.shape[1],target_dim=y.shape[1],normalization="raw_centered",
                  anchors_sha256=provenance.hexdigest(),partition_sha256=hashlib.sha256(canonical(partition)).hexdigest())
    report=dict(method=method,train=metrics(x[tr],y[tr],p),test=metrics(x[te],y[te],p),
                wrong=metrics(x[te],y[te],wrong),random=metrics(x[te],y[te],random),
                groups={g:metrics(x[idx],y[idx],p) for g in sorted(set(labels[i] for i in te))
                        for idx in [np.array([i for i in te if labels[i]==g])]},
                train_rows=len(tr),test_rows=len(te),singular_values=np.linalg.svd(p["W"],compute_uv=False).tolist(),
                frobenius_norm=float(np.linalg.norm(p["W"])),random_norm=float(np.linalg.norm(w)),
                gradient_steps=0,behavior_certified=False,weights_written=False)
    if method=="procrustes":
        report["row_orthogonality_error"]=float(np.linalg.norm(p["W"]@p["W"].T-np.eye(x.shape[1])))
    return AffineBridge(p,manifest),report


class AffineBridge:
    def __init__(self,tensors,manifest):
        required={"version","binding","method","reg_lambda","seed","source_dim","target_dim","normalization",
                  "anchors_sha256","partition_sha256"}
        if (not isinstance(manifest,dict) or set(manifest)!=required or type(manifest["version"]) is not int
                or manifest["version"]!=1 or manifest["method"] not in ("ridge","procrustes")
                or manifest["normalization"]!="raw_centered"):
            raise ValueError("invalid affine manifest")
        binding_check(manifest["binding"])
        for k in ("anchors_sha256","partition_sha256"):
            if not isinstance(manifest[k],str) or not re.fullmatch(r"[a-f0-9]{64}",manifest[k]):
                raise ValueError("invalid provenance digest")
        ds,dt=manifest["source_dim"],manifest["target_dim"]
        if (type(ds) is not int or type(dt) is not int or min(ds,dt)<=0
                or type(manifest["seed"]) is not int or manifest["seed"]<0
                or type(manifest["reg_lambda"]) not in (int,float)
                or not np.isfinite(manifest["reg_lambda"]) or manifest["reg_lambda"]<=0):
            raise ValueError("invalid manifest dimensions or fit parameters")
        shapes=dict(W=(ds,dt),b=(dt,),source_mean=(ds,),target_mean=(dt,))
        if set(tensors)!=set(shapes):
            raise ValueError("invalid tensor keys")
        p={}
        for k,shape in shapes.items():
            a=np.asarray(tensors[k])
            if a.shape!=shape or a.dtype!=np.float64 or not np.isfinite(a).all():
                raise ValueError("invalid affine tensor: "+k)
            p[k]=a.copy()
            p[k].flags.writeable=False
        if not np.allclose(p["b"],p["target_mean"]-p["source_mean"]@p["W"],rtol=1e-12,atol=1e-12):
            raise ValueError("inconsistent affine offset")
        if manifest["method"]=="procrustes" and (ds>dt or np.linalg.norm(p["W"]@p["W"].T-np.eye(ds))>1e-10):
            raise ValueError("invalid row isometry")
        self._p=p
        self._manifest=json.loads(canonical(manifest))

    @property
    def manifest(self):
        return json.loads(canonical(self._manifest))

    def apply(self,x,*,binding):
        if binding_check(binding)!=self._manifest["binding"]:
            raise ValueError("interface binding mismatch")
        a=np.asarray(x)
        if a.ndim not in (2,3) or not all(a.shape) or a.shape[-1]!=self._manifest["source_dim"] or a.dtype.kind!="f" or not np.isfinite(a).all():
            raise ValueError("invalid input features")
        y=predict(a.astype(np.float64),self._p)
        if not np.isfinite(y).all():
            raise ValueError("nonfinite bridge output")
        return y

    def save(self,path):
        path=Path(path)
        if path.suffix!=".npz":
            raise ValueError("bridge must be an NPZ")
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            np.savez_compressed(f,**self._p,manifest=np.frombuffer(canonical(self._manifest),dtype=np.uint8))
        return sha_file(path)

    @classmethod
    def load(cls,path,*,expected_sha256,binding):
        path=Path(path)
        before=sha_file(path)
        if before!=expected_sha256:
            raise ValueError("bridge file digest mismatch")
        with np.load(path,allow_pickle=False) as archive:
            if set(archive.files)!={"W","b","source_mean","target_mean","manifest"}:
                raise ValueError("invalid bridge archive")
            raw=archive["manifest"]
            if raw.ndim!=1 or raw.dtype!=np.uint8:
                raise ValueError("invalid bridge manifest bytes")
            manifest=json.loads(raw.tobytes())
            if canonical(manifest)!=raw.tobytes():
                raise ValueError("noncanonical bridge manifest")
            bridge=cls({k:archive[k] for k in ("W","b","source_mean","target_mean")},manifest)
        if sha_file(path)!=before or bridge._manifest["binding"]!=binding_check(binding):
            raise ValueError("bridge changed or interface binding mismatch")
        return bridge
