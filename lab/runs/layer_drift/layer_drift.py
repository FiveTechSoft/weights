import gguf,numpy as np,re,json
A={t.name:t for t in gguf.GGUFReader('/tmp/mimo.gguf').tensors}; B={t.name:t for t in gguf.GGUFReader('/tmp/base.gguf').tensors}
pat=re.compile(r'blk\.(\d+)\.(ssm_beta|ssm_out|ffn_down)\.weight')
L={'Q6_K':(16,32),'Q8_0':(32,127),'F32':None}
def dec(t,i,j):
    if t.tensor_type.name=='F32': return np.asarray(t.data[i:j],dtype=np.float32)
    return gguf.dequantize(t.data[i:j],t.tensor_type).astype(np.float32).reshape(j-i,-1)
def qerr(W,ty):
    if L[ty] is None: return np.zeros(W.shape[0])
    bs,lv=L[ty]; r,c=W.shape; X=np.abs(W[:,:c//bs*bs]).reshape(r,-1,bs)
    s=X.max(2)/lv; return (s/4*bs).sum(1)/(X.sum((1,2))+1e-12)
res=[]
for n in sorted(A,key=lambda k:(int(pat.match(k).group(1)) if pat.match(k) else 0,k)):
    m=pat.match(n)
    if not m or n not in B: continue
    ta,tb=A[n],B[n]; rows=ta.data.shape[0]; d=[];fl=[]
    step=max(256,rows//2048*0+ (1024 if rows>4096 else 4096)) if False else 1024
    for i in range(0,rows,step):
        j=min(i+step,rows); D=dec(ta,i,j); Bb=dec(tb,i,j)
        d.append(np.abs(D-Bb).sum(1)/(np.abs(Bb).sum(1)+1e-12))
        fl.append(np.sqrt(qerr(D,ta.tensor_type.name)**2+qerr(Bb,tb.tensor_type.name)**2))
    d=np.concatenate(d);fl=np.concatenate(fl)
    res.append(dict(layer=int(m.group(1)),kind=m.group(2),tA=ta.tensor_type.name,tB=tb.tensor_type.name,mean=float(d.mean()),floor=float(fl.mean()),excess=float((d-fl).mean()),p99=float(np.percentile(d,99))))
    print(res[-1],flush=True)
json.dump(res,open('/tmp/layer_drift.json','w'))
