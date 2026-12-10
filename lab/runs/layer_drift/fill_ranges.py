import gguf,subprocess,sys,re,os
U={'/tmp/mimo.gguf':"https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF/resolve/main/MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf",
   '/tmp/base.gguf':"https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q6_K.gguf"}
pat=re.compile(r'blk\.\d+\.(ssm_beta|ssm_out|ffn_down)\.weight')
R={p:{t.name:t for t in gguf.GGUFReader(p).tensors} for p in U}
names=[n for n in R['/tmp/mimo.gguf'] if pat.match(n) and n in R['/tmp/base.gguf']]
tot=sum(R[p][n].n_bytes for p in U for n in names)
print(len(names),'tensors',tot/1e9,'GB'); 
if len(sys.argv)>1 and sys.argv[1]=='plan': sys.exit()
for p,u in U.items():
    f=open(p,'r+b')
    for n in names:
        t=R[p][n]; a=t.data_offset; b=a+t.n_bytes-1
        f.seek(a)
        if any(f.read(4096)) :
            f.seek(b-4095)
            if any(f.read(4096)): continue
        d=subprocess.run(['curl','-sfL','--retry','3','-r',f'{a}-{b}',u],capture_output=True).stdout
        if len(d)!=t.n_bytes: print('FAIL',p,n,len(d)); continue
        f.seek(a); f.write(d)
    print('done',p,flush=True)
