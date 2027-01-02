import json, glob, re, subprocess, os, sys, time
base=os.path.expanduser("~/workspace/weights-improvement/lateral-wsplang-nombre2-20270102")
sha="b523db118e3afdbc3c9a99b9f1b2ea1fb3f01f19"
paths=set()
for f in sorted(glob.glob(f"{base}/orig/search[0-9]*.json")):
    d=json.load(open(f)); items=json.loads(d["result"]["content"][0]["text"])["items"]
    paths.update(i["path"] for i in items)
def live(p):
    if p.startswith(("laterales/","docs/libro/","lab/")): return False
    if p in ("roadmap.md","CHANGELOG.md","predictions.md"): return False
    if re.match(r"docs/wsplang_0\.",p): return False
    return True
L=sorted(p for p in paths if live(p))
print("live",len(L))
fails=[]
for i,p in enumerate(L):
    dest=os.path.join(base,"orig-tree",p)
    if os.path.exists(dest) and os.path.getsize(dest)>0:
        continue
    args={"owner":"FiveTechSoft","repo":"weights","path":p,"sha":sha}
    for attempt in range(3):
        try:
            out=subprocess.check_output(["/opt/hatch/bin/github","call-read-tool","--name","get_file_contents","--arguments-json",json.dumps(args)],text=True,timeout=120)
            d=json.loads(out); content=d["result"]["content"]
            text=None
            for c in content:
                if c.get("type")=="resource":
                    text=c["resource"]["text"]
            if text is None:
                raise RuntimeError(str(content)[:300])
            os.makedirs(os.path.dirname(dest),exist_ok=True)
            open(dest,"w",encoding="utf-8",newline="").write(text)
            break
        except Exception as e:
            if attempt==2:
                fails.append((p,str(e)[:200])); print("FAIL",p,e)
            time.sleep(2)
    if i%25==0: print(i,p)
print("fails",fails)
json.dump({"sha":sha,"live":L,"fails":fails},open(f"{base}/fetch.json","w"),indent=1)
