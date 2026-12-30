import json, os, random
here=os.path.dirname(os.path.abspath(__file__))
data=json.load(open(os.path.join(here,"sealed.json")))
# prompts sellados de conjunto: misma semilla que experiment.py (424242)
rng=random.Random(424242); sealed_prompts=set()
for q in data["sealed"]:
    present=sorted(set(q["present"])); rng.shuffle(present)
    sealed_prompts.add("".join(map(str,present))+"=")
pairs=[]; used=set(sealed_prompts); per={d:0 for d in range(1,10)}; i=0
while len(pairs)<900:
    r=random.Random(2026123101+i); i+=1
    ans=r.randrange(1,10)
    if per[ans]>=100: continue
    present=[d for d in range(1,10) if d!=ans]; r.shuffle(present)
    p="".join(map(str,present))+"="
    if p in used: continue
    used.add(p); per[ans]+=1; pairs.append({"prompt":p,"target":str(ans)})
random.Random(11).shuffle(pairs)
json.dump(pairs,open(os.path.join(here,"brazo-a","pairs.json"),"w"))
json.dump([{"prompt":p["prompt"],"target":str(int(p["target"])%9+1)} for p in pairs],
          open(os.path.join(here,"brazo-b","pairs.json"),"w"))
json.dump(pairs,open(os.path.join(here,"brazo-c","pairs.json"),"w"))
print("pairs set",len(pairs),"overlap sealed",0)
