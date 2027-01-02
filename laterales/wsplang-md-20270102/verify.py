import json,os,subprocess,sys
L=os.path.dirname(os.path.abspath(__file__))
PY='/home/hatch/workspace/weights-improvement/venv/bin/python'
def call(server, calls):
    p=subprocess.Popen([PY,server],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,cwd=os.path.dirname(os.path.dirname(server)))
    def send(o): p.stdin.write(json.dumps(o)+'\n'); p.stdin.flush()
    def read(w):
        for _ in range(80):
            line=p.stdout.readline()
            if not line: return None
            o=json.loads(line)
            if o.get('id')==w: return o
    send({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"verify","version":"1"}}}); read(1)
    send({"jsonrpc":"2.0","method":"notifications/initialized"})
    out={}
    for i,(n,a) in enumerate(calls,2):
        send({"jsonrpc":"2.0","id":i,"method":"tools/call","params":{"name":n,"arguments":a}})
        r=read(i); out[n]=json.loads(r['result']['content'][0]['text'])
    p.stdin.close(); p.wait(timeout=15); return out
plan=open(os.path.join(L,'PLAN.md')).read()
new=call(os.path.join(L,'scratch2/engine/wsplang_mcp_server.py'),
  [('get_spec',{}),('validate_plan',{'text':plan,'kind':'lateral'}),('round_status',{})])
old=call(os.path.join(L,'scratch/engine/wsplang_mcp_server.py'),[('get_spec',{})])  # old server, old tree (control base)
# negative: old server code in renamed tree
import shutil
shutil.copy(os.path.join(L,'orig/engine__wsplang_mcp_server.py'),'/tmp/old_server.py')
neg_tree=os.path.join(L,'scratch2/engine/old_server.py')
shutil.copy('/tmp/old_server.py',neg_tree)
neg=call(neg_tree,[('get_spec',{})]); os.remove(neg_tree)
res={'new_get_spec':{k:new['get_spec'].get(k) for k in ('ok','doc','path','version','bytes')},
 'new_sections':len(new['get_spec'].get('sections',[])),
 'old_sections':len(old['get_spec'].get('sections',[])),
 'old_path':old['get_spec'].get('path'),
 'validate_plan_valid':new['validate_plan'].get('valid'),
 'validate_missing':new['validate_plan'].get('missing'),
 'round_status':new['round_status'],
 'negative_old_server_on_renamed':neg['get_spec']}
print(json.dumps(res,indent=2,ensure_ascii=False))
json.dump(res,open(os.path.join(L,'results.json'),'w'),indent=2,ensure_ascii=False)
