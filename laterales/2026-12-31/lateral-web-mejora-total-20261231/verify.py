import base64, json, re
s=open('/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html',encoding='utf-8').read()
pages=json.loads(re.search(r"const PAGES=(\{.*?\});\nfunction openPage",s,re.S).group(1))
titles={}
for k,v in pages.items():
    h=base64.b64decode(v).decode('utf-8','replace')
    titles[k]=re.search(r'<title>([^<]*)',h).group(1) if '<title>' in h else ''
checks={
 "bytes<=1048576": len(s.encode())<=1048576,
 "10_paginas": len(pages)==10,
 "titulos_ok": all(titles.values()),
 "slogan": "Tecnología para mejorar la vida de todos" in s,
 "aviso_privada_simulados": "Vista previa privada" in s and "datos simulados declarados" in s,
 "cifras_pilotos": all(x in s for x in ["0,986","0,990","0,983","0,981"]),
 "cifra_paridad": "0,9942" in s,
 "graficas_svg": s.count('class="chart"')==2,
 "sin_externos_salvo_github": set(re.findall(r'https?://[^"\' )]+',s))=={"https://github.com/FiveTechSoft/weights"},
 "menu": all(x in s for x in ['href="#libro"','href="#pilotos"','href="#juegos"','href="#paridad"']),
 "buscador_filtro": 'id="q"' in s and 'data-f="juegos"' in s,
 "tema": "classList.toggle('light')" in s,
 "canvas_vivo": 'id="live"' in s and "requestAnimationFrame" in s,
 "tabla_comparativa": "Modelo estático de IA" in s and "Modelo vivo WSP-Lang" in s,
 "sin_referencia_prohibida": "GTA" not in s,
}
print(json.dumps({"checks":checks,"titles":titles,"bytes":len(s.encode())},indent=2,ensure_ascii=False))
assert all(checks.values())
json.dump({"checks":checks,"titles":titles,"bytes":len(s.encode())},open('results.json','w'),indent=2,ensure_ascii=False)
print("POSITIVO")
