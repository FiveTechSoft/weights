// Puerta: relectura de la vista previa vigente y del parche.
const fs=require('fs'), crypto=require('crypto'), cp=require('child_process');
const here=__dirname;
const preview=fs.readFileSync('/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html','utf8');
const i0=preview.indexOf('const PAGES=')+'const PAGES='.length;
const i1=preview.indexOf(';\nfunction openPage',i0);
const pages=JSON.parse(preview.slice(i0,i1));
const portada=preview.slice(0,i0)+preview.slice(i1);
const decoded={};
for(const [k,v] of Object.entries(pages))
  decoded[k]=Buffer.from(v,'base64').toString('utf8');
const targets={
  'piloto-logistica':['piloto-logistica-3d.html',
    '<h1>Piloto Logística 3D — el puerto que anticipa</h1>',
    '<title>Piloto Logística 3D — el puerto que anticipa · WSPLang</title>'],
};
const parcheDir=here+'/parche/docs/libro/';
const parcheFiles=fs.readdirSync(parcheDir).sort();
const hashDir=()=>crypto.createHash('sha256').update(
  parcheFiles.map(f=>f+fs.readFileSync(parcheDir+f,'utf8')).join('')).digest('hex');
const before=hashDir();
cp.execFileSync('python3',[here+'/build_page.py'],{stdio:'pipe'});
const after=hashDir();
const checks={
  demo_sin_h1:Object.keys(targets).every(
    k=>!(decoded[k].toLowerCase().includes('<h1'))),
  h1_exacto_fuera:Object.entries(targets).every(
    ([k,v])=>!decoded[k].includes(v[1])),
  title_documental_conservado:Object.entries(targets).every(
    ([k,v])=>decoded[k].includes(v[2])),
  demo_con_canvas:Object.keys(targets).every(
    k=>decoded[k].includes('<canvas')),
  titulo_superior_logistica:portada.includes('Logística viva: el puerto que anticipa'),
  portada_titular:portada.includes('Mejoran cuanto'),
  openPage:preview.includes('function openPage'),
  parche_1_pagina:parcheFiles.length===1,
  parche_igual_embebida:Object.entries(targets).every(
    ([k,v])=>fs.readFileSync(parcheDir+v[0],'utf8')===decoded[k]),
  regeneracion_byte_identica:before===after,
};
console.log(JSON.stringify(checks,null,2));
if(!Object.values(checks).every(Boolean)){console.error('PUERTA FALLA');process.exit(1);}
console.log('PUERTA OK '+Object.keys(checks).length+'/'+Object.keys(checks).length);
