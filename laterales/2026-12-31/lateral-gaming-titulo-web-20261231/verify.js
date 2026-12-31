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
  'piloto-gaming':['piloto-gaming-3d.html',
    '<h1>Piloto Gaming 3D — el NPC que se adapta al jugador</h1>',
    '<title>Piloto Gaming 3D — el NPC que se adapta al jugador · WSPLang</title>'],
  'ajedrez-3d':['ajedrez-realista.html',
    '<h1>Ajedrez realista jugando consigo mismo</h1>',
    '<title>Ajedrez realista jugando consigo mismo — WSPLang</title>'],
  'sudoku-3d':['sudoku-dinamico.html',
    '<h1>Sudoku 3D paso a paso</h1>',
    '<title>Sudoku 3D paso a paso — WSPLang</title>'],
};
const parcheDir=here+'/parche/docs/libro/';
const parcheFiles=fs.readdirSync(parcheDir).sort();
const hashDir=()=>crypto.createHash('sha256').update(
  parcheFiles.map(f=>f+fs.readFileSync(parcheDir+f,'utf8')).join('')).digest('hex');
const before=hashDir();
cp.execFileSync('python3',[here+'/build_page.py'],{stdio:'pipe'});
const after=hashDir();
const checks={
  tres_demos_sin_h1:Object.keys(targets).every(
    k=>!(decoded[k].toLowerCase().includes('<h1'))),
  h1_exactos_fuera:Object.entries(targets).every(
    ([k,v])=>!decoded[k].includes(v[1])),
  title_documental_conservado:Object.entries(targets).every(
    ([k,v])=>decoded[k].includes(v[2])),
  demos_con_canvas:Object.keys(targets).every(
    k=>decoded[k].includes('<canvas')),
  titulo_superior_gaming:portada.includes('Gaming vivo: el NPC que se adapta a ti'),
  titulo_superior_ajedrez:portada.includes('Ajedrez realista jugando consigo mismo'),
  titulo_superior_sudoku:portada.includes('Sudoku 3D paso a paso'),
  portada_titular:portada.includes('Mejoran cuanto'),
  openPage:preview.includes('function openPage'),
  parche_3_paginas:parcheFiles.length===3,
  parche_igual_embebidas:Object.entries(targets).every(
    ([k,v])=>fs.readFileSync(parcheDir+v[0],'utf8')===decoded[k]),
  regeneracion_byte_identica:before===after,
};
console.log(JSON.stringify(checks,null,2));
if(!Object.values(checks).every(Boolean)){console.error('PUERTA FALLA');process.exit(1);}
console.log('PUERTA OK '+Object.keys(checks).length+'/'+Object.keys(checks).length);
