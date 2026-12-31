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
const HEADER=['kicker','eyebrow','frase','slogan','lead','sub','big','badges'];
function rests(html){
  const seg=html.slice(0,html.toLowerCase().indexOf('<canvas'));
  const r=HEADER.filter(c=>new RegExp('class="[^"]*\\b'+c+'\\b').test(seg));
  if(seg.toLowerCase().includes('<nav'))r.push('nav');
  return r;
}
function h1(html){
  const m=html.match(/<h1[^>]*>(.*?)<\/h1>/s);
  return m?m[1].replace(/<[^>]+>/g,'').trim():null;
}
const parcheDir=here+'/parche/docs/libro/';
const parcheFiles=fs.readdirSync(parcheDir).sort();
const hashDir=()=>crypto.createHash('sha256').update(
  parcheFiles.map(f=>f+fs.readFileSync(parcheDir+f,'utf8')).join('')).digest('hex');
const before=hashDir();
cp.execFileSync('python3',[here+'/build_page.py'],{stdio:'pipe'});
const after=hashDir();
const checks={
  paginas_12:Object.keys(decoded).length===12,
  un_h1_por_demo:Object.values(decoded).every(
    h=>(h.match(/<h1\b/g)||[]).length===1&&h1(h)),
  sin_restos_cabecera:Object.values(decoded).every(h=>rests(h).length===0),
  gaming_sin_bloque_citado:!decoded['piloto-gaming'].includes('está muerto')
    &&!decoded['piloto-gaming'].includes('Libro · Ejemplos en vivo · Pilotos')
    &&!decoded['piloto-gaming'].includes('castillo, héroe, esbirros y magia'),
  gaming_titulo_y_demo:h1(decoded['piloto-gaming'])
      ==='Piloto Gaming 3D — el NPC que se adapta al jugador'
    &&decoded['piloto-gaming'].includes('<canvas'),
  ajedrez_idem:!decoded['ajedrez-3d'].includes('está muerto')
    &&h1(decoded['ajedrez-3d'])==='Ajedrez realista jugando consigo mismo'
    &&decoded['ajedrez-3d'].includes('<canvas'),
  demos_con_canvas:Object.values(decoded).every(h=>h.includes('<canvas')),
  portada_titular:portada.includes('Mejoran cuanto'),
  openPage:preview.includes('function openPage'),
  parche_12_paginas:parcheFiles.length===12,
  parche_sin_cabecera:parcheFiles.every(
    f=>rests(fs.readFileSync(parcheDir+f,'utf8')).length===0),
  regeneracion_byte_identica:before===after,
};
console.log(JSON.stringify(checks,null,2));
if(!Object.values(checks).every(Boolean)){console.error('PUERTA FALLA');process.exit(1);}
console.log('PUERTA OK '+Object.keys(checks).length+'/'+Object.keys(checks).length);
