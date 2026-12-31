// Puerta: relectura de la vista previa vigente.
const fs=require('fs');
const s=fs.readFileSync('/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html','utf8');
const i0=s.indexOf('const PAGES=')+12, i1=s.indexOf(';\nfunction openPage',i0);
const pages=JSON.parse(s.slice(i0,i1));
let embOld=0, embNew=0;
for(const k in pages){const t=Buffer.from(pages[k],'base64').toString('utf8');
  embOld+=(t.match(/WSP-Lang/g)||[]).length; embNew+=(t.match(/WSPLang/g)||[]).length;}
const portada=s.slice(0,i0)+s.slice(i1);
const checks={
 sin_old_portada: !portada.includes('WSP-Lang'),
 sin_old_embebidas: embOld===0,
 new_portada_9: (portada.match(/WSPLang/g)||[]).length===9,
 new_embebidas_26: embNew===26,
 paginas_11: Object.keys(pages).length===11,
 frase: s.includes('Un modelo estático de IA está muerto'),
 slogan: s.includes('Tecnología para mejorar la vida de todos'),
 hero_movilidad: s.includes('Movilidad viva, aprendiendo ahora'),
 openPage: s.includes('function openPage'),
 titulo: s.includes('<title>WSPLang'),
};
console.log(JSON.stringify(checks,null,2));
if(!Object.values(checks).every(Boolean)){console.error('PUERTA FALLA');process.exit(1);}
console.log('PUERTA OK 10/10');
