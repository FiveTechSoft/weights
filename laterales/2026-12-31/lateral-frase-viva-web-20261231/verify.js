// Puerta: relectura de la vista previa vigente y del parche.
const fs=require('fs'), crypto=require('crypto'), cp=require('child_process');
const here=__dirname;
const preview=fs.readFileSync('/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html','utf8');
const parchePath=here+'/parche/docs/index.html';
const parche=fs.readFileSync(parchePath,'utf8');
const i0=preview.indexOf('const PAGES=')+'const PAGES='.length;
const i1=preview.indexOf(';\nfunction openPage',i0);
const pages=JSON.parse(preview.slice(i0,i1));
const portada=preview.slice(0,i0)+preview.slice(i1);
const h1m=preview.match(/<h1>(.*?)<\/h1>/s);
const h1visible=h1m?h1m[1].replace(/<[^>]+>/g,''):null;
const before=crypto.createHash('sha256').update(parche).digest('hex');
cp.execFileSync('python3',[here+'/build_page.py'],{stdio:'pipe'});
const after=crypto.createHash('sha256').update(fs.readFileSync(parchePath)).digest('hex');
const NEW_H1='<h1>Un modelo de IA está vivo si <span class="grad">cambia y mejora por su uso en tiempo real</span></h1>';
const checks={
 h1_exacto_1:preview.split(NEW_H1).length-1===1,
 h1_visible_exacto:h1visible==='Un modelo de IA está vivo si cambia y mejora por su uso en tiempo real',
 sin_esta_muerto:!preview.includes('está muerto'),
 sin_estan_vivos:!preview.includes('están vivos'),
 slogan:preview.includes('Tecnología para mejorar la vida de todos'),
 explicamelo:preview.includes('>Explícamelo</a>'),
 hero_movilidad:preview.includes('Movilidad viva, aprendiendo ahora'),
 openPage:preview.includes('function openPage'),
 wsplang_sin_guion:preview.includes('WSPLang')&&!portada.includes('WSP-Lang'),
 paginas_embebidas:Object.keys(pages).length>=11,
 parche_h1:parche.includes(NEW_H1),
 parche_sin_viejo:!parche.includes('está muerto')&&!parche.includes('están vivos'),
 parche_sin_red:!/https?:\/\//.test(parche),
 regeneracion_byte_identica:before===after,
};
console.log(JSON.stringify(checks,null,2));
if(!Object.values(checks).every(Boolean)){console.error('PUERTA FALLA');process.exit(1);}
console.log('PUERTA OK '+Object.keys(checks).length+'/'+Object.keys(checks).length);
