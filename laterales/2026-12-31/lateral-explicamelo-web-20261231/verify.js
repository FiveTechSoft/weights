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
const before=crypto.createHash('sha256').update(parche).digest('hex');
cp.execFileSync('python3',[here+'/build_page.py'],{stdio:'pipe'});
const after=crypto.createHash('sha256').update(fs.readFileSync(parchePath)).digest('hex');
const checks={
 boton_exacto_1:(portada.match(/<a class="btn ghost" href="#libro">Explícamelo<\/a>/g)||[]).length===1,
 sin_leer_el_libro:!portada.includes('Leer el libro'),
 frase:preview.includes('Un modelo estático de IA está muerto'),
 slogan:preview.includes('Tecnología para mejorar la vida de todos'),
 hero_movilidad:preview.includes('Movilidad viva, aprendiendo ahora'),
 openPage:preview.includes('function openPage'),
 wsplang_sin_guion:preview.includes('WSPLang')&&!portada.includes('WSP-Lang'),
 paginas_embebidas:Object.keys(pages).length>=11,
 parche_boton:parche.includes('<a class="btn ghost" href="#libro">Explícamelo</a>'),
 parche_sin_viejo:!parche.includes('>Leer el libro</a>'),
 parche_sin_red:!/https?:\/\//.test(parche),
 regeneracion_byte_identica:before===after,
};
console.log(JSON.stringify(checks,null,2));
if(!Object.values(checks).every(Boolean)){console.error('PUERTA FALLA');process.exit(1);}
console.log('PUERTA OK '+Object.keys(checks).length+'/'+Object.keys(checks).length);
