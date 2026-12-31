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
 menu_exacto_1:(portada.match(/<a href="#libro">Explícamelo<\/a>/g)||[]).length===1,
 sin_libro_menu:!portada.includes('<a href="#libro">Libro</a>'),
 menu_resto:portada.includes('<a href="#evidencia">Evidencia</a>')&&portada.includes('<a href="#pilotos">Pilotos</a>')&&portada.includes('<a href="#juegos">Juegos 3D</a>'),
 titular:preview.includes('<h1>Mejoran cuanto <span class="grad">más se usan</span></h1>'),
 slogan:preview.includes('Tecnología para mejorar la vida de todos'),
 hero_movilidad:preview.includes('Movilidad viva, aprendiendo ahora'),
 openPage:preview.includes('function openPage'),
 wsplang_sin_guion:preview.includes('WSPLang')&&!portada.includes('WSP-Lang'),
 paginas_embebidas:Object.keys(pages).length>=12,
 parche_menu:parche.includes('<a href="#libro">Explícamelo</a>'),
 parche_sin_viejo:!parche.includes('<a href="#libro">Libro</a>'),
 regeneracion_byte_identica:before===after,
};
console.log(JSON.stringify(checks,null,2));
if(!Object.values(checks).every(Boolean)){console.error('PUERTA FALLA');process.exit(1);}
console.log('PUERTA OK '+Object.keys(checks).length+'/'+Object.keys(checks).length);
