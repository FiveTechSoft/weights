// Verifica pagina Agrotech 3D: nucleo identico, sellado, marcadores.
const fs=require("fs"),crypto=require("crypto"),path=require("path");
const here=__dirname;
const page=fs.readFileSync(path.join(here,"parche/docs/libro/piloto-agrotech-3d.html"),"utf8");
const corePrev=fs.readFileSync(path.join(here,"../lateral-pilotos-categorias-web-20261231/core.js"),"utf8").replace(/\n$/,"");
const m=page.match(/\/\/CORE-BEGIN\n([\s\S]*?)\n\/\/CORE-END/);
if(!m){console.error("sin marcadores");process.exit(1);}
const core=m[1];
const h=s=>crypto.createHash("sha256").update(s).digest("hex");
const markers=["cielo","sol","nubes","montanas","niebla","arcos-cristal","reflejos",
"malla-sombra","ventiladores","hileras","plantas-hojas","frutos","viento-mecer",
"suelo-surcos","grietas","goteo","aspersores","gotas","arcoiris","humedad-niebla",
"tanque","tuberias","sensores-led","abejas","sombras"];
// viento-mecer / hileras estan en comentarios del diseno de escena:
const present=markers.filter(k=>page.includes(k)||
  (k==="viento-mecer"&&page.includes("sway"))||(k==="hileras"&&page.includes("hileras de cultivo")));
const mod={exports:{}}; new Function("module","exports",core)(mod,mod.exports);
const r1=mod.exports.correr("agro"), r2=mod.exports.correr("agro");
const I=(r1.aprendiz.r2-r1.revuelto_m.r2)/r1.bytes*1000;
const checks={
 pagina_sin_red: !/(src=|href="http)/.test(page.replace('href="https://github.com/FiveTechSoft/weights"','')),
 canvas_3d_arrastrable: page.includes('id="escena"')&&page.includes("pointerdown")&&page.includes("yaw"),
 deslizadores_6: page.includes("cfg.rasgos.forEach"),
 boton_vivir: page.includes("Vivir 20 episodios"),
 demo_en_marcha: page.includes("demo en marcha al abrir")&&page.includes("playing=true"),
 pesos_visibles: page.includes("Pesos del modelo vivo"),
 frase: page.includes("Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos."),
 slogan: page.includes("Tecnología para mejorar la vida de todos"),
 calidad_marcadores: present.length>=18,
 nucleo_identico: h(core)===h(corePrev),
 r2_sellado: r1.aprendiz.r2>=0.80, mae: r1.aprendiz.mae<=0.08,
 revuelto_peor: r1.revuelto_m.r2<=r1.aprendiz.r2-0.30,
 constante_peor: r1.constante.r2<=0.10,
 pesos_se_mueven: r1.distancia_lotes>0.01,
 determinismo: JSON.stringify(r1)===JSON.stringify(r2),
 tamano: Buffer.byteLength(page)<90*1024,
};
const results={clave:"agro",bytes:r1.bytes,I,pesos:r1.pesos,revuelto:r1.revuelto,
 distancia_lotes:r1.distancia_lotes,aprendiz:r1.aprendiz,revuelto_m:r1.revuelto_m,
 constante:r1.constante,base:r1.base,pagina_bytes:Buffer.byteLength(page),
 marcadores_calidad:present,core_sha256:h(core),checks,
 veredicto:Object.values(checks).every(Boolean)?"POSITIVO":"PARCIAL/NEGATIVO"};
fs.writeFileSync(path.join(here,"results.json"),JSON.stringify(results,null,2)+"\n");
console.log(JSON.stringify(results,null,2));
if(results.veredicto!=="POSITIVO")process.exit(2);
