// Verificacion DOM/CSS: flechas hermanas fuera del iframe,
// sin posicion absoluta ni solape con la animacion.
const fs = require("fs");
const s = fs.readFileSync(
  "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html",
  "utf8");
let ok = 0, total = 0;
function check(nombre, cond) {
  total++; if (cond) ok++;
  console.log((cond ? "OK  " : "FALLO ") + nombre);
}
const iPrev = s.indexOf('id="hero-prev"');
const iIframe = s.indexOf('id="hero-ejemplo"');
const iNext = s.indexOf('id="hero-next"');
check("exactamente 1 flecha anterior y 1 siguiente",
  s.split('id="hero-prev"').length - 1 === 1 &&
  s.split('id="hero-next"').length - 1 === 1);
check("orden DOM prev < iframe < next",
  iPrev > -1 && iPrev < iIframe && iIframe < iNext);
const bloqueIni = s.lastIndexOf("<div", iPrev);
const bloque = s.slice(bloqueIni, s.indexOf("</button></div>", iNext) + 15);
check("fila flex con carriles laterales",
  bloque.includes("display:flex") && bloque.includes("flex:0 0 auto"));
check("iframe en contenedor central flex:1 min-width:0",
  bloque.includes("flex:1 1 auto;min-width:0"));
check("sin position:absolute en el bloque (0 solapes)",
  !bloque.includes("position:absolute"));
check("sin left:14px/right:14px superpuestos",
  !bloque.includes("left:14px") && !bloque.includes("right:14px"));
check("aria-labels intactos",
  bloque.includes('aria-label="Ejemplo anterior"') &&
  bloque.includes('aria-label="Ejemplo siguiente"'));
check("sin red externa nueva en el bloque", !bloque.includes("http"));
console.log(`puerta ${ok}/${total}`);
if (ok !== total) process.exit(1);
