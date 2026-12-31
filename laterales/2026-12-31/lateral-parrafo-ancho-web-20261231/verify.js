// Verificacion geometrica CSS: parrafo .lead y h1 comparten
// contenedor hero y ninguno tiene max-width, luego misma
// caja de ancho en cualquier viewport.
const fs = require("fs");
const s = fs.readFileSync(
  "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html",
  "utf8");
let ok = 0, total = 0;
function check(nombre, cond) {
  total++; if (cond) ok++;
  console.log((cond ? "OK  " : "FALLO ") + nombre);
}
const lead = s.match(/\.lead\{[^}]*\}/)[0];
const h1 = s.match(/(^|\n)h1\{[^}]*\}/)[0];
check("regla .lead nueva exactamente 1",
  s.split(".lead{font-size:1.18rem;color:var(--mut);width:100%;max-width:none}").length - 1 === 1);
check(".lead sin limite 36rem", !lead.includes("36rem"));
check(".lead width:100% y max-width:none",
  lead.includes("width:100%") && lead.includes("max-width:none"));
check("h1 sin max-width", !h1.includes("max-width"));
check("h1 antes que parrafo, ambos antes del recuadro",
  s.indexOf("<h1>") < s.indexOf('<p class="lead">') &&
  s.indexOf('<p class="lead">') < s.indexOf('<div class="stage"'));
check("texto del parrafo intacto 1 vez",
  s.split("WSPLang crea modelos que aprenden en tiempo real").length - 1 === 1);
check("sin red externa nueva en la regla", !lead.includes("http"));
console.log(`puerta ${ok}/${total}`);
if (ok !== total) process.exit(1);
