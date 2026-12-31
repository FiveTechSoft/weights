
const core = require(process.argv[2]);
const inp = require(process.argv[3]);
function run(peerMap) {
  return inp.puzzles.map(p => core.solveTrace(p, peerMap || undefined));
}
const out = { dinamico: run(null), revuelto: run(inp.peerMapRevuelto),
              dinamico2: run(null) };
console.log(JSON.stringify(out));
