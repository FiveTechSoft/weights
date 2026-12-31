// Verifica el nucleo JS de la pagina: aprendizaje, etapas, determinismo.
"use strict";
const {Learner, evaluate, trainCurriculum} = require("./core.js");
function run() {
  const zero = evaluate(new Learner(), 9000, 200);
  const {learner, unlocked} = trainCurriculum(200, 25);
  const sealed = evaluate(learner, 9000, 200);
  const weights = learner.flatWeights();
  return {zero, sealed, unlocked, weightsCount: weights.length,
          phrase: learner.generate(0, 16).map(n => n.degree)};
}
const a = run(), b = run();
const deterministic = JSON.stringify(a) === JSON.stringify(b);
console.log(JSON.stringify({a, deterministic}, null, 2));
if (!deterministic || a.sealed.interval < 0.70) process.exit(1);
