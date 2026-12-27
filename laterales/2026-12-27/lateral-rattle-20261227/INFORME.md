# Rattle (Anthropic) — revisión 2026-12-27

Titular traído por Antonio: "Anthropic Quietly Releases Rattle, a New Programming Language Designed to Verify AI-Generated Code". Orden: buscarlo.

## Veredicto: es real, con fuente primaria

- Repo primario: https://github.com/anthropics/rattle — organización de Anthropic, público, creado 2026-12-17, un solo commit (`3237c14`), Apache-2.0, Copyright 2026 Anthropic PBC. Leído directamente hoy.
- Sin anuncio en anthropic.com (búsqueda site:anthropic.com sin resultados): "quietly" es literal, solo GitHub.
- Estado declarado en el propio README: "Research preview. Not maintained and not accepting contributions", no auditado en seguridad, no usar en despliegue ni para verificar código no confiable, agujeros conocidos en Rattle y AnTT.

## Qué es

- Lenguaje tipo Rust, con tipos dependientes. Funciones con contratos `requires`/`ensures` escritos en AnTT, asistente de pruebas propio (teoría de tipos cúbica cartesiana) en el mismo repo.
- Semántica formal sobre su MIR; contratos → obligaciones de prueba; backends verificados bajan a ejecutable x86-64 Linux (sin glibc) probando que preservan la semántica. La prueba llega hasta un modelo formal de x86/Linux (probado contra hardware, no demostrado igual; asume procesador y kernel sin bugs).
- Frontend superficie→MIR confiado, no probado. Bootstrap depende de AnTT sin verificar y toolchain Rust: los teoremas no se trasladan estrictamente al binario `rattle`.
- Motivación textual: "formal verification of programs is a critical technology for enabling the correct and secure development of software when LLMs write most code". Incluye dos Agent Skills para que agentes escriban código y pruebas.
- Demos de los autores, sin replicar: compilador verificado de un lenguaje de expresiones; zlib verificado ~1,5x libdeflate (preliminar), tres implementaciones contra especificación de ~500 líneas; ray tracer verificado; AnTT chequea casi todo Mathlib (>230.000 teoremas) y una prueba de Riemann generalizada no revisada por pares; el modelo x86 arranca Linux y corre GCC/Python/Doom.
- Coste práctico según cobertura secundaria: bootstrap 4-6 h, 12 núcleos, 32 GiB. Solo x86-64 Linux, un proceso, sin registro de paquetes, Bazel.

## Qué nos sirve

No como herramienta: no mantenido, agujeros conocidos, solo x86-64 Linux, bootstrap enorme; no entra en HarbourRust ni en WSP-Lang como dependencia.

Sí como idea, y es la nuestra llevada al límite formal:
1. **El contrato viaja con el código y la revisión humana se mueve a la puerta.** Nuestras puertas declaradas antes de medir son el contrato; Rattle muestra la forma madura: `requires`/`ensures` legibles, prueba mecánica, build que falla si la prueba no cierra. En HarbourRust ya es byte-exacto contra oráculo; el paso Rattle sería declarar el contrato de cada incremento como artefacto chequeable, no solo como informe.
2. **Lo no probado se declara, no se esconde.** README enumera base confiable y agujeros. Misma disciplina que nuestros veredictos PARCIAL/NEGATIVO y límites sin maquillar.
3. **El agente escribe implementación y prueba; un chequeador pequeño y determinista decide.** Es nuestro patrón subagente + puerta + controles, con la prueba sustituyendo a la medición cuando la propiedad es formal.
4. Límite compartido: la prueba solo cubre lo que el contrato dice. Contrato equivocado, programa "correcto" y equivocado. En WSP-Lang la puerta puede estar bien y el mundo ser el equivocado (medido hoy: mundo nuevo POSITIVO 7/7, acciones en semilla negativas).

## Candidato con puerta, sin encolar

Contrato chequeable por incremento en HarbourRust: para una familia de sondas, declarar `requires`/`ensures` en forma ejecutable (precondición de entrada, postcondición byte-exacta contra oráculo) y que el gate falle si el contrato no se cumple en retenido, frente a gate actual solo-probes. Puerta: detecta ≥1 regresión que el gate actual no detecta, sin falsos positivos en el lote, coste declarado. Nada encolado; cadena y ronda 187 intactas, sin commit ni push.

## Enlaces verificados

- Primario: https://github.com/anthropics/rattle
- Secundarios leídos vía búsqueda: https://devops.com/anthropic-releases-rattle-a-rust-like-language-that-proves-code-correct-down-to-the-machine ; https://dataconomy.com/2026/12/21/anthropic-releases-rattle-to-verify-ai-written-code/ ; https://en.wikipedia.org/wiki/Rattle_(programming_language)
