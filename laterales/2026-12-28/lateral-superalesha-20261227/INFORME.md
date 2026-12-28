# Revisión X @superalesha — 2026-12-27

Enlace pedido: https://x.com/superalesha/status/2137070281395249473?s=20

## Bloqueo declarado

X bloqueó la lectura directa del post y el ID exacto no aparece indexado en espejos/buscadores consultados. No se inventa su contenido. Por el ID, el post es del 2026-12-27 06:17 UTC (07:17 CET). Para revisarlo entero hace falta navegador en vivo, texto pegado o captura.

## Contexto verificado del autor/proyecto

@superalesha es Alexey Fateev, autor de `alesha-pro/llm.asm`: motor de inferencia bare-metal UEFI Ring-0 en x86-64 NASM y SASS Ampere SM86 hecho a mano, sin Linux, CUDA, driver NVIDIA ni libc, según su README primario:
https://raw.githubusercontent.com/alesha-pro/llm.asm/main/README.md

El README muestra Qwen4-35B-A3B en RTX 3090 a 149,0 tok/s (pico 150,6), 64K de contexto en 22.398/24.576 MiB VRAM. Cobertura secundaria del 27 dic contrasta la afirmación viral de 300+ tok/s frente a llama.cpp 115 tok/s con la tabla verificada del repo: 145–150 tok/s decode contexto corto, pico 153,5; 134,8 tok/s a 12,2K; prefill pp512 3.093 tok/s. Esas cifras son del autor/repo, sin réplica independiente localizada; la de 300+ no está en la tabla verificada localizada.
https://chipdispatch.com/articles/assembly-written-llm-asm-claims-300-tokens-s-on-one-rtx-3090
https://innovative-production.jp/en/news/llm-asm-rtx-3090-bare-metal-qwen4-35b-300-vs-150-toks-llama-cpp-benchmark-guide

Licencia: MITNC-1.0 (MIT + No Claude), personalizada/no OSI; no copiar ni enlazar sin revisión de licencia/procedencia. Pesos del modelo y firmware GPU, aparte.

## Deduplicación

No es Looped WSP, elaboración/escalera/forma, vectores que pagan, mundo nuevo, LastKV, Rattle, JEPA/WorldFlow ni daily X ya informado. Es inferencia local bare-metal / quitar capas, tema nuevo para Antonio, pero el contenido exacto del post enlazado queda sin verificar por bloqueo.

## Valoración

Nos sirve como forma y como disciplina de medida, no como atajo: compilar la forma hasta SASS paga en velocidad si la ley/kernel es conocida; la cifra viral sin tabla verificada no paga. Relevante porque las RTX 3060 de Antonio también son Ampere SM86, pero bare-metal UEFI Ring-0 con red es riesgo y no drop-in para su iMac/eGPU/Windows. Para WSP-Lang no escribe pesos ni símbolos; para HarbourRust solo eco de artefacto mínimo verificable.

## Candidato con puerta, sin encolar

Auditoría de inferencia local sin adoptar código: mismo modelo/cuantización/contexto/salida en llama.cpp de Antonio frente a cifras documentadas SM86, puerta declarada antes de medir: paridad de salida en prompts fijos, tok/s decode/prefill, VRAM/RAM y consumo; negativo si la ganancia exige cambiar modelo, contexto o precisión. Cadena y ronda 187 intactas, sin commit/push.
