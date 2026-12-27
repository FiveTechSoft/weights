# Revisión post MaxForAI 2026-12-27

Enlace: https://x.com/MaxForAI/status/2136844986117177778?s=20
Bloqueo declarado: lectura directa X no permitida/403 en este entorno; identificado por espejo diario 26 dic (en.blog.liu-qi.cn) que cita ese status exacto, y verificado en fuente primaria del autor.

## Qué es
MaxForAI relaya a Zefan Cai (UW–Madison): **LastKV — Last Layer KV Cache is All You Need**. No es Looped WSP ni JEPA; novedad frente a lo informado.
- Proyecto/blog autor: https://zefancai.com/en/blog/lastkv/
- Código según terceros verificados 26 dic: github.com/Zefan-Cai/LastKV, MIT; pesos 8B HF MIT. No ejecutado ni copiado aquí.
- Paper citado ICLR 2027 / COLM 2026 ER Workshop según fuentes; cifras de autores, sin replicar.

## Mecanismo
Transformer guarda KV por capa: L·T. LastKV procesa por chunks (4K); chunks viejos conservan solo KV de última capa, que leen todas las capas; chunk actual y anterior conservan todas, con mezcla aprendida en frontera. Persistente T+(L-1)C → 1/L. Además es recurrencia tiempo×profundidad: lo concluido arriba vuelve a capas bajas del chunk siguiente; ablación sin feedback RULER medio 17,5→9,4 (autores).

## Cifras autores
- KV física 128K: 3B 36,0→3,75 GiB; 760M 18,0→1,9; 1,5B 25,0→2,6. Solo KV, no VRAM total; atención sigue O(T²).
- Entrenamiento ~1,10-1,13× con chunks 4K; 1K chunks 2,11×.
- RULER 124M 20,05 vs Transformer 16,52; 760M 34,3 vs 34,2; tail loss 124M peor 3,1067 vs 3,0869.
- 8B continued-pretrain mismo corpus/pasos: media 17 benchmarks 46,21→48,62, HumanEval 36,5→50,3.
- No es drop-in: exige entrenar/continued-pretrain con arquitectura; no aplica zero-shot a Qwen/Llama existentes.

## Valoración WSP-Lang
Sirve como forma, no como atajo: una sola historia elaborada (última capa = símbolo) alimenta todas las capas; eco de escalera/elaboración y de compilar forma. Para nanoWSP: memoria que viaja como código elaborado único en vez de copia por nivel, con mezcla suave en frontera (pariente duda anotada). No resuelve escribir vectores ni generalizar símbolo; es arquitectura entrenada.
Candidato con puerta sin encolar: bloque miniatura dos niveles donde solo viaja KV/código del nivel alto entre chunks, contra copia por nivel y sin feedback, igual bytes/vida; puerta OOD ≥90% y ≥10 pp sobre sin-feedback, bytes ≤1/2 copia. Cadena/187 intactas, sin push.
