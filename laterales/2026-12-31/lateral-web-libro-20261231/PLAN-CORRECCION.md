# Correccion 1 (retorno y correccion, misma puerta)
Principal NEGATIVO: el generador revienta (ValueError) cuando
un bloque de codigo comparte parrafo con texto (placeholder
\x00N\x00 pegado a "Output:"). Una cosa cambia: md_to_html
separa los placeholders de codigo antes de partir en parrafos.
Puerta identica a PLAN.md, sin mover umbrales.

## Correccion 2
Tras correccion 1: 72 paginas, sincronia y determinismo OK,
pero 94 enlaces internos rotos (enlaces relativos a ficheros
que no son capitulo: imagenes, codigo, directorios). Una cosa
cambia: enlace relativo no-libro se reescribe a la URL GitHub
blob/main resuelta desde la carpeta de la fuente. Misma puerta.

## Correccion 3 (online)
Principal: canonico 00 clasificado C por "hf_cache" en
comentarios (falso) y 01 C verdadero (paso GGUF real).
Una cosa cambia: clasificar solo lineas no-comentario y
separar nivel --check (siempre B, verificable online sin
modelo) de nivel --run (A nube CPU o C backend). Asi todo
ejemplo se prueba online al menos en --check, y --run solo
donde es honesto. Puerta online misma, leida asi.
