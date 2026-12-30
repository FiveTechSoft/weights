# Correccion1 lenguaje suave (2026-12-30)

Retorno al ultimo parcial (integrado real correccion2) y
una sola cosa cambia respecto al principal suave NEGATIVO
(nivel1 36,77%, prof3 37,76%, I=38,97, masa posterior
32,95%): tau ya no es la mediana fija; se calibra solo
con la vida de relacion (800 frases vividas, nunca
sellado) eligiendo el multiplicador de la rejilla
declarada [0.02, 0.05, 0.1, 0.2, 0.5, 1.0] x mediana que
maximiza aciertos suaves argmax en vida. Tau viaja como
indice de rejilla, 1 byte, mismos bytes enteros.
Todo lo demas identico: corpus frases reales, codigo
comprimido, 12 familias, excepcion confirmada, hechos,
abstencion, brazos B, control_revuelto mismos bytes,
frecuencia, constante, retenido_ood sellado identico,
metrica_secundaria pureza/masa posterior/I, umbral_numerico
y puerta de PLAN.md sin mover: enmascarada >= 35%,
pureza >= 65%, <= 4,5 B/palabra, nivel1 >= 55%, hechos
>= 95%, excepciones >= 90%, abstencion >= 95%, prof2
>= 50%, prof3 >= 45%, controles prof3 <= 20% y
enmascarada <= 22%, I >= 40. PARCIAL si cruzan 1, 3 y 5.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, nada_encolado, mcp validate_plan kind='lateral'
antes de medir, checkpoint results-correccion.json,
parada declarada sin ajustar rejilla tras ver sellado,
veredicto honesto, riesgos: calibrar en vida puede
sobreajustar temperatura a la ley vivida; corpus pequeno.

Presupuesto de bytes a igual coste: bytes enteros de B
como PLAN.md, D mismos bytes. Sin commit ni push por el
agente lateral; nada encolado a la cadena; la cadena
elige. Umbral de metrica secundaria declarado en
clausula 1 de PLAN.md.
