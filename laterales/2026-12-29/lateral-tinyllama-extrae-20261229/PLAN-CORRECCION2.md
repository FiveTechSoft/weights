# Correccion 2 TinyLlama extrae (2026-12-29)

Principal honesto: clausulas 1, 2 y 4 cruzan; la 3 no en D1
porque el control_revuelto barajaba respuestas entre pares y
la eleccion entre solo 3 reglas candidatas recuperaba la
verdadera (100%): control defectuoso, declarado. Retorno y
correccion, una sola cosa: control_revuelto D1 = la misma
regla extraida con las operaciones permutadas entre si
(+ hace *, * hace +), mismos bytes, misma puerta de PLAN.md
sin mover: puerta con umbral numerico artefacto >= 90% en
D1/D4, tabla <= constante + 15 puntos en D2/D3,
control_revuelto <= artefacto - 30 puntos. Dominios, vida y
sellado retenido_ood, brazos y controles igual; constante
declarada. Presupuesto de bytes a igual coste: regla 8 B,
tabla 2 B por entrada. metrica_secundaria: I y alcance/byte
por dominio, umbral de metrica secundaria declarado en
PLAN.md. Umbral_numerico en cada clausula. Parada declarada,
veredicto honesto, riesgos en PLAN.md, mcp validate_plan
kind='lateral' antes de medir, checkpoint
results-correccion.json. Fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit,
nada_encolado, repo weights intacto. Nada encolado a la
cadena; la cadena elige.
