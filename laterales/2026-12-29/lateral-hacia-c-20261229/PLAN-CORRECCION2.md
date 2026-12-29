# Correccion 2 hacia C (2026-12-29)

Tras correccion 1: PARCIAL honesto. Clausulas 1,2,3,5 de
PLAN.md cruzan (S=1536 vida 3.12 retenido_ood 99.64%,
hambre 44.52%, controles ~7.8%); clausula 4 no: descubrir
coeficientes entre 144 candidatas elige la verdadera en
100% de semillas incluso con vida 0.78, porque validacion
de 200 separa 43.8% de ~8%. Leccion: coeficientes baratos;
el muro hacia C es la familia de forma no dada. Retorno al
ultimo positivo y una cosa nueva con puerta declarada antes:
ley verdadera con interaccion xa*xb, fuera de la familia
lineal; brazo familia lineal (d=0) contra familia ampliada
que busca d en 0..12 (13 candidatas, coste validacion
13x200), S=96, vida 3.12/simbolo, 10 semillas, tareas
selladas 2000 retenido_ood identicas, control_revuelto y
constante declarados, brazos, presupuesto de bytes a igual
coste, metrica_secundaria con umbral de metrica secundaria
declarado (coste busqueda > 0 reportado), umbral_numerico,
riesgos, parada, veredicto, mcp validate_plan kind='lateral'
antes de medir, checkpoint results-correccion2.json.
Sin commit ni push por el agente lateral; nada encolado a
la cadena, la cadena elige; sin tocar la ronda en curso ni
la cadena; sin_push, nada_encolado, sin_tocar_cadena,
ronda 187 intacta.

Puerta correccion 2: POSITIVO si (1) familia lineal
retenido_ood <= 60% en ley con interaccion, (2) familia
ampliada elige d verdadero en >= 80% de semillas y
retenido_ood >= 90%, (3) coste busqueda ampliada >= 10x
el lineal declarado. PARCIAL si cruza 2. NEGATIVO en otro
caso. Riesgo: interaccion miniatura, no gramatica abierta
de C; extrapolar es hipotesis.
