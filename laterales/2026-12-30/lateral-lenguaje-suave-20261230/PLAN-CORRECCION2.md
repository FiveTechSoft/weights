# Correccion2 lenguaje suave (2026-12-30)

Retorno al ultimo parcial y una sola cosa cambia respecto
a correccion1 NEGATIVA (nivel1 36,77%, I=39,46): la
posterior ya no es softmax sobre centros k-means con tau
calibrado; las 12 familias se descubren suaves con mezcla
gaussiana EM esferica por familia sobre el codigo
decodificado (inicio centros k-means, 50 iteraciones,
pesos de mezcla y varianza por familia), y la posterior
de cada palabra es su responsabilidad EM. Grupo MAP de
la responsabilidad para pureza y descubrimiento de ley;
lectura suave argmax integrando posterior como antes;
excepcion confirmada, hechos y abstencion identicos.
Bytes enteros: centros 96 + varianzas/pesos 12 a 4 bits
= 6 en vez de tau 1, total +5 B sobre correccion1;
presupuesto de bytes a igual coste, control_revuelto
mismos bytes filas posterior permutadas, frecuencia y
constante iguales, retenido_ood sellado identico,
metrica_secundaria pureza/masa posterior/I, umbral de
metrica secundaria declarado en clausula 1,
umbral_numerico y puerta de PLAN.md sin mover:
enmascarada >= 35%, pureza >= 65%, <= 4,5 B/palabra,
nivel1 >= 55%, hechos >= 95%, excepciones >= 90%,
abstencion >= 95%, prof2 >= 50%, prof3 >= 45%, controles
prof3 <= 20% y enmascarada <= 22%, I >= 40. PARCIAL si
cruzan 1, 3 y 5. Fuera de la cadena, sin_tocar_cadena,
ronda 187 intacta, sin commit ni push por el agente
lateral; nada encolado a la cadena; la cadena elige.
sin_push, nada_encolado, mcp validate_plan kind='lateral'
antes de medir, checkpoint results-correccion2.json,
parada declarada, veredicto honesto, riesgos: EM puede
colapsar familias o sobreajustar codigo decodificado;
corpus pequeno y tecnico.
