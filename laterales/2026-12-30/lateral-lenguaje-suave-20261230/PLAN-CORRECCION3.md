# Correccion3 lenguaje suave (2026-12-30)

Retorno a correccion1 (tau calibrado en vida, nivel1
36,77%, I=39,46, NEGATIVO) y una sola cosa cambia: el
descubrimiento de asignacion grupo->valor y coeficientes
maximiza la masa suave esperada de la respuesta correcta
en las 800 frases de vida bajo la posterior calibrada,
busqueda local desde la solucion dura (intercambios de
asignacion y valores de coeficiente, hasta no mejorar),
en vez de maximizar acierto duro. Lectura suave argmax,
excepcion confirmada, hechos, abstencion, corpus frases
reales y codigo comprimido identicos. Presupuesto de
bytes a igual coste: bytes enteros como correccion1,
control_revuelto mismos bytes posterior permutada,
frecuencia y constante iguales, retenido_ood sellado
identico, metrica_secundaria pureza/masa posterior/I,
umbral de metrica secundaria declarado en clausula 1,
umbral_numerico y puerta de PLAN.md sin mover:
enmascarada >= 35%, pureza >= 65%, <= 4,5 B/palabra,
nivel1 >= 55%, hechos >= 95%, excepciones >= 90%,
abstencion >= 95%, prof2 >= 50%, prof3 >= 45%, controles
prof3 <= 20% y enmascarada <= 22%, I >= 40. PARCIAL si
cruzan 1, 3 y 5. Fuera de la cadena, sin_tocar_cadena,
ronda 187 intacta, sin commit ni push por el agente
lateral; nada encolado a la cadena; la cadena elige.
sin_push, nada_encolado, mcp validate_plan kind='lateral'
antes de medir, checkpoint results-correccion3.json,
parada declarada, veredicto honesto, riesgos: optimo
local desde solucion dura; masa esperada puede preferir
salidas frecuentes; corpus pequeno y tecnico.

Defecto declarado de correccion1: el brazo B leia la
posterior sin calibrar (defecto ligado al definir la
funcion); correccion3 lee la posterior calibrada de
verdad. El veredicto de correccion1 queda como medido,
con este defecto anotado.
