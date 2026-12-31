# Musica viva: el modelo compone y aprende

Un modelo miniatura crea musica y aprende de frases vividas.
Tras cada frase reescribe sus 138 pesos con ridge en formula
cerrada, sin gradientes ni maestro: los pesos se mueven en
vivo, y en la pagina dinamica se ven las barras cambiar.

Conforme su acierto de validacion cruza el umbral declarado,
la melodia crece por curriculo: 4 notas, 8 con pausas, 16 con
duraciones y emocion, 32 con segunda voz. La complejidad crece
por curriculo declarado, no se afirma emergencia espontanea.

Puedes seleccionar la emocion (alegre, triste, calmo, tenso),
la densidad de pausas objetivo y el tempo objetivo. Los sesgos
de preferencia del modelo aprenden dinamicamente hacia tu
eleccion tras cada frase.

## Probarlo

- Pagina dinamica con audio: `docs/libro/musica-viva.html`
  (corre en el navegador, sin backend, nivel online D).
- Ejemplo en Python, solo stdlib:

```bash
python3 examples/musica_viva.py --quick
```

## Limite honesto

Miniatura diatonica: la ley musical y los rasgos son dados, los
valores los descubre viviendo frases de un mundo simulado y
declarado. La emocion es una condicion de la ley, no un
sentimiento. No es un compositor general y no se mide gusto.
Lo medido: acierto sellado de siguiente nota, pausa y duracion,
crecimiento por etapas y adaptacion a pausa y tempo objetivo.
