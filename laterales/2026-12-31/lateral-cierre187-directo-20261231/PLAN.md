# Plan cierre 187 + Integra 1.0 ruta directa (2026-12-31 noche)

Objetivo: staging verificado listo para push sobre main vigente
47abffa, sin clon ejecutable, sin push ni commit por el subagente.
Antonio confirmo y mantuvo su confirmacion; no pedir mas.

Puerta declarada antes de medir (no se mueve):
1. Head remoto re-verificado al empezar y al cerrar staging.
2. Cada fichero del staging verificado contra remoto por lectura:
   nuevo o distinto; ninguno igual; ninguno que revierta trabajo
   posterior a la base (web directa 42c5bc5 incluida).
3. MCP real validate_plan 17/17 con salida registrada.
4. Staging paths+paths-nul, identidad SHA-256 contra fuente,
   trozos por tamano, sin workflows, sin tests hash, sin
   data/nanowsp_key.npz, sin binarios ni caches.
5. Veredicto honesto: ronda 187 NEGATIVA; 1.0 no se declara
   hasta push + CI. Suite del cierre ya medida en el clon
   anterior (3059 passed); en ruta directa no se re-ejecuta
   codigo del staging, se declara ese limite.

## Controles y brazos
- Brazos de comparacion: (a) staging viejo 128 ficheros,
  (b) staging directo corregido, (c) main remoto vigente.
- Controles declarados: control revuelto/apagado equivalente =
  fichero que revertiria la web directa 42c5bc5 debe quedar
  fuera y no debe cruzar; control constante o sin-cambio =
  head remoto identico al empezar y al cerrar; sin memoria =
  comparacion solo por blob SHA contra remoto, sin fiarse del
  informe anterior.
- Medida en retenido o fuera de distribucion: ficheros no
  tocados en main desde la base d1092fc (retenidos) frente a
  tocados despues (fuera de distribucion del staging viejo).
- Presupuesto de bytes a igual coste: bytes leidos/contados
  por fichero; trozos de push por tamano bajo el limite 413.
- Umbral numerico de la puerta: 127/127 ficheros verificados
  nuevo-o-distinto, 0 iguales, 0 reversiones, 0 workflows,
  0 data/nanowsp_key.npz. Metrica secundaria: identidad
  SHA-256 127/127 y head final = 47abffa.
- Riesgos declarados antes de medir: revertir web directa,
  main movido durante el staging, limite de tamano de push,
  suite no re-ejecutada en ruta directa.
- Parada declarada si no cruza: si algun fichero revierte o el
  head se mueve tocando el parche, parar, no dejar staging
  como listo y declarar parcial/negativo.
- Checkpoint o reanudacion: comparacion-remoto.json guarda el
  estado por fichero para reanudar sin repetir lecturas.
- Nada encolado a la cadena; la cadena elige la 188. Sin
  tocar la ronda en curso ni la cadena: lateral de cierre,
  ronda 187 ya medida NEGATIVA, sin push ni commit.
- Puerta numerica: >= 100 % de ficheros verificados y
  <= 0 reversiones; secundaria >= 100 % identidad SHA-256.
