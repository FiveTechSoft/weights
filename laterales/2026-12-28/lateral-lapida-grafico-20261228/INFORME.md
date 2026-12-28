# ¿Conclusiones nuevas del gráfico de la lápida de Arjona? — PARCIAL (2026-12-28)

Lateral fuera de cadena, ronda 187 intacta, nada encolado, sin commit/push.
Puerta en PLAN.md validada con MCP `validate_plan` kind=lateral (ok, sin
ausencias); `round_status` consistente (spec §9.151, test ronda 187).
Texto protegido: extracción solo en /tmp, citas breves, nada volcado.
Medido sobre el diagrama de medidas del libro (p. 67) y su descripción;
la foto de la piedra (p. 66) es de bajo contraste y no permite medir el
grabado original: todo lo siguiente es sobre la reconstrucción publicada,
no sobre la piedra. Sefirot/senderos/letras como significados = lectura
de los autores; geometría y rótulos = medido/declarado.

## Geometría reconstruida
Losa cuadrada 750×750 mm. Estrella {12/5} continua (paso 5, mcd(12,5)=1:
un solo trazo) en círculos R=240 y R=205 mm; radios rotulados 169, 144,
120, 102,5; cuadrado central 230; 4 círculos de cuadrante r=50; cajas de
letra 55 con Alef al norte, Mem al oeste, Shin al este y sur vacío;
12 prolongaciones de las cuerdas hasta los bordes.

## Deducciones reales (comprobables, no declaradas así en el libro)
1. **Dos cadenas ÷√2**: 240→169,7→120 y 205→145,0→102,5 reproducen los
   seis radios rotulados con error ≤1 mm (169 y 144 son el redondeo).
   Cada paso divide el área del círculo por 2. Control barajado (6 radios
   uniformes 100–240, 20.000 sorteos): 4 pares a <1% de √2 ocurren con
   p=0,001. Pero es lo que produce cualquier construcción con cuadrados
   inscritos (diagonal = lado·√2): deducción real, implícita en la
   construcción, no un código nuevo. Por eso no cruza la puerta POSITIVO.
2. **La orientación está codificada y la simetría rota a propósito**:
   estrella sola D12 (24 simetrías); con cuadrado y 4 círculos D4 (8);
   con 3 letras distintas N/E/W y el sur vacío, simetría trivial (1).
   La pieza se puede orientar sin ambigüedad (Alef = norte) y el hueco
   sur es información, no descuido: es el cuarto puesto vacío.
3. **La quiralidad no está en la estrella**: {12/5} y su espejo {12/7}
   son el mismo conjunto de cuerdas; el sentido levógiro que notan los
   autores lo llevan solo las 12 prolongaciones a los bordes y las
   letras. Sin prolongaciones, el giro es indeducible.
4. **Economía generativa**: ~8 parámetros (centro, 240, 205, paso 5,
   cuadrado 230, r=50, 3 letras) generan 48+48 intersecciones de cuerdas
   en 4 radios exactos por estrella (R240: 124,23/87,85/71,73/64,31, ×12
   cada uno) y los núcleos que el libro lee como DRE-4/3/2 y convexo.
   Pocos bytes, muchas relaciones: eso sí es «inteligencia» de la forma,
   y es combinatoria forzada, no mensaje oculto.

## Lo que no se deduce (pareidolia medida)
- **Proporción áurea**: ningún par de radios cae a <1% de φ; a <2% caen
  los que espera el azar (control anterior p≈0,50). No hay φ.
- **Asignaciones simbólicas**: poner 10 sefirot etiquetadas en 12 vértices
  admite 239.500.800 asignaciones; 22 letras en 22 senderos, 22! ≈
  1,12×10^21. El libro ofrece 32 lecturas y formas hasta la 50: con ese
  espacio de elección, encontrar «la» correspondencia no prueba nada sin
  una regla fijada antes. El control barajado produce lecturas igual de
  «exactas».
- Nada en la geometría deduce Mesa de Salomón, templarios ni tesoro:
  eso exige documentos, no compás.

## Veredicto según puerta: PARCIAL
Sí se deducen cosas no escritas así en el libro —cadenas ÷√2/área mitad,
orientación codificada con sur vacío, quiralidad solo en las
prolongaciones, economía de parámetros—, pero todas son consecuencias
forzadas de la construcción con compás y escuadra (baseline genérico),
no un mensaje nuevo ni una conclusión histórica. Lo simbólico queda
indeterminado por explosión combinatoria de asignaciones.

Candidato sin encolar: medir la piedra original (foto de alto contraste
o calco) y contrastar los radios rotulados contra el grabado real; si
169/144 se desvían >2 mm de ÷√2 en la piedra, la cadena es de la
reconstrucción, no del grabador. Mejora MCP: ninguna necesaria;
validate_plan lateral bastó.
