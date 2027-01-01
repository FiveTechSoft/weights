# Plan lateral: auditoría en miniatura de Vorpal (2027-01-01)

Lateral fuera de cadena; ronda 187 intacta; nada encolado; sin push ni commit.
Antonio lanza la auditoría del plan proactivo 2027-01-01, todo con MCP.
Vorpal (ninachaubal/vorpal, Apache-2.0, commit 5430f81): pesos compilados
analíticamente, bancos tipados, atención como búsqueda condicional.
No copiar código ni pesos ajenos; no ejecutar código ajeno.

## Diseño (miniatura propia, una sola idea)
- Banco tipado + búsqueda condicional: rasgos en bloques tipados
  [banco A one-hot 16 | banco B one-hot 16 | sesgo], pesos W 33x16
  reescritos en forma cerrada (ridge, sin gradientes) desde episodios vividos.
- Dominio formal 1: resultado = (a + 2b) mod 16. Vividos 64 pares,
  sellados 192 pares nunca vistos (de 256).
- Dominio 2: resultado = (a + 5b + 3) mod 16, en su propio banco de
  salida tipado, sin reescribir el banco del dominio 1 (retención).
- Búsqueda condicional: argmax sobre el banco de salida (lookup).
- Procedencia declarada: estructura de bloques dada por el diseñador
  (cargada en bytes: W int8 = 528 B por dominio); la ley (coeficientes)
  se descubre de episodios, el aprendiz no conoce la fórmula.

## Puerta declarada antes de medir
1. MCP validate_plan 17/17 y round_status consistente.
2. Exactitud sellada dominio 1 >= 90 % en pares nunca vistos.
3. Control revuelto (salidas barajadas al ajustar) y control de sitio
   aleatorio (escribir en bancos permutados) cerca del azar (<= 20 %;
   azar 1/16 = 6,25 %).
4. Retención dominio 1 >= 90 % tras añadir dominio 2; dominio 2 sellado
   >= 90 %.
5. Tabla memorizada de igual o mayor tamaño (solo pares vividos) debe
   fallar en sellado (< 90 %): si iguala, negativo honesto.
6. Staging directo push-vorpal-auditoria-20270101/ verificado SHA-256,
   sin workflows ni data/nanowsp_key.npz. Sin push (lo lanza el padre).

## Controles y brazos
- Brazos: (a) banco tipado + lookup, (b) revuelto, (c) sitio aleatorio,
  (d) tabla memorizada, (e) azar 6,25 %, (f) control constante
  sin-cambio (pesos a cero, predice siempre lo mismo).
- Presupuesto de bytes a igual coste declarado; medida en retenido
  sellado nunca visto; métrica secundaria: bytes por dominio.
- Riesgos: estructura dada infla; se declara y se carga en bytes.
  Miniatura formal, no LLM; no prueba las cifras de Vorpal.
- Parada si no cruza: negativo honesto, retorno y corrección.
- Sin tocar ronda ni cadena: 187 intacta, nada encolado.
- Checkpoint: results.json y hashes permiten reanudar y reverificar.

## Retorno y corrección (v1 negativa honesta)
V1 banco aditivo: sellado 2,1 % frente a puerta 90 % — negativo, puerta
sin mover. Diagnóstico: sumar bancos no compone un desplazamiento cíclico.
Cambio único: búsqueda condicional composicional estilo Vorpal — lookup
tipado b->valor aprendido de episodios + banco de desplazamiento por a
(permutación cíclica aprendida de episodios a+0), compuestos en pesos.
Misma puerta: sellado >=90 %, revuelto y sitio aleatorio <=20 %,
retención >=90 % con dominio 2 en su banco, tabla <90 %.
Estructura de composición dada por el diseñador y cargada en bytes;
controles constante sin-cambio y azar igual. Checkpoint results2.json.
