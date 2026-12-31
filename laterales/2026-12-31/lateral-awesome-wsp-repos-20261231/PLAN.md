# Lateral: todos los repos de Awesome-Weight-Space-Learning (2026-12-31)

Antonio el 2026-12-31: «revisa todos los repos citados en
https://github.com/Zehong-Wang/Awesome-Weight-Space-Learning
y veamos que es aplicable para wsplang».

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push, sin commit ni push, nada encolado, la cadena elige.
Licencia y procedencia primero: sin licencia clara no se copia
ni se enlaza codigo; solo idea con reimplementacion propia.
MCP real del repo (engine/wsplang_mcp_server.py) por stdio con
validate_plan kind='lateral' antes de medir, mas server_info y
round_status de solo lectura: mcp. Checkpoint: repos.json
reanudable por bloques. Presupuesto de bytes: bytes leidos
contados por repo (README), igual presupuesto de lectura.
Riesgos: lista enorme y heterogenea (vision, INR, difusion),
muchos repos sin licencia, enlaces muertos, duplicados por
seccion; no ejecutar codigo de terceros.
Parada declarada: si un repo no se puede verificar, se declara
no verificado y no se inventa licencia ni cifra; negativo si
la cobertura verificada < 90 % de repos unicos.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes y repetir sin mover esta puerta.

## Metodo

1. Extraer del README todos los enlaces github.com, deduplicar
   por owner/repo, conservar seccion y titulo citado.
2. Por repo: descripcion, licencia declarada, lenguaje,
   actividad (ultimo push/estrellas si consta), que hace.
3. Aplicabilidad a WSP-Lang (leer/comparar/editar pesos de LLM
   sin gradiente, NanoWSP sintetico, MCP): alta / media / baja
   / nula, con el porque en una linea.
4. Candidatos: solo ideas aplicables con puerta falsable
   declarada (brazo candidato frente a control revuelto y
   constante/baseline, retenido ood sellado, umbral numerico),
   nada encolado. metrica secundaria: bytes que viajan.
   Umbral de metrica secundaria declarado: candidato solo si
   su puerta cabe en <= 4096 bytes de artefacto o declara su
   coste. Control revuelto y constante en cada puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si: cobertura >= 90 % de repos unicos con licencia y
aplicabilidad verificadas o declaradas no verificadas con
motivo; tabla completa en INFORME.md; candidatos con puerta
falsable y licencia compatible o idea-only; veredicto honesto.
PARCIAL si cobertura 70-90 %. NEGATIVO si < 70 %.
