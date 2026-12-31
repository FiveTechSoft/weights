# Lateral: foto animada, resaltar el cambio (2026-12-31)

Antonio el 2026-12-31: «en la foto animada no se aprecia la mejora, como
resaltar mas lo que cambia ?». La escena elaborada anterior se mantiene,
pero el cambio debe verse de un vistazo sin comparar paneles pequenos:
comparador grande antes/despues con cortina deslizante que barre sola al
abrir, parpadeo A/B, mapa de diferencias real por pixel amplificado,
anotaciones numeradas de que cambia (contorno de tinta, pinceladas,
cielo posterizado, paleta calida saturada, placebo que solo vira) y
estilo editado mas marcado por defecto (intensidad 100).

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta, sin push,
sin commit ni push, nada encolado, la cadena elige. Licencia y procedencia
primero: wspx/wspx-anime (Apache-2.0) solo referencia visual; no se copia
codigo ni imagenes ni pesos de terceros, todo es reimplementacion propia
procedural con escena sintetica declarada. MCP real del repo
(engine/wsplang_mcp_server.py) por stdio con validate_plan kind='lateral'
antes de construir, mas server_info y round_status de solo lectura: mcp.
Checkpoint: results.json reanudable por bloques (pagina, verificacion,
preview). Presupuesto de bytes: parche <= 262144 bytes de codigo+docs;
igual presupuesto para controles. Riesgos: exagerar hasta fingir Wan o
anime real, mapa de diferencias decorativo en vez de calculado de los
pixeles, cortina que no arranque sola, placebo que parezca edicion buena,
cifras no selladas como selladas. Parada declarada: si la pagina no
verifica en node o el placebo iguala al editado, parcial sin maquillar.
Retorno y correccion: si una clausula no cruza, volver al ultimo positivo,
cambiar una cosa con puerta nueva declarada antes y repetir sin mover
esta puerta.

## Piezas del parche (parche/, espejo de rutas del repo)

1. docs/libro/foto-animada.html — demo sin red: comparador grande
   antes/despues con cortina que barre sola y se arrastra, boton de
   parpadeo A/B, mapa de diferencias por pixel (base vs editada,
   amplificado x4, calculado con diffStats del nucleo), >= 5 anotaciones
   numeradas de lo que cambia, tres paneles base/editada/placebo
   sincronizados debajo, pesos reescribiendose por fit_tensor_closed_form
   sin gradiente, intensidad 100 por defecto, slogan y frase de Antonio,
   limites honestos.
2. Nucleo JS determinista verificable en node: pagina==node por hash,
   diffStats probado con pixeles sinteticos (identico = 0 cambio,
   distinto = fraccion cambiada > 0).
3. Cifras selladas ya medidas citadas sin inventar: 99,9 % con estructura
   frente a placebo -98,7 %; encoder aleatorio 3,28 % negativo honesto.
   Metrica de la pagina en retenido OOD: escenas selladas fuera de
   distribucion no usadas al ajustar.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de construir; (b) pagina
sin red, demo en marcha al abrir, cortina antes/despues con barrido
automatico y arrastre, parpadeo A/B, mapa de diferencias calculado por
pixel y >= 5 anotaciones de cambio presentes, intensidad por defecto
100; (c) nucleo identico pagina==node por hash, determinismo 2/2,
>= 150 frames sin errores en node, diffStats exacto en sinteticos;
(d) editado mas cerca del objetivo que base y placebo, placebo misma
norma, controles revuelto y constante peores; (e) limites honestos
visibles: miniatura CPU, escena sintetica, no Wan, sin GPU; (f) vista
previa actualizada con la pagina embebida verificada por relectura;
(g) sin tocar ronda 187, tests hash ni workflows, sin
data/nanowsp_key.npz. PARCIAL si falta una clausula de (b)-(f). NEGATIVO
si (c) y (d) fallan a la vez. Control revuelto y constante obligatorios.
Metrica secundaria: bytes de parche <= 262144. Umbral de metrica
secundaria declarado: <= 262144 bytes.
