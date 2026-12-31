# Foto animada: resaltar el cambio (2026-12-31)

**POSITIVO en su puerta, todo con MCP** (`validate_plan` 17/17 antes de
construir; `server_info`, `round_status`). Lateral fuera de cadena, ronda
187 intacta, nada encolado, sin push.

Fácil: antes había que comparar tres paneles pequeños y el cambio se
perdía. Ahora se ve de un vistazo, de tres maneras a la vez:

1. **Cortina antes/después grande** que barre sola al abrir (ANTES a la
   izquierda, DESPUÉS a la derecha) y se arrastra con el dedo o el ratón.
2. **Parpadeo A/B**: un botón alterna base y editada en el mismo sitio;
   lo que salta a la vista es exactamente lo que cambia.
3. **Mapa de diferencias calculado por píxel** (base vs editada,
   amplificado ×4): negro = igual, color = ha cambiado, con el % de
   píxeles cambiados en vivo. No es decoración: sale de los píxeles
   reales de los dos paneles (`diffStats` en el núcleo).

Además, 5 anotaciones numeradas sobre la imagen dicen qué mirar: cielo
posterizado en bandas, contorno de tinta grueso, pinceladas visibles,
paleta cálida saturada, y que la escena no se mueve (solo cambian los
pesos del codificador; el placebo con el mismo tamaño de cambio solo
vira a verde). El estilo editado va más marcado por defecto: intensidad
100, pinceladas y bandas más fuertes, contornos más gruesos.

Verificado en node con el núcleo idéntico de la página (hash en
results.json): 150 frames de dibujo real sin errores (1.269.850
llamadas, stub de canvas), 25 mapas de diferencias calculados durante la
verificación, `diffStats` exacto en sintéticos (idéntico = 0 cambio;
1 de 2 píxeles distinto = 50 % cambiado), determinismo 2/2 y regeneración
byte-idéntica, distancia base 2,256 → editado 0,002, placebo misma norma
2,826, revuelto 3,361, constante 2,385. Página de 26.988 bytes, sin red.
Vista previa actualizada: tarjeta «Foto animada WSP-Lang» con el
comparador, 11 páginas embebidas, relectura byte a byte.

Límite honesto, visible en la página: miniatura CPU con escena sintética
procedural declarada, no Wan ni foto real convertida a anime; sin GPU no
hay difusión real y sin captura en navegador real. Parche sin aplicar a
la web pública; vista previa privada sí actualizada:

https://muse.ai/files/1206987052509189/1219816050515559/83ptpjg9h0y9c8xs0f7wnfmt/web-nueva-wsplang-preview.html
(caduca 2027-01-02; cualquiera con el enlace puede abrirlo; puede
descargarse en vez de abrirse: abrirlo desde Descargas).
