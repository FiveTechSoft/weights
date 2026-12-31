# Paridad escala/difusión con wspx: qué hay y qué falta

Tecnología para mejorar la vida de todos. Un modelo estático de
IA está muerto. Los modelos de IA nuestros están vivos.

Ya en parche (miniatura CPU verificada, lateral 2026-12-31):
`fit_tensor_closed_form` (ajuste cerrado de rebanada convolucional
con placebo misma norma y manifiesto) y `live_weight_serving`
(edición por trozos de tensor grande con memoria acotada, swap
atómico de versión en vivo, rollback byte-exacto).

Huecos honestos: sin GPU no hay Wan ni vLLM real ni 1T
parámetros; la miniatura de difusión usa encoder con estructura
declarada, no un VAE entrenado. Siguiente paso con puerta: la
misma op sobre un VAE/difusión pequeño entrenado que quepa en
CPU/RTX 3060, render pareado base/editado/placebo y juicio ciego.
