# Awesome-Weight-Space-Learning: todos los repos y que es aplicable a WSP-Lang

Fecha: 2026-12-31. Lateral fuera de la cadena, ronda 187 intacta,
nada encolado, sin push. MCP real usado antes de revisar:
validate_plan kind='lateral' 17/17 (mcp_validate.json), mas
server_info y round_status de solo lectura.

## Veredicto: POSITIVO (puerta de cobertura)

La lista (Zehong-Wang/Awesome-Weight-Space-Learning, MIT, 167
estrellas al leerla) cita 186 entradas, 127 enlaces «Code» y 112
enlaces a github.com que deduplican a **73 repos unicos**
(incluidos el nuestro, FiveTechSoft/weights, y la propia lista).
Revisados los 73 por lectura de su pagina (4 bloques en paralelo)
y reintento por conector GitHub de los que dieron 429:
**70/73 verificados (95,9 % >= 90 % de la puerta)**. Tres estan
muertos/no publicos y se declaran, sin inventar: tulerfeng/PudNet
(404), inrainbws/wsr.pytorch (404), Lornatang/SMASH-PyTorch (no
existe/no visible). Licencia y procedencia primero: sin licencia
clara = idea-only, no copiar codigo ni pesos. Nada ejecutado de
terceros.

## Lectura facil

La lista es sobre todo **vision e INR** (campos neuronales de
imagen/3D) e **hiperredes entrenadas**: generar pesos entrenando
otra red grande, justo lo contrario de nuestro camino barato.
Lo aplicable de verdad se concentra en tres ideas que se repiten:

1. **Simetrias**: los pesos tienen permutaciones (y rotaciones,
   escalas) que no cambian la funcion. Comparar/fusionar/editar
   sin alinear o sin invariancia produce falsos negativos.
2. **Edicion LLM sin gradiente con control de igual norma**: es
   nuestro metodo; fuera tambien lo hacen (conceptcountry,
   weight-space-lp, lm_understand-logs) y la lista ya nos cita.
3. **Auditoria anti-autoengano**: generar pesos puede ser
   memorizar checkpoints (weight_memorization); cercania en pesos
   no es misma funcion (Structure_is_not_enough).

## Candidatos con puerta (nada encolado; la cadena elige)

Orden practico, todos con control revuelto/constante y sellado:

1. **Canonizacion por simetria en el MCP** (git-re-basin MIT,
   deep-align MIT, augmentations MIT; RotationSymmetry y
   SchurNet idea-only sin licencia): alinear permutacion/rotacion
   antes de comparar, fusionar o trasplantar deltas. Puerta:
   modelo permutado/rotado al azar se recupera y rinde como el
   original en sellado; alineacion revuelta no mejora.
2. **Especificacion de simetrias por tensor** (universal_neural_
   functional idea-only, nfn MIT, Monomial-NFN MIT, scalegmn MIT):
   declarar que ejes comparten permutacion/escala y validar que
   la lectura es invariante. Puerta: permutaciones declaradas
   conservan salidas NanoWSP, las no declaradas las rompen, sin
   falsos positivos en sellado.
3. **Edicion LP dispersa** (nathanrs/weight-space-lp, MIT):
   dada una direccion, un programa lineal elige neuronas y
   magnitud de una edicion rango-1 en down_proj; declara igualar
   la edicion manual con 8x menos pesos cambiados en ~1 min.
   Puerta: bate en sellado a steering constante de igual norma y
   a v revuelto; si el constante empata, ganancia nula declarada.
4. **Control de igual norma obligatorio + auditoria de
   memorizacion** (conceptcountry Apache-2.0; weight_memorization
   idea-only): toda edicion/generacion MCP reporta su placebo de
   igual norma y bate a ruido, ensemble y checkpoint mas cercano
   en sellado, o veredicto memorizacion.
5. **Doble distancia: estructural y conductual**
   (Structure_is_not_enough, MIT): MSE bajo en pesos no basta;
   rechazar reconstrucciones con conducta mala en consultas
   separadas. Puerta: casos sellados MSE-bajo/conducta-mala
   rechazados; revuelto/constante no pasa.
6. **Nowcasting de trayectorias** (nino MIT, WNN idea-only):
   predecir el siguiente checkpoint desde los pasados = oraculo
   de entrenamiento estandar sin pagar todos los pasos. Puerta:
   en trayectoria sellada bate a extrapolacion lineal y a
   ultimo-estado constante; orden temporal revuelto fracasa.
7. **Protocolo de lectura de pesos sellado** (lm_understand-logs,
   CC-BY/MIT mixta): que tarea/idioma codifican estos pesos, sin
   forward si se declara, con abstencion fuera de mundo. Puerta:
   acierto sellado > azar y > pesos revueltos/constantes.
8. **Zoo propio como oraculo** (ModelZooDataset CC-BY datos,
   Implicit-Zoo MIT): poblacion NanoWSP con funcion y procedencia
   conocidas para validar lectores. Puerta: predecir funcion/
   factor en familias selladas > constante y > revuelto.
9. **Diagnostico espectral barato** (ww-trends-2021, MIT en
   README sin fichero): metricas espectrales por matriz en
   model_report. Puerta: correlacion predeclareda con exito/dano
   de ediciones selladas; espectro revuelto mata la senal.
10. **Interfaz spec->programa local** (programasweights, MIT SDK):
    bundle .wspl autocontenido con hash y ejecucion offline via
    MCP. Puerta: specs selladas sin red; spec revuelta y programa
    constante fallan; cualquier llamada de red = fallo.
11. **Generacion en miniatura** (hypercl Apache-2.0, ppuda MIT,
    RPG Apache-2.0, hyperformer Apache-2.0, hyperstyle MIT,
    ghn3 MIT): codigo de tarea/arquitectura -> pesos NanoWSP,
    solo miniatura sin hardware costoso. Puerta: tarea/
    arquitectura sellada funcional, retencion >=90 % tras tarea
    nueva, codigo revuelto y constante a azar.
12. **Huella invariante barata** (nws BSD-3, DeepSets Apache-2.0,
    uGNN MIT, path-sgd idea-only): rodajas/pooling/grafo/norma de
    caminos para clasificar procedencia sin entrenar. Puerta:
    invariancia exacta a permutacion, clasificacion sellada sobre
    azar, revuelto a azar.

## Tabla completa (73)

Licencia = declarada en la pagina/fichero; «idea-only» = sin
licencia clara, no copiar. Aplicabilidad: A alta, M media,
B baja, N nula/no evaluable.

### Bloque 1
| Repo | Licencia | Que es | Apl. |
|---|---|---|---|
| AllanYangZhou/nfn | MIT | Capas equivariantes a permutacion para leer pesos MLP/CNN, 96★ | A |
| AllanYangZhou/universal_neural_functional | idea-only | Funcionales universales, perm_spec por tensor/eje, 56★ | A |
| AvivNavon/DWSNets | MIT | Arquitecturas equivariantes en espacio de pesos, 91★ | M |
| AvivNavon/deep-align | MIT | Alineacion equivariante de pesos (re-basin), 4★ | A |
| AvivSham/deep-weight-space-augmentations | MIT | Aumentos que preservan funcion, 9★ | A |
| AvivSham/pFedHN | idea-only | Hiperred federada personalizada, 199★ | B |
| BIT-DA/W-Diff | idea-only | Difusion de pesos futuros, RTX 4090, 4★ | B |
| CVLAB-Unibo/inr2vec | MIT | Representaciones INR de formas 3D, 61★ | B |
| CalculatedContent/ww-trends-2021 | MIT (README) | WeightWatcher: calidad desde espectro sin datos, 3★ | M-A |
| EmilienDupont/neural-function-distributions | MIT | Distribuciones de funciones/INR generativas, 153★ | B |
| FiveTechSoft/weights | MIT | **El nuestro**: WSP-Lang, NanoWSP, MCP, sellado/placebo, 15★ | ref |
| Fsoft-AIC/MAGEP-NFN | CC BY-NC-SA 4.0 | NFN polinomico equivariante; no copiar en MIT, 0★ | M |
| GustikS/NeuraLifting | MIT | Compresion sin perdida CNN por lifting, 2★ | B |
| HSG-AIML/ICLR_WSL_2025-Structure_is_not_enough | MIT | MSE estructural no basta; perdida conductual, 1★ | A |
| HSG-AIML/NeurIPS_2021-Weight_Space_Learning | idea-only | Representacion autosupervisada de pesos-zoo, 22★ | M |
| HSG-AIML/NeurIPS_2022-Generative_Hyper_Representations | MIT | Hiper-representaciones generativas, muestrear pesos no vistos, 19★ | M |
| HSG-AIML/SANE | idea-only (sin fichero) | Weight space learning escalable/versatil ICML24, 38★ | M |
| HeartyHaven/Bench-DoReMi | MIT | ¿LLM reparan modelos de dominio editando pesos? harness+resultados, 6★ | A |
| Hypabolic/HypaNet | MIT | Redes programadas a mano vs entrenadas (doom loops), 13★ | A |

### Bloque 2
| Repo | Licencia | Que es | Apl. |
|---|---|---|---|
| IBM/NeuronAlignment | Apache-2.0 | Alinear neuronas por correlacion, archivado, 16★ | M |
| JeanDiable/EquiGen | idea-only | Generacion few-shot INR equivariante+difusion, 10★ | M |
| JiauZhang/hyperdreambooth | MIT | Hiperred LoRA para Stable Diffusion, WIP, 175★ | B |
| JurrivhLeon/Functa_pytorch_version | idea-only | Functa: dato como modulacion SIREN, 1★ | B |
| Lornatang/SMASH-PyTorch | no existe | SMASH hiperred NAS; repo no visible | N |
| MathematicalAI-NUS/Monomial-NFN | MIT | NFN equivariante permutacion+escala, 2★ | M |
| ModelZoos/ModelZooDataset | CC-BY 4.0 datos | 27 zoos, 50.360 modelos con metricas, 63★ | A oraculo |
| ModelZoos/ViTModelZoo | idea-only | 250 ViT preentrenados/fine-tuned, 1★ | M |
| NUS-HPC-AI-Lab/Neural-Network-Diffusion | idea-only | p-diff: autoencoder+difusion de pesos, 1059★ | M |
| NUS-HPC-AI-Lab/Recurrent-Parameter-Generation | Apache-2.0 | RPG: tokens de pesos+prototipos, hasta LoRA LLM, 250★ | A-M |
| Neurips21Permutation/PermutationInvariance | idea-only | Permutacion y conectividad lineal, 0★ | M |
| RikiyaT/lm_understand-logs | CC-BY/MIT/GPL mixta | Logs LLM que lee/escribe/edita pesos, 1386★ | A |
| SamsungSAILMontreal/ghn3 | MIT | GHN predice init de arquitecturas ImageNet, archivado, 38★ | M |
| SamsungSAILMontreal/nino | MIT | NiNo predice pesos futuros desde 5 estados; merging ViT/Qwen3, 32★ | A |
| SanderGielisse/MWT | idea-only | Meta-init SIREN clasificacion INR, 15★ | B |
| VinAIResearch/HyperInverter | BSD-style VinAI | Hiperred inversion StyleGAN CVPR22, 118★ | B |
| WSP-Scope/WSP-Scope-Project | idea-only (sin fichero) | Exploring WSP: 16 busquedas agente Qwen3.5 0.8B/9B, 18★ | A |
| YihuaJerry/ICM-LoRA | idea-only (sin fichero) | In-Context Meta LoRA Generation IJCAI25, 36★ | M-A |
| Zehong-Wang/Awesome-Weight-Space-Learning | MIT | La lista misma, 167★ | indice |

### Bloque 3
| Repo | Licencia | Que es | Apl. |
|---|---|---|---|
| autonomousvision/graf | MIT | GRAF GAN+NeRF imagen 3D, 406★ | B |
| basiralab/uGNN | MIT | Modelos como grafo pesos-aristas, GNN unificada, 1★ | M |
| bneyshabur/path-sgd | idea-only | Optimizacion normalizada por caminos, 19★ | M |
| boyazeng/weight_memorization | idea-only | Generar pesos = memorizar checkpoints, 23★ | A |
| chrhenning/hypercl | Apache-2.0 | Continuo con hiperred, embedding tarea->pesos, 173★ | M-A |
| conceptcountry/weight-space-programming | Apache-2.0 | Edicion sin gradiente Qwen 27B + control igual norma, 47★ | A |
| ddrous/warp | idea-only | RNN lineal en espacio de pesos, 10★ | M |
| ege-erdogan/weightflow | idea-only | Flujo sobre trayectorias MLP, tesis, 6★ | B-M |
| facebookresearch/ppuda | MIT archivado | GHN arquitectura->pesos <1s, DeepNets-1M, 490★ | M-A |
| g1910/HyperNetworks | GPL-3.0 | HyperNetworks clasico ResNet/CIFAR, 283★ | B |
| gabrieleilertsen/nws | BSD-3 | Diseccion: 16k CNN, clasificar desde rodajas, 18★ | M-A |
| google-research/google-research | Apache-2.0 raiz | Monorepo general, sin subproyecto atribuible, 39970★ | N |
| inrainbws/wsr.pytorch | 404 | Weight space representation neural field; muerto | N |
| jjh6297/WNN | idea-only | Nowcasting de pesos en entrenamiento, 19★ | M |
| jkalogero/scalegmn | MIT | Metarredes equivariantes permutacion+escala, 24★ | A |
| manzilzaheer/DeepSets | Apache-2.0 | Funciones invariantes a permutacion, 325★ | M |
| maorash/NeRN | MIT | Representaciones neuronales de redes ICLR23, 47★ | M |
| mkofinas/neomlp | idea-only (sin fichero) | MLP->NeoMLP atencion neural fields, 5★ | B |
| mkofinas/neural-graphs | idea-only (sin fichero) | GNN equivariantes para redes ICLR24 oral, 85★ | M |

### Bloque 4
| Repo | Licencia | Que es | Apl. |
|---|---|---|---|
| nathanrs/weight-space-lp | MIT | Edicion LP dispersa rango-1 down_proj Qwen3.5-0.8B, 59★ | A |
| ofsoundof/dhp | MIT | Hiperred poda diferenciable CNN, 58★ | B |
| pawni/BayesByHypernet | idea-only | Incertidumbre bayesiana por hiperred TF1.7, 66★ | B |
| programasweights/programasweights-python | MIT SDK | Spec lenguaje natural -> programa neuronal local, 388★ | A interfaz |
| qimaqi/Implicit-Zoo | MIT | Dataset INR imagen/3D etiquetado, 25★ | M |
| rabeehk/hyperformer | Apache-2.0 | Hiperred adapters multitarea T5, 160★ | M |
| samuela/git-re-basin | MIT | Fusion modulo permutacion, 519★ | A |
| samuelepapa/spatial_functa | idea-only | Spatial Functa no oficial inestable, 3★ | B |
| simeetnayan81/hypergan-pytorch | MIT | HyperGAN LeNet CIFAR, 0★ | B |
| ssumin6/pigan | idea-only | pi-GAN 3D SIREN RTX, 1★ | N |
| tsinghua-fib-lab/GPD | idea-only | Difusion parametros ciudad nueva few-shot, 61★ | M idea |
| tulerfeng/PudNet | 404 | Generar parametros ConvNet; muerto | N |
| yilundu/gem | idea-only | Manifolds campos neuronales multimodales, 66★ | B |
| yonatansverdlov/SchurNet | idea-only | Equivariancia permutacion via Schur, 4★ | A idea |
| yuval-alaluf/hyperstyle | MIT | Hiperred modula StyleGAN por imagen, 1025★ | M |
| zhengzaiyi/RotationSymmetry | idea-only | Rotacion (no solo permutacion) fusion Transformer, 6★ | A idea |

## Limites honestos

Revision por pagina/README y fichero de licencia, sin ejecutar
codigo de terceros ni verificar sus cifras: estrellas y
afirmaciones son las declaradas. «Sin licencia visible» significa
que no consta en pagina ni fichero raiz comprobado, no que no
exista en subcarpetas. La mayoria exige entrenar sobre zoologicos
o GPU: aplicable como idea/miniatura, no como dependencia.
Candidatos sin encolar; la cadena elige.

## Mejora MCP propuesta

Ver MCP-PROPUESTA.md: herramienta de simetrias
(perm_spec + canonizacion) y auditoria de edicion (control igual
norma + doble distancia) nacidas de esta revision.
