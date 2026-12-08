# Checkpoints de TDV

Esta carpeta reúne los pesos y registros de las corridas usadas para estudiar Total Deep Variation (TDV) con ruido gaussiano y Poisson. Los entrenamientos propios se realizaron con [Training-TDV](https://github.com/Paul0112/Training-TDV). También se conservan los pesos gaussianos publicados por los autores de [TDV](https://github.com/VLOGroup/tdv).

## Diagnóstico

En [`diagnostico/`](diagnostico/) están las corridas exploratorias y los estados intermedios usados para estudiar la estabilidad del entrenamiento y la sensibilidad del algoritmo.

- `diag_*` contiene corridas cortas de P-P y P-L2 para inspeccionar los gradientes y comparar configuraciones, como el número de pasos de reconstrucción.
- `paso_*` contiene corridas que capturaron un evento de entrenamiento en `evento_paso.pth`. El análisis de amplificación del gradiente por etapas queda en `sensibilidad_paso.json`.
- `test_5k_*` y otras variantes registran las primeras pruebas con ruido Poisson, las comparaciones de implementación del proximal y varios estados intermedios de entrenamiento.
- [`sensibilidad_s.json`](diagnostico/sensibilidad_s.json) y [`sensibilidad_s_mb1.json`](diagnostico/sensibilidad_s_mb1.json) recogen comparaciones de sensibilidad al número de pasos $S$.

Los experimentos se describen en [Diagnósticos](../docs/ppts/entrenamiento_tdv_estabilidad_gradientes.md) y en sus [comparaciones posteriores](../docs/ppts/entrenamiento_tdv_convergencia_comparacion.md).

## Inferencia

En [`inferencia/`](inferencia/) están los pesos usados en reconstrucciones, barridos de ruido y comparaciones. Hay corridas gaussianas y Poisson, con niveles de entrenamiento fijos y variables. Para ubicar los modelos de la comparación principal:

| Modelo | Escala de grises | Color |
| --- | --- | --- |
| TDV gaussiano oficial (G-L2) | [Pesos oficiales en gris](inferencia/gg_sigma25_100k/tdv3-3-25-f32-gray.pth) | [Pesos oficiales en color](inferencia/gg_sigma25_100k/tdv3-3-25-f32-color.pth) |
| P-L2 uniforme, 100 mil iteraciones | [Corrida en gris](inferencia/pl2_gray_uniform_p5_100_s0_100k/) | [Corrida en color](inferencia/pl2_uniform_p5_100_s0_100k/) |
| P-P uniforme, 100 mil iteraciones | [Corrida en gris](inferencia/pp_gray_uniform_p5_100_s0_100k/) | [Corrida en color](inferencia/pp_uniform_p5_100_s0_100k_resumable/) |

G-L2 usa fidelidad cuadrática y se entrenó con ruido gaussiano. P-L2 y P-P se entrenaron con ruido Poisson y usan fidelidad cuadrática y Poisson, respectivamente. Las cuatro corridas Poisson del informe se entrenaron con un *peak* uniforme entre 5 y 100. **TDV + Anscombe** reutiliza los pesos gaussianos oficiales y aplica la transformación durante la inferencia.

El notebook [`checkpoints_inference.ipynb`](../notebooks/checkpoints_inference.ipynb) muestra cómo usar los pesos. Las figuras y métricas de las comparaciones se encuentran en [`docs/results/`](../docs/results/).

## Archivos de una corrida

| Archivo | Contenido |
| --- | --- |
| `best.pth` | Pesos y configuración del checkpoint que obtuvo el mejor PSNR de validación durante la corrida. |
| `last.pth` | Pesos y configuración de la última evaluación guardada. Para reproducir una comparación, usa el archivo que indica su protocolo. |
| `resume.pth` | Estado completo para continuar el entrenamiento con Training-TDV. Incluye los pesos y el estado del optimizador, entre otros datos. |
| `config.json` | Argumentos de la corrida, como la semilla, los canales, la degradación de entrenamiento y el número de iteraciones solicitado. El campo `config` del checkpoint describe el modelo guardado. |
| `history.json` | Historial de evaluaciones durante el entrenamiento. |
| `estado.json` | Resumen de avance y estado de la corrida, con iteraciones realizadas, rechazos y rebobinados cuando están registrados. |
| `traza.npy` | Registro numérico por iteración para analizar el entrenamiento. |
| `diagnostico.jsonl` | Registro de eventos de diagnóstico. Algunas corridas conservan un registro del CIB en `procedencia_cib/`. |
| `eval_*.json` | Métricas de evaluaciones concretas, como un barrido de *peak* o una comparación con escalado de la fidelidad. |

Los archivos disponibles dependen de la corrida. Los pesos oficiales se guardan como `tdv3-3-25-f32-gray.pth` y `tdv3-3-25-f32-color.pth`.
