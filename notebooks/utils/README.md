# Utilidades de los notebooks


## Funciones compartidas

| Archivo | Funciones y usos |
| --- | --- |
| [`utils.py`](utils.py) | `plot_results` muestra la observación, la reconstrucción y la referencia. `minimax_norm` y `minimax_unnorm` convierten entre la escala normalizada y la original. Las funciones `add_*_noise` generan degradaciones sintéticas. |
| [`poisson_methods.py`](poisson_methods.py) | `anscombe`, `anscombe_inv` y `anscombe_inv_unbiased` implementan la transformación, la inversa algebraica y la aproximación de la inversa insesgada. `denoise_anscombe` aplica TDV en el dominio transformado. `load_poisson_model` y `denoise_poisson_fidelity` permiten ensayar el cambio de fidelidad durante la inferencia. |
| [`plot_peaks.py`](plot_peaks.py) | `plot_peak_modality` y `plot_peaks_comparison` trazan curvas de PSNR o SSIM a partir de CSV ya guardados. |

`utils.py` incluye también `test_hyperparams` y `plot_hyperparams` para los barridos de parámetros, `test_astro` para ensayos con imágenes astronómicas, `plot_stars` y `photometry_val` para detección visual y medición de flujo por aperturas, y `residual_val`, `plot_flux` y `plot_residuals` para examinar las reconstrucciones.

## Evaluación y diagnósticos

| Archivo | Qué hace |
| --- | --- |
| [`peaks_performance.py`](peaks_performance.py) | Evalúa un checkpoint en CBSD68 a distintos niveles de ruido Poisson. Exporta curvas en CSV y métricas por imagen en JSON. |
| [`sigma_tuning.py`](sigma_tuning.py) | Barre el parámetro de escalado `sigma_tdv` con una degradación Poisson fija y selecciona el valor con mayor PSNR medio en CBSD68. El resultado describe un ajuste sobre ese mismo conjunto. |
| [`eigenfunctions.py`](eigenfunctions.py) | Busca autofunciones aproximadas del regularizador TDV, usando su gradiente. Guarda las imágenes y el residuo de la condición de autofunción. |
| [`test_peaks_performance.py`](test_peaks_performance.py) | Verifica en CPU aspectos del barrido de *peak* con una imagen sintética y un modelo de prueba. |

Ejecuta los scripts desde la raíz de `tdv-tuning`. Los barridos sobre CBSD68 requieren los archivos descritos en el [README de BSDS500](../../data/bsds500/README.md), además de los [checkpoints](../../checkpoints/README.md) correspondientes.
