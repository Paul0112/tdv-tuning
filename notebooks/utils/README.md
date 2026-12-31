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

## Autofunciones de TDV

`python notebooks/utils/eigenfunctions.py` usa `face.jpg` con el TDV gaussiano RGB de los autores. Reproduce la [ecuación (12)](https://arxiv.org/abs/2006.08789) con el descenso de Nesterov proyectado del [script original](https://github.com/VLOGroup/tdv/blob/master/eigenfunctions.py). Los pasos van del 0 al 1000 inclusive, con `--tau 0.05` y `--pad 50`. El checkpoint determina si la imagen se procesa en gris o RGB. Solo interviene el regularizador aprendido, por lo que no hace falta indicar un peak.

Para probar P-P con S=20 en la GPU 0 desde Bash, ejecuta

```bash
CUDA_VISIBLE_DEVICES=0 python notebooks/utils/eigenfunctions.py \
  --image data/examples/face.jpg \
  --checkpoint checkpoints/inferencia/pp_uniform_p5_100_s0_S20_100k_resumable_gpu1/best.pth \
  --device cuda
```

Para una prueba corta en CPU puedes usar `--device cpu --crop 64 --iters 25`. El tamaño de imagen y el margen afectan la escala del gradiente porque se promedia sobre todos los píxeles y canales. Si la pérdida aumenta, prueba bajar `--tau`.

En `docs/results/eigenfunctions/<carpeta del checkpoint>/<checkpoint>/<imagen>_<recorte>/`, `comparison.png` muestra la entrada a la izquierda y la aproximación a la derecha. `eigenfunction.png` y `eigenfunction.npy` contienen solo el resultado sin margen, en 8 bits y float32 respectivamente. Usa `--output` para separar corridas con otros parámetros.

`metrics.json` registra el autovalor de Rayleigh, el error cuadrático medio del residuo y su norma relativa a la de ∇R sobre la imagen con margen. Un residuo relativo cercano a cero indica mejor alineación. El número de pasos por sí solo no garantiza convergencia.
