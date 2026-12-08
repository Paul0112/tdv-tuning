# Datos

Esta carpeta reúne las imágenes de referencia y los datos de entrada para los experimentos de reconstrucción de TDV.

| Carpeta | Contenido |
| --- | --- |
| [`fits/`](fits/) | Imágenes astronómicas, campos estelares simulados y archivos para pruebas de reconstrucción. |
| [`astroset_denoising/`](astroset_denoising/) | Estructura para los pares de imágenes del conjunto de Kaggle. |
| [`bsds500/`](bsds500/) | Lista de evaluación CBSD68 e instrucciones para preparar BSDS500. |
| [`examples/`](examples/) | Imágenes naturales de ejemplo, entre ellas `water-castle.png`. |

## Imágenes astronómicas y simulaciones

Los FITS que están directamente en `fits/` se incluyen en el repositorio. Entre ellos están los campos estelares simulados `stars_*.fits`, con perfiles gaussianos, de Moffat y de Airy. Las carpetas `B33/`, `LMC/`, `M20/`, `M42/`, `M51/`, `M812/`, `Malin1/` y `RedSpider/` se pueden descargar sus archivos desde [Google Drive](https://drive.google.com/drive/folders/1gztZVECJ74Yctsr5FawGbF8icJIk--12?usp=sharing) y colócalos en la subcarpeta correspondiente de `data/fits/`, conservando sus nombres.

## AstroSet Denoising

Los pares de imágenes proceden del [Astronomical Image Denoising Dataset de Kaggle](https://www.kaggle.com/datasets/rudraa07/astronomical-image-denoising-dataset). Este conjunto se probó de forma exploratoria. Sus resultados se excluyeron del informe final porque los pares de referencia y observación no ofrecían la fiabilidad necesaria para la evaluación cuantitativa.

## Imágenes naturales

Las instrucciones para preparar BSDS500 y seleccionar las 68 imágenes de evaluación están en el [README de BSDS500](bsds500/README.md). Las imágenes de `examples/` se usan para ilustrar reconstrucciones y hacer comparaciones visuales.
