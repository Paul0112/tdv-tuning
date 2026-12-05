# TDV, Ruido Poisson y Datos Astronómicos

Este repositorio reúne los experimentos de una sobre la aplicación de Total Deep Variation (TDV) a imágenes con ruido Poisson, con énfasis y objetivo final al apartado astronómico. Para ello, como punto de partida se empleó el modelo de Kobler et al. de [VLOGroup/tdv](https://github.com/VLOGroup/tdv), entrenado para reducir ruido gaussiano en imágenes naturales. El objetivo principal fue estudiar cómo responde TDV al cambio de distribución del ruido y qué adaptaciones permiten aplicarlo a imágenes dominadas por ruido de conteo de modo de dilucidar posibles líneas a seguir como la formulación de un nuevo entranamineto adaptado al ruido poisson (degradaciones poisson, variacion de degradacion, trasnformadas, etc). Por lo que el estudio se dividió en 2 etapas:


<p align="center">
  <img src="docs/results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/z.png" width="46%" alt="Núcleo de M42 con ruido Poisson añadido a peak 20">
  <img src="docs/results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/x_pp.png" width="46%" alt="Núcleo de M42 reconstruido con TDV P-P a peak 20">
</p>

*Núcleo de M42 a peak 20. A la izquierda, observación con ruido Poisson añadido (19,69 dB). A la derecha, reconstrucción con modelo P-P de 100.000 iteraciones (36,08 dB).* 


La primera exploró el comportamiento del modelo con los pesos publicados por los autores. Se estudió su sensibilidad a los parámetros de inferencia, a la profundidad de bits, al recorte de intensidades y al tipo de ruido. También se aplicó TDV a imágenes astronómicas y se hicieron las primeras pruebas con la transformada de Anscombe y la evaluación añadida con fotometría por apertura.

La segunda etapa se centró en adaptar y reentrenar TDV para ruido Poisson. Se compararon las fidelidades cuadrática (P-L2) y Poisson (P-P), se estudió cómo incorporar esta última al esquema proximal y se investigaron problemas de estabilidad durante el entrenamiento. Luego se evaluó el efecto de entrenar con niveles de ruido fijos o variables y se compararon los modelos obtenidos con el modelo gaussiano más Anscombe, tanto en imágenes naturales como astronómicas.
## Estructura principal

```text
.
├── checkpoints/
│   ├── diagnostico/    # Checkpoints de las corridas de diagnóstico
│   └── inferencia/     # Checkpoints que se usan para reconstruir imágenes
|
├── docs/
│   ├── ppts/       # Avances, diagnósticos, derivaciones
│   └── results/    # Figuras, métricas y protocolos de evaluación
|
├── data/
│   ├── astroset_denoising/     # Carpetas clean y noisy de posible dataset astronómico
│   ├── bsds500/                # Dataset CBSD68 (imágenes naturales) 
│   ├── examples/               # Recortes de ejemplo
│   └── fits/                   # Archivos FITS y carpetas por campo astronómico
|
├── notebooks/                            
│   ├── bits_depth.ipynb                      # Cuantización, recorte de intensidades y canales
│   ├── checkpoints_inference.ipynb           # Inferencia y evaluación de checkpoints en CBSD68
│   ├── domain_shift.ipynb                    # Aplicación de TDV a imágenes astronómicas
│   ├── hyperparameter_sensibility.ipynb      # Sensibilidad a σ, S, T, λ y al escalado
│   ├── noise_types.ipynb                     # Ruido gaussiano, Poisson, mixto y sal y pimienta
│   ├── parameter_testing.ipynb               # Pruebas de parámetros y otros métodos de denoising
│   ├── photometry_anscombe.ipynb             # Fotometría por apertura y comparación con Anscombe
│   ├── tests_simulations.ipynb               # Campos estelares simulados con perfiles Gauss, Moffat y Airy
│   └── utils/                                # Funciones compartidas de inferencia, evaluación y gráficos
|
├── tdv/                # Modelo TDV original (Kobler et al.)
├── requirements.txt    # Dependencias base de Python
└── README.md
```


## Uso local

Con un entorno virtual de Python 3.11 o posterior activo, instalar las dependencias desde la raíz del repositorio:

```sh
python -m pip install -r requirements.txt
cd notebooks
python -m jupyterlab
```

Los notebooks que requieren datos locales esperan encontrar las imágenes naturales bajo [`data/bsds500/`](data/bsds500/README.md), los FITS bajo [`data/fits/`](data/fits/) y las imágenes de Astroset bajo [`data/astroset_denoising/`](data/astroset_denoising/). Los archivos pesados de las carpetas dentro FITS se descargan por separado.


## Referencias
- E. Kobler, A. Effland, K. Kunisch, and T. Pock, [*Total deep variation for linear inverse problems*](https://arxiv.org/abs/2001.05005), in IEEE Conference on Computer Vision and Pattern Recognition, 2020.
```bibtex
@InProceedings{KoEf20,
  Title     = {Total Deep Variation for Linear Inverse Problems},
  Author    = {Kobler, Erich and Effland, Alexander and Kunisch, Karl and Pock, Thomas},
  Booktitle = {IEEE Conference on Computer Vision and Pattern Recognition},
  Year      = {2020}
}
```