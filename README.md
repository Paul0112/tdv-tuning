# TDV, Ruido Poisson y Datos Astronómicos

Este repositorio reúne los experimentos de una sobre la aplicación de Total Deep Variation (TDV) a imágenes con ruido Poisson, con énfasis y objetivo final al apartado astronómico. Para ello, como punto de partida se empleó el modelo de Kobler et al. de [VLOGroup/tdv](https://github.com/VLOGroup/tdv), entrenado para reducir ruido gaussiano en imágenes naturales. El objetivo principal fue estudiar cómo responde TDV al cambio de distribución del ruido y qué adaptaciones permiten aplicarlo a imágenes dominadas por ruido de conteo de modo de dilucidar posibles líneas a seguir como la formulación de un nuevo entranamineto adaptado al ruido poisson (degradaciones poisson, variacion de degradacion, trasnformadas, etc). Por lo que el estudio se dividió en 2 etapas:


<p align="center">
  <img src="docs/results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/z.png" width="46%" alt="Núcleo de M42 con ruido Poisson añadido a peak 20">
  <img src="docs/results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/x_pp.png" width="46%" alt="Núcleo de M42 reconstruido con TDV P-P a peak 20">
</p>

*Núcleo de M42 a peak 20. A la izquierda, observación con ruido Poisson añadido (19,69 dB). A la derecha, reconstrucción con modelo P-P de 100.000 iteraciones (36,08 dB).* 


La primera exploró el comportamiento del modelo con los pesos publicados por los autores. Se estudió su sensibilidad a los parámetros de inferencia, a la profundidad de bits, al recorte de intensidades y al tipo de ruido. También se aplicó TDV a imágenes astronómicas y se hicieron las primeras pruebas con la transformada de Anscombe y la evaluación añadida con fotometría por apertura. Esta parte abarca principalmente lo hecho en notebooks/

La segunda etapa se centró en adaptar y reentrenar TDV para ruido Poisson. Se compararon las fidelidades cuadrática (P-L2) y Poisson (P-P), se estudió cómo incorporar esta última al esquema proximal y se investigaron problemas de estabilidad durante el entrenamiento. Luego se evaluó el efecto de entrenar con niveles de ruido fijos o variables y se compararon los modelos obtenidos con el modelo gaussiano más Anscombe, tanto en imágenes naturales como astronómicas. Esta parte abarca lo expuesto en la mayoría de presentaciones de ppts/. Para el entrenamineto, se empleó una versión [Training-TDV](https://github.com/Paul0112/Training-TDV), un fork del repositorio original del CIB-UC.
## Estructura principal

```text
.
├── checkpoints/
│   ├── diagnostico/    # Checkpoints de las corridas de diagnóstico
│   └── inferencia/     # Checkpoints que se usan para reconstruir imágenes
|
├── docs/
│   ├── ppts/       # Avances, diagnósticos, derivaciones e informe final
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
│   ├── tests_simulations.ipynb               # Campos estelares simulados perfiles Gauss, Moffat, Airy
│   └── utils/                                # Funciones compartidas inferencia, evaluación y gráficos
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
- T. Pinetz, E. Kobler, T. Pock, and A. Effland, [*Shared prior learning of energy-based models for image reconstruction*](https://doi.org/10.1137/20M1380016), SIAM Journal on Imaging Sciences, vol. 14, no. 4, pp. 1706–1748, 2021.
- A. Vojteková, M. Lieu, I. Valtchanov, B. Altieri, L. Old, Q. Chen, and F. Hroch, [*Learning to denoise astronomical images with U-nets*](https://doi.org/10.1093/mnras/staa3567), Monthly Notices of the Royal Astronomical Society, vol. 503, no. 3, pp. 3204–3215, 2021.
- Y. Zhang, B. Nord, A. Pagul, and M. Lepori, [*Noise2Astro: Astronomical image denoising with self-supervised neural networks*](https://doi.org/10.3847/2515-5172/ac9140), Research Notes of the AAS, vol. 6, no. 9, article 187, 2022.
- M. Mäkitalo and A. Foi, [*Optimal inversion of the Anscombe transformation in low-count Poisson image denoising*](https://doi.org/10.1109/TIP.2010.2056693), IEEE Transactions on Image Processing, vol. 20, no. 1, pp. 99–109, 2011.
- M. Mäkitalo and A. Foi, [*A closed-form approximation of the exact unbiased inverse of the Anscombe variance-stabilizing transformation*](https://doi.org/10.1109/TIP.2011.2121085), IEEE Transactions on Image Processing, vol. 20, no. 9, pp. 2697–2698, 2011.
