
# Comparativa TDV con variación del tamaño del paso y método de entrenamiento bilevel (I)

Con motivo de la identificación de artefactos y la explosión del gradiente de la pérdida en la interacción del gradiente del regularizador en el *backpropagation* se plantearon 2 posibles medidas para mitigar la norma del gradiente y observar la posible relación con la aparición de artefactos tanto en imágenes naturales como astronómicas.

- S = 20: (Escribir porque serviria aumentar a s=20)
- Entrenamiento bilevel: (Escribir porque serviria probar este metodo de entrenamineto)

El modelo de referencia es P-P con $S=10$. Ambos modelos P-P se entrenaron durante 100.000 iteraciones con *peak* uniforme entre 5 y 100. La comparación con el entrenamiento binivel se incorporará más adelante. Esta presentación se centra en imágenes naturales. Las reconstrucciones astronómicas se estudian en la [segunda parte](astroset_s20_bilevel.md).


## 1. Rendimiento numérico

Para la primera comparativa, se hará un análisis cuantitativo basado en métricas como el PSNR, SSIM para imágenes naturales. Además, se estudiará la convergencia entre los métodos y el baseline (número de iteraciones v/s PSNR), con los respectivos parámetros aprendidos ($\lambda$ y $T$). También, se estudiará la estabilidad del entrenamiento en el cao S = 20 (rechazos, rebobinados, tiempo total, etc).

### 1.1. Evolución del PSNR y de los parámetros aprendidos

Cada 1.000 iteraciones de entrenamiento se evaluó el PSNR en CBSD68 con ruido Poisson de *peak* 50 y se registraron los valores de $\lambda$ y $T$. El eje horizontal indica las actualizaciones de entrenamiento. $S$ indica cuántos pasos se usan para reconstruir cada imagen.

<!-- Desde la raíz de tdv-tuning: python notebooks/utils/plot_s20_bilevel.py -->
<div align="center">
  <img src="../results/entrenamiento_s20_bilevel/psnr.png" width="98.5%" alt="PSNR medio en CBSD68 con peak 50 para P-P con S=10 y S=20."><br>
  <em>Figura 1. PSNR medio (arriba) en BSDS68 contra el número de iteración.</em>
</div>


<p></p>


<div align="center">
  <img src="../results/entrenamiento_s20_bilevel/lambda.png" width="49%" alt="Evolución de lambda para P-P con S=10 y S=20.">
  <img src="../results/entrenamiento_s20_bilevel/T.png" width="49%" alt="Evolución de T para P-P con S=10 y S=20."><br>
  <em>Figura 2. PSNR medio (arriba), λ (abajo a la izquierda) y T (abajo a la derecha)..</em>
</div>
<p></p>

<div align="center">

| Modelo (presupuesto) | Iteración seleccionada | T aprendido | λ aprendida |
|---|---:|---:|---:|
| P-P S=10 (100k) | 100.000 | 0,120610 | 0,093087 |
| P-P S=20 (100k) | 100.000 | 0,117604 | 0,149061 |

*Tabla 1. Parámetros aprendidos en la última iteración de cada entrenamiento.*

</div>

A las 100.000 iteraciones, el PSNR alcanza 32,031 dB con $S=10$ y 32,043 dB con $S=20$. La diferencia final es de 0,012 dB. En cambio, el paso explícito aprendido $T/S$ pasa de 0,01206 a 0,00588, una reducción del 51 %.

### 1.2. Estabilidad del entrenamiento

<div align="center">

| Registro de entrenamiento | P-P S=10 | P-P S=20 |
|---|---:|---:|
| Iteraciones completadas | 100.000 | 100.000 |
| Lotes rechazados | 511 (0,511 %) | 2.336 (2,336 %) |
| Máximo de rechazos consecutivos | 25 | 25 |
| Rebobinados | 10 | 26 |
| Tiempo total de entrenamiento | 38,51 h | 96,10 h |
| PSNR final en CBSD68 (*peak* 50) | 32,031 dB | 32,043 dB |

*Tabla 2. Estabilidad y duración de los entrenamientos con peak uniforme entre 5 y 100.*

</div>

Ambos modelos alcanzaron el umbral de 25 rechazos consecutivos que activa el rebobinado. Con $S=20$ se registraron 4,57 veces más lotes rechazados y 2,6 veces más rebobinados que con $S=10$. El tamaño del microlote también cambió de 16 a 8 imágenes, por lo que la comparación de tiempos refleja ambas configuraciones.

### 1.3. Generalización a distintos niveles de ruido Poisson

Se comparan los modelos P-P de la iteración 100.000 en las 68 imágenes RGB de CBSD68. Para cada *peak*, ambos modelos reciben la misma observación ruidosa de cada imagen. Los *peaks* 500 y 1.000 permiten evaluar la generalización fuera del intervalo de entrenamiento [5, 100].

<!-- Generar con python notebooks/utils/plot_peak_sweeps.py después del barrido de S=20. -->
<div align="center">
  <img src="../results/entrenamiento_s20_bilevel/peaks/comparison_peaks.png" width="100%" alt="PSNR y SSIM medios frente al peak Poisson en CBSD68 para los modelos P-P y la entrada ruidosa."><br>
  <em>Figura 3. PSNR (izquierda) y SSIM (derecha) en CBSD68. El ruido aumenta de izquierda a derecha.</em>
</div>

<div align="center">

| Peak Poisson | PSNR S=10 (dB) | PSNR S=20 (dB) | SSIM S=10 | SSIM S=20 |
|---:|---:|---:|---:|---:|
| 5 | 26,6371 | 26,6368 | 0,7532 | 0,7529 |
| 50 | 32,0313 | 32,0428 | 0,9078 | 0,9087 |
| 1.000 | 39,2635 | 38,6134 | 0,9749 | 0,9668 |

*Tabla 3. PSNR y SSIM medios en CBSD68 para los modelos P-P a las 100.000 iteraciones.*

</div>







## 2. Análisis cualitativo

Para la segunda parte de esta comparativa se comparará visualmente las reconstrucciones de TDV y sus respectivas variantes. Se variará *peak* para observar la aparición de artefactos a bajos conteos, así que como los gráficos de residuos $x - z$ y las imágenes de eigenfunctions obtenidas.