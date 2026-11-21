# TDV y ruido Poisson (3)

<div align="center">

| Modo | Ruido de entrenamiento | Fidelidad del modelo |
|---|---|---|
| G-L2 | Gaussiano | $\mathcal{D}(x,z)=\frac{1}{2}\lVert x-z\rVert_2^2$ |
| P-L2 | Poisson | $\mathcal{D}(x,z)=\frac{1}{2}\lVert x-z\rVert_2^2$ |
| P-P | Poisson | $\mathcal{D}(x,z)=\sum_i\big(x_i-z_i\log x_i\big)$ |

$z$: observación ruidosa; $x$: reconstrucción.


$$
v_k=x_{k-1}-\frac{T}{S}\nabla R_\theta(x_{k-1}),
\qquad
x_k=\operatorname{prox}_{(\lambda/S)D(\cdot,z)}(v_k).
$$
Paso explícito (regularizador) e implícito (fidelidad) respectivo.


</div>

## 0. Resultados primordiales


- Entrenar ruido poisson con variabilidad en la degradación durante el entrenamiento mejora el rendimiento a bajos peaks.
- Existe un leve trade-off respecto al checkpoint P-P fijo, que se va reduciendo a lo largo de las iteraciones.
- La amplificación del gradiente se localiza en el regularizador, sin embargo, aún no se explica todavía la causa exacta.
- Los artefactos disminuyen con el correr de las iteraciones en todos los modelos poisson.
- Modelos gaussianos variables G-L2 no mejoran al entrenamiento fijo a 10k.


## 1. Preguntas actuales pendientes
- A 10 k G-L2 con entrenamiento variable no mejora en generalización respecto al fijo de 10k, ¿Se mantiene esto a mayor número de iteraciones?
- A 30K P-P fijo llega alrededor de 32db, ¿Continua mejorando los modelos P-P fijos a más iteraciones?
- ¿Continuan mejorarando los modelos variables P-P? ¿Esta mejora es más rápida que P-P fijos?
- Se comparó LogU vs U a 5K, ¿Afecta el tipo de distribución con el que se sortean la degradación en el entrenamiento?
- P-L2 no mejoró a más iteraciones, sin embargo generalizó mejor que P-P a 10K, ¿Lo supera con el sorteo de peaks?
- ¿Que está haciendo que explote el gradiente exactamente? ¿Relación con función de activación?

## 2. Comparativas de modelos G-L2

### 2.1 Ruido gaussiano


<p align="center">
  <img src="../docs/gg_official100k_uniform50k_sigmas/comparison_sigmas.png" width="1000" alt="PSNR y SSIM medios en CBSD68 frente a sigma: G-L2 oficial 100k y G-L2 uniforme 50k."><br>
  <em>PSNR y SSIM medios en CBSD68 frente a sigma: G-L2 oficial 100k y G-L2 uniforme 50k.</em>
</p>

<table align="center">
<tr>
<td valign="top" align="center">
<strong>CBSD68 · sigma 5</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">G-L2 oficial 100k</td><td align="right">39,73</td><td align="right">0,9763</td></tr>
<tr><td align="left">G-L2 uniforme 50k</td><td align="right">40,25</td><td align="right">0,9802</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · sigma 25</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">G-L2 oficial 100k</td><td align="right">31,54</td><td align="right">0,8937</td></tr>
<tr><td align="left">G-L2 uniforme 50k</td><td align="right">31,45</td><td align="right">0,8924</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · sigma 50</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">G-L2 oficial 100k</td><td align="right">28,26</td><td align="right">0,8058</td></tr>
<tr><td align="left">G-L2 uniforme 50k</td><td align="right">28,24</td><td align="right">0,8048</td></tr>
</table>
</td>
</tr>
</table>

<table align="center">
<caption><strong>Iteración seleccionada y parámetros aprendidos.</strong></caption>
<tr><th>Modelo (presupuesto)</th><th>Iteración seleccionada</th><th>T aprendido</th><th>λ aprendida</th></tr>
<tr><td align="left">G-L2 oficial 100k</td><td align="right">—</td><td align="right">0,024727</td><td align="right">0,104522</td></tr>
<tr><td align="left">G-L2 uniforme 50k</td><td align="right">48.000</td><td align="right">0,111831</td><td align="right">0,024186</td></tr>
</table>

<p align="center"><strong>Recorte de water castle a sigma 15.</strong></p>

<p align="center">
  <img src="../docs/gg_official100k_uniform50k_sigmas/water_castle/sigma_15/comparison_crop.png" width="1000" alt="Water castle a sigma 15: referencia limpia, observación ruidosa, G-L2 oficial 100k y G-L2 uniforme 50k. PSNR indicado sobre el recorte."><br>
  <em>Water castle a sigma 15: referencia limpia, observación ruidosa, G-L2 oficial 100k y G-L2 uniforme 50k. PSNR indicado sobre el recorte.</em>
</p>

<p align="center"><strong>Recorte de water castle a sigma 50.</strong></p>

<p align="center">
  <img src="../docs/gg_official100k_uniform50k_sigmas/water_castle/sigma_50/comparison_crop.png" width="1000" alt="Water castle a sigma 50: referencia limpia, observación ruidosa, G-L2 oficial 100k y G-L2 uniforme 50k. PSNR indicado sobre el recorte."><br>
  <em>Water castle a sigma 50: referencia limpia, observación ruidosa, G-L2 oficial 100k y G-L2 uniforme 50k. PSNR indicado sobre el recorte.</em>
</p>

### 2.2 Ruido Poisson con Anscombe

<p align="center">
  <img src="../docs/gg_official100k_uniform50k_anscombe/comparison_peaks.png" width="1000" alt="PSNR y SSIM medios en CBSD68 frente al peak: G-L2 oficial 100k y G-L2 uniforme 50k, ambos con Anscombe e inversa unbiased."><br>
  <em>PSNR y SSIM medios en CBSD68 frente al peak: G-L2 oficial 100k y G-L2 uniforme 50k, ambos con Anscombe e inversa unbiased.</em>
</p>

<table align="center">
<tr>
<td valign="top" align="center">
<strong>CBSD68 · peak 10</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">G-L2 oficial 100k + Anscombe</td><td align="right">28,07</td><td align="right">0,8053</td></tr>
<tr><td align="left">G-L2 uniforme 50k + Anscombe</td><td align="right">28,06</td><td align="right">0,8096</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 50</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">G-L2 oficial 100k + Anscombe</td><td align="right">31,95</td><td align="right">0,9080</td></tr>
<tr><td align="left">G-L2 uniforme 50k + Anscombe</td><td align="right">31,83</td><td align="right">0,9063</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 100</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">G-L2 oficial 100k + Anscombe</td><td align="right">33,66</td><td align="right">0,9343</td></tr>
<tr><td align="left">G-L2 uniforme 50k + Anscombe</td><td align="right">33,53</td><td align="right">0,9330</td></tr>
</table>
</td>
</tr>
</table>

<table align="center">
<caption><strong>Iteración seleccionada y parámetros aprendidos.</strong></caption>
<tr><th>Modelo (presupuesto)</th><th>Iteración seleccionada</th><th>T aprendido</th><th>λ aprendida</th></tr>
<tr><td align="left">G-L2 oficial 100k + Anscombe</td><td align="right">—</td><td align="right">0,024727</td><td align="right">0,104522</td></tr>
<tr><td align="left">G-L2 uniforme 50k + Anscombe</td><td align="right">48.000</td><td align="right">0,111831</td><td align="right">0,024186</td></tr>
</table>

<p align="center"><strong>Recorte de water castle a peak 30.</strong></p>

<p align="center">
  <img src="../docs/gg_official100k_uniform50k_anscombe/water_castle/peak_30/comparison_crop.png" width="1000" alt="Water castle a peak 30: referencia limpia, observación ruidosa, G-L2 oficial 100k + Anscombe y G-L2 uniforme 50k + Anscombe. PSNR indicado sobre el recorte."><br>
  <em>Water castle a peak 30: referencia limpia, observación ruidosa, G-L2 oficial 100k + Anscombe y G-L2 uniforme 50k + Anscombe. PSNR indicado sobre el recorte.</em>
</p>

<p align="center"><strong>Recorte de water castle a peak 50.</strong></p>

<p align="center">
  <img src="../docs/gg_official100k_uniform50k_anscombe/water_castle/peak_50/comparison_crop.png" width="1000" alt="Water castle a peak 50: referencia limpia, observación ruidosa, G-L2 oficial 100k + Anscombe y G-L2 uniforme 50k + Anscombe. PSNR indicado sobre el recorte."><br>
  <em>Water castle a peak 50: referencia limpia, observación ruidosa, G-L2 oficial 100k + Anscombe y G-L2 uniforme 50k + Anscombe. PSNR indicado sobre el recorte.</em>
</p>



## 3. Comparativa de modelos P-P entrenados a peak fijo 50

<p align="center">
  <img src="../docs/pp_fixed_10k20k30k50k_best/comparison_peaks.png" width="1000" alt="PSNR y SSIM medios en CBSD68 frente al peak: P-P fijo con presupuestos de 10k, 20k, 30k y 50k."><br>
  <em>PSNR y SSIM medios en CBSD68 frente al peak: P-P fijo con presupuestos de 10k, 20k, 30k y 50k.</em>
</p>

<table align="center">
<tr>
<td valign="top" align="center">
<strong>CBSD68 · peak 10</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P fijo 10k</td><td align="right">23,86</td><td align="right">0,6404</td></tr>
<tr><td align="left">P-P fijo 20k</td><td align="right">25,39</td><td align="right">0,7103</td></tr>
<tr><td align="left">P-P fijo 30k</td><td align="right">24,57</td><td align="right">0,6550</td></tr>
<tr><td align="left">P-P fijo 50k</td><td align="right">24,22</td><td align="right">0,6326</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 50</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P fijo 10k</td><td align="right">31,83</td><td align="right">0,9047</td></tr>
<tr><td align="left">P-P fijo 20k</td><td align="right">31,93</td><td align="right">0,9075</td></tr>
<tr><td align="left">P-P fijo 30k</td><td align="right">32,00</td><td align="right">0,9080</td></tr>
<tr><td align="left">P-P fijo 50k</td><td align="right">32,04</td><td align="right">0,9088</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 100</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P fijo 10k</td><td align="right">33,52</td><td align="right">0,9314</td></tr>
<tr><td align="left">P-P fijo 20k</td><td align="right">33,50</td><td align="right">0,9322</td></tr>
<tr><td align="left">P-P fijo 30k</td><td align="right">33,56</td><td align="right">0,9298</td></tr>
<tr><td align="left">P-P fijo 50k</td><td align="right">33,57</td><td align="right">0,9305</td></tr>
</table>
</td>
</tr>
</table>

<table align="center">
<caption><strong>Iteración seleccionada y parámetros aprendidos, antes del escalado por peak.</strong></caption>
<tr><th>Modelo (presupuesto)</th><th>Iteración seleccionada</th><th>T aprendido</th><th>λ aprendida</th></tr>
<tr><td align="left">P-P fijo 10k</td><td align="right">10.000</td><td align="right">0,100862</td><td align="right">0,096355</td></tr>
<tr><td align="left">P-P fijo 20k</td><td align="right">20.000</td><td align="right">0,097026</td><td align="right">0,112884</td></tr>
<tr><td align="left">P-P fijo 30k</td><td align="right">27.000</td><td align="right">0,096324</td><td align="right">0,116017</td></tr>
<tr><td align="left">P-P fijo 50k</td><td align="right">50.000</td><td align="right">0,096391</td><td align="right">0,119249</td></tr>
</table>

<p align="center"><strong>Recorte de water castle a peak 30.</strong></p>

<p align="center">
  <img src="../docs/pp_fixed_10k20k30k50k_best/water_castle/peak_30/reference_crop_psnr.png" width="500" alt="Referencia limpia y observación Poisson a peak 30 con PSNR del recorte">
</p>

<p align="center">
  <img src="../docs/pp_fixed_10k20k30k50k_best/water_castle/peak_30/models_crop.png" width="1000" alt="Reconstrucciones del recorte de water castle a peak 30"><br>
  <em>Reconstrucciones del recorte de water castle a peak 30. PSNR indicado sobre el recorte.</em>
</p>

<p align="center"><strong>PSNR de validación frente a iteraciones: P-P fijo 50k.</strong></p>

<p align="center">
  <img src="../docs/history_pp_fixed50k/validation_psnr.png" width="1000" alt="PSNR de validación a peak 50 de P-P fijo 50k: evaluaciones cada 1.000 iteraciones hasta 50.000, sin suavizado."><br>
  <em>PSNR de validación a peak 50 de P-P fijo 50k: evaluaciones cada 1.000 iteraciones hasta 50.000, sin suavizado.</em>
</p>

<p align="center"><strong>T y λ frente a iteraciones: P-P fijo 50k.</strong></p>

<p align="center">
  <img src="../docs/parameters_pp_fixed50k/training_parameters.png" width="1000" alt="Evolución de T y λ aprendidos frente a iteraciones: P-P fijo 50k. Parámetros sin escalado de inferencia."><br>
  <em>Evolución de T y λ aprendidos frente a iteraciones: P-P fijo 50k. Parámetros sin escalado de inferencia.</em>
</p>

## 4. Comparativa de modelos P-P entrenados con peak variable

### 4.1 Distribución de la variabilidad

<p align="center">
  <img src="../docs/pp_loguniform30k_uniform30k_best/comparison_peaks.png" width="1000" alt="PSNR y SSIM medios en CBSD68 frente al peak: P-P loguniforme y uniforme con presupuesto de 30k."><br>
  <em>PSNR y SSIM medios en CBSD68 frente al peak: P-P loguniforme y uniforme con presupuesto de 30k.</em>
</p>

<table align="center">
<tr>
<td valign="top" align="center">
<strong>CBSD68 · peak 10</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P loguniforme 30k</td><td align="right">28,11</td><td align="right">0,8109</td></tr>
<tr><td align="left">P-P uniforme 30k</td><td align="right">28,07</td><td align="right">0,8067</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 50</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P loguniforme 30k</td><td align="right">31,89</td><td align="right">0,9059</td></tr>
<tr><td align="left">P-P uniforme 30k</td><td align="right">31,95</td><td align="right">0,9064</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 100</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P loguniforme 30k</td><td align="right">33,61</td><td align="right">0,9313</td></tr>
<tr><td align="left">P-P uniforme 30k</td><td align="right">33,73</td><td align="right">0,9336</td></tr>
</table>
</td>
</tr>
</table>

<table align="center">
<caption><strong>Iteración seleccionada y parámetros aprendidos, antes del escalado por peak.</strong></caption>
<tr><th>Modelo (presupuesto)</th><th>Iteración seleccionada</th><th>T aprendido</th><th>λ aprendida</th></tr>
<tr><td align="left">P-P loguniforme 30k</td><td align="right">29.000</td><td align="right">0,107612</td><td align="right">0,120895</td></tr>
<tr><td align="left">P-P uniforme 30k</td><td align="right">29.000</td><td align="right">0,109769</td><td align="right">0,083546</td></tr>
</table>

<p align="center"><strong>Recorte de water castle a peak 30.</strong></p>

<p align="center">
  <img src="../docs/pp_loguniform30k_uniform30k_best/water_castle/peak_30/comparison_row_crop.png" width="1000" alt="Referencia, observación ruidosa y reconstrucciones a peak 30"><br>
  <em>Water castle a peak 30. PSNR indicado sobre el recorte.</em>
</p>

### 4.2 Comparación al aumento de iteraciones


<p align="center">
  <img src="../docs/pp_uniform_10k30k50k_best/comparison_peaks.png" width="1000" alt="PSNR y SSIM medios en CBSD68 frente al peak: P-P uniforme con presupuestos de 10k, 30k y 50k."><br>
  <em>PSNR y SSIM medios en CBSD68 frente al peak: P-P uniforme con presupuestos de 10k, 30k y 50k.</em>
</p>

<table align="center">
<tr>
<td valign="top" align="center">
<strong>CBSD68 · peak 10</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P uniforme 10k</td><td align="right">27,84</td><td align="right">0,7987</td></tr>
<tr><td align="left">P-P uniforme 30k</td><td align="right">28,07</td><td align="right">0,8067</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">28,12</td><td align="right">0,8106</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 50</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P uniforme 10k</td><td align="right">31,73</td><td align="right">0,9033</td></tr>
<tr><td align="left">P-P uniforme 30k</td><td align="right">31,95</td><td align="right">0,9064</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">31,99</td><td align="right">0,9075</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 100</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P uniforme 10k</td><td align="right">33,50</td><td align="right">0,9311</td></tr>
<tr><td align="left">P-P uniforme 30k</td><td align="right">33,73</td><td align="right">0,9336</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">33,77</td><td align="right">0,9343</td></tr>
</table>
</td>
</tr>
</table>

<table align="center">
<caption><strong>Iteración seleccionada y parámetros aprendidos, antes del escalado por peak.</strong></caption>
<tr><th>Modelo (presupuesto)</th><th>Iteración seleccionada</th><th>T aprendido</th><th>λ aprendida</th></tr>
<tr><td align="left">P-P uniforme 10k</td><td align="right">9.000</td><td align="right">0,108906</td><td align="right">0,072536</td></tr>
<tr><td align="left">P-P uniforme 30k</td><td align="right">29.000</td><td align="right">0,109769</td><td align="right">0,083546</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">50.000</td><td align="right">0,113407</td><td align="right">0,085842</td></tr>
</table>

<p align="center"><strong>Recorte de water castle a peak 30.</strong></p>

<p align="center">
  <img src="../docs/pp_uniform_10k30k50k_best/water_castle/peak_30/reference_crop_psnr.png" width="500" alt="Referencia limpia y observación Poisson a peak 30 con PSNR del recorte">
</p>

<p align="center">
  <img src="../docs/pp_uniform_10k30k50k_best/water_castle/peak_30/models_crop.png" width="750" alt="Reconstrucciones del recorte de water castle a peak 30"><br>
  <em>Reconstrucciones del recorte de water castle a peak 30. PSNR indicado sobre el recorte.</em>
</p>

<p align="center"><strong>PSNR de validación frente a iteraciones: P-P uniforme 50k.</strong></p>

<p align="center">
  <img src="../docs/history_pp_uniform50k/validation_psnr.png" width="1000" alt="PSNR de validación a peak 50 de P-P uniforme 50k: evaluaciones cada 1.000 iteraciones hasta 50.000, sin suavizado."><br>
  <em>PSNR de validación a peak 50 de P-P uniforme 50k: evaluaciones cada 1.000 iteraciones hasta 50.000, sin suavizado.</em>
</p>

<p align="center"><strong>T y λ frente a iteraciones: P-P uniforme 50k.</strong></p>

<p align="center">
  <img src="../docs/parameters_pp_uniform50k/training_parameters.png" width="1000" alt="Evolución de T y λ aprendidos frente a iteraciones: P-P uniforme 50k. Parámetros sin escalado de inferencia."><br>
  <em>Evolución de T y λ aprendidos frente a iteraciones: P-P uniforme 50k. Parámetros sin escalado de inferencia.</em>
</p>

### 4.3 Mejor fijo contra mejor variable

<p align="center">
  <img src="../docs/pp_fixed50k_uniform50k/comparison_peaks.png" width="1000" alt="PSNR y SSIM medios en CBSD68 frente al peak: P-P fijo 50k y P-P uniforme 50k."><br>
  <em>PSNR y SSIM medios en CBSD68 frente al peak: P-P fijo 50k y P-P uniforme 50k.</em>
</p>

<table align="center">
<tr>
<td valign="top" align="center">
<strong>CBSD68 · peak 10</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P fijo 50k</td><td align="right">24,22</td><td align="right">0,6326</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">28,12</td><td align="right">0,8106</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 50</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P fijo 50k</td><td align="right">32,04</td><td align="right">0,9088</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">31,99</td><td align="right">0,9075</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 100</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P fijo 50k</td><td align="right">33,57</td><td align="right">0,9305</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">33,77</td><td align="right">0,9343</td></tr>
</table>
</td>
</tr>
</table>

<table align="center">
<caption><strong>Iteración seleccionada y parámetros aprendidos, antes del escalado por peak.</strong></caption>
<tr><th>Modelo (presupuesto)</th><th>Iteración seleccionada</th><th>T aprendido</th><th>λ aprendida</th></tr>
<tr><td align="left">P-P fijo 50k</td><td align="right">50.000</td><td align="right">0,096391</td><td align="right">0,119249</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">50.000</td><td align="right">0,113407</td><td align="right">0,085842</td></tr>
</table>

## 5. Comparativas de modelos P-L2 con peak variable

### 5.1 Variabilidad frente a peak fijo

<p align="center">
  <img src="../docs/mediciones/pl2_fixed10k_pp_fixed10k/comparison_peaks.png" width="1000" alt="PSNR y SSIM medios en CBSD68 frente al peak: P-L2 fijo 10k frente a P-P fijo 10k, ambos entrenados a peak 50."><br>
  <em>PSNR y SSIM medios en CBSD68 frente al peak: P-L2 fijo 10k frente a P-P fijo 10k, ambos entrenados a peak 50.</em>
</p>
<p align="center">
  <img src="../docs/pl2_fixed10k_uniform10k/comparison_peaks.png" width="1000" alt="PSNR y SSIM medios en CBSD68 frente al peak: P-L2 fijo 10k y P-L2 uniforme 10k."><br>
  <em>PSNR y SSIM medios en CBSD68 frente al peak: P-L2 fijo 10k y P-L2 uniforme 10k.</em>
</p>

<table align="center">
<tr>
<td valign="top" align="center">
<strong>CBSD68 · peak 10</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-L2 fijo 10k</td><td align="right">26,83</td><td align="right">0,7634</td></tr>
<tr><td align="left">P-L2 uniforme 10k</td><td align="right">27,88</td><td align="right">0,8013</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 50</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-L2 fijo 10k</td><td align="right">31,79</td><td align="right">0,9039</td></tr>
<tr><td align="left">P-L2 uniforme 10k</td><td align="right">31,76</td><td align="right">0,9043</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 100</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-L2 fijo 10k</td><td align="right">33,44</td><td align="right">0,9303</td></tr>
<tr><td align="left">P-L2 uniforme 10k</td><td align="right">33,53</td><td align="right">0,9316</td></tr>
</table>
</td>
</tr>
</table>

<table align="center">
<caption><strong>Iteración seleccionada y parámetros aprendidos, antes del escalado por peak.</strong></caption>
<tr><th>Modelo (presupuesto)</th><th>Iteración seleccionada</th><th>T aprendido</th><th>λ aprendida</th></tr>
<tr><td align="left">P-L2 fijo 10k</td><td align="right">9.000</td><td align="right">0,105264</td><td align="right">0,038773</td></tr>
<tr><td align="left">P-L2 uniforme 10k</td><td align="right">9.000</td><td align="right">0,111914</td><td align="right">0,028202</td></tr>
</table>

<p align="center"><strong>Recorte de water castle a peak 30.</strong></p>

<p align="center">
  <img src="../docs/pl2_fixed10k_uniform10k/water_castle/peak_30/comparison_crop.png" width="1000" alt="Water castle a peak 30: referencia limpia, observación ruidosa, P-L2 fijo 10k y P-L2 uniforme 10k. PSNR indicado sobre el recorte."><br>
  <em>Water castle a peak 30: referencia limpia, observación ruidosa, P-L2 fijo 10k y P-L2 uniforme 10k. PSNR indicado sobre el recorte.</em>
</p>

### 5.2 Comparativa contra P-P variable

<p align="center">
  <img src="../docs/pl2_uniform50k_pp_uniform50k/comparison_peaks.png" width="1000" alt="PSNR y SSIM medios en CBSD68 frente al peak: P-L2 uniforme 50k y P-P uniforme 50k."><br>
  <em>PSNR y SSIM medios en CBSD68 frente al peak: P-L2 uniforme 50k y P-P uniforme 50k.</em>
</p>

<table align="center">
<tr>
<td valign="top" align="center">
<strong>CBSD68 · peak 10</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-L2 uniforme 50k</td><td align="right">28,14</td><td align="right">0,8111</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">28,12</td><td align="right">0,8106</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 50</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-L2 uniforme 50k</td><td align="right">32,00</td><td align="right">0,9082</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">31,99</td><td align="right">0,9075</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 100</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-L2 uniforme 50k</td><td align="right">33,78</td><td align="right">0,9347</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">33,77</td><td align="right">0,9343</td></tr>
</table>
</td>
</tr>
</table>

<table align="center">
<caption><strong>Iteración seleccionada y parámetros aprendidos, antes del escalado por peak.</strong></caption>
<tr><th>Modelo (presupuesto)</th><th>Iteración seleccionada</th><th>T aprendido</th><th>λ aprendida</th></tr>
<tr><td align="left">P-L2 uniforme 50k</td><td align="right">49.000</td><td align="right">0,126476</td><td align="right">0,033088</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">50.000</td><td align="right">0,113407</td><td align="right">0,085842</td></tr>
</table>

<p align="center"><strong>Recorte de water castle a peak 30.</strong></p>

<p align="center">
  <img src="../docs/pl2_uniform50k_pp_uniform50k/water_castle/peak_30/comparison_crop.png" width="1000" alt="Water castle a peak 30: referencia limpia, observación ruidosa, P-L2 uniforme 50k y P-P uniforme 50k. PSNR indicado sobre el recorte."><br>
  <em>Water castle a peak 30: referencia limpia, observación ruidosa, P-L2 uniforme 50k y P-P uniforme 50k. PSNR indicado sobre el recorte.</em>
</p>

<p align="center"><strong>PSNR de validación frente a iteraciones: P-L2 uniforme 50k.</strong></p>

<p align="center">
  <img src="../docs/history_pl2_uniform50k/validation_psnr.png" width="1000" alt="PSNR de validación a peak 50 de P-L2 uniforme: evaluaciones cada 1.000 iteraciones hasta 50.000, sin suavizado."><br>
  <em>PSNR de validación a peak 50 de P-L2 uniforme: evaluaciones cada 1.000 iteraciones hasta 50.000, sin suavizado.</em>
</p>

<p align="center"><strong>T y λ frente a iteraciones: P-L2 uniforme 50k.</strong></p>

<p align="center">
  <img src="../docs/parameters_pl2_uniform50k/training_parameters.png" width="1000" alt="Evolución de T y λ aprendidos frente a iteraciones: P-L2 uniforme 50k. Parámetros sin escalado de inferencia."><br>
  <em>Evolución de T y λ aprendidos frente a iteraciones: P-L2 uniforme 50k. Parámetros sin escalado de inferencia.</em>
</p>


## 6. Mejores modelos

<p align="center">
  <img src="../docs/gl2_official100k_pp50k_pl250k/comparison_peaks.png" width="1000" alt="PSNR y SSIM medios en CBSD68 frente al peak: G-L2 oficial 100k con Anscombe e inversa unbiased, P-P uniforme 50k y P-L2 uniforme 50k."><br>
  <em>PSNR y SSIM medios en CBSD68 frente al peak: G-L2 oficial 100k con Anscombe e inversa unbiased, P-P uniforme 50k y P-L2 uniforme 50k.</em>
</p>

<table align="center">
<tr>
<td valign="top" align="center">
<strong>CBSD68 · peak 10</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">G-L2 oficial 100k + Anscombe</td><td align="right">28,07</td><td align="right">0,8053</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">28,12</td><td align="right">0,8106</td></tr>
<tr><td align="left">P-L2 uniforme 50k</td><td align="right">28,14</td><td align="right">0,8111</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 50</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">G-L2 oficial 100k + Anscombe</td><td align="right">31,95</td><td align="right">0,9080</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">31,99</td><td align="right">0,9075</td></tr>
<tr><td align="left">P-L2 uniforme 50k</td><td align="right">32,00</td><td align="right">0,9082</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>CBSD68 · peak 100</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">G-L2 oficial 100k + Anscombe</td><td align="right">33,66</td><td align="right">0,9343</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">33,77</td><td align="right">0,9343</td></tr>
<tr><td align="left">P-L2 uniforme 50k</td><td align="right">33,78</td><td align="right">0,9347</td></tr>
</table>
</td>
</tr>
</table>

<table align="center">
<caption><strong>Iteración seleccionada y parámetros aprendidos, antes del escalado de inferencia.</strong></caption>
<tr><th>Modelo (presupuesto)</th><th>Iteración seleccionada</th><th>T aprendido</th><th>λ aprendida</th></tr>
<tr><td align="left">G-L2 oficial 100k + Anscombe</td><td align="right">—</td><td align="right">0,024727</td><td align="right">0,104522</td></tr>
<tr><td align="left">P-P uniforme 50k</td><td align="right">50.000</td><td align="right">0,113407</td><td align="right">0,085842</td></tr>
<tr><td align="left">P-L2 uniforme 50k</td><td align="right">49.000</td><td align="right">0,126476</td><td align="right">0,033088</td></tr>
</table>



<p align="center"><strong>Recorte de water castle a peak 30.</strong></p>

<p align="center">
  <img src="../docs/gl2_official100k_pp50k_pl250k/water_castle/peak_30/reference_crop.png" width="500" alt="Referencia limpia y observación Poisson a peak 30. PSNR indicado sobre el recorte."><br>
  <em>Referencia limpia y observación Poisson a peak 30. PSNR indicado sobre el recorte.</em>
</p>

<p align="center">
  <img src="../docs/gl2_official100k_pp50k_pl250k/water_castle/peak_30/models_crop.png" width="750" alt="Reconstrucciones de G-L2 oficial 100k con Anscombe, P-P uniforme 50k y P-L2 uniforme 50k. PSNR indicado sobre el recorte."><br>
  <em>Reconstrucciones de G-L2 oficial 100k con Anscombe, P-P uniforme 50k y P-L2 uniforme 50k. PSNR indicado sobre el recorte.</em>
</p>

<p align="center"><strong>Residuo z − x: observación menos reconstrucción.</strong></p>

<p align="center">
  <img src="../docs/gl2_official100k_pp50k_pl250k/water_castle/peak_30/residuals/z_minus_x_crop.png" width="850" alt="Residuo z − x a peak 30, en el mismo orden que las reconstrucciones. Cero en gris medio; escala común de −0,1 a +0,1."><br>
  <em>Residuo z − x a peak 30.</em>
</p>

<p align="center"><strong>Error y − x: referencia limpia menos reconstrucción.</strong></p>

<p align="center">
  <img src="../docs/gl2_official100k_pp50k_pl250k/water_castle/peak_30/residuals/y_minus_x_crop.png" width="850" alt="Error y − x a peak 30, en el mismo orden que las reconstrucciones. Cero en gris medio; escala común de −0,1 a +0,1."><br>
  <em>Error y − x a peak 30.</em>
</p>

<p align="center"><strong>Recorte de tiger a peak 30.</strong></p>

<p align="center">
  <img src="../docs/tiger_final_models/tiger/peak_30/reference_crop.png" width="500" alt="Referencia limpia y observación Poisson a peak 30. PSNR indicado sobre el recorte."><br>
  <em>Referencia limpia y observación Poisson a peak 30. PSNR indicado sobre el recorte.</em>
</p>

<p align="center">
  <img src="../docs/tiger_final_models/tiger/peak_30/models_crop.png" width="750" alt="Reconstrucciones de G-L2 oficial 100k con Anscombe, P-P uniforme 50k y P-L2 uniforme 50k. PSNR indicado sobre el recorte."><br>
  <em>Reconstrucciones de G-L2 oficial 100k con Anscombe, P-P uniforme 50k y P-L2 uniforme 50k. PSNR indicado sobre el recorte.</em>
</p>

<p align="center"><strong>Residuo z − x: observación menos reconstrucción.</strong></p>

<p align="center">
  <img src="../docs/tiger_final_models/tiger/peak_30/residuals/z_minus_x_crop.png" width="850" alt="Residuo z − x a peak 30, en el mismo orden que las reconstrucciones. Cero en gris medio; escala común de −0,1 a +0,1."><br>
  <em>Residuo z − x a peak 30.</em>
</p>

<p align="center"><strong>Error y − x: referencia limpia menos reconstrucción.</strong></p>

<p align="center">
  <img src="../docs/tiger_final_models/tiger/peak_30/residuals/y_minus_x_crop.png" width="850" alt="Error y − x a peak 30, en el mismo orden que las reconstrucciones. Cero en gris medio; escala común de −0,1 a +0,1."><br>
  <em>Error y − x a peak 30.</em>
</p>

<p align="center"><strong>Recorte de polo a peak 30.</strong></p>

<p align="center">
  <img src="../docs/polo_final_models/polo/peak_30/reference_crop.png" width="500" alt="Referencia limpia y observación Poisson a peak 30. PSNR indicado sobre el recorte."><br>
  <em>Referencia limpia y observación Poisson a peak 30. PSNR indicado sobre el recorte.</em>
</p>

<p align="center">
  <img src="../docs/polo_final_models/polo/peak_30/models_crop.png" width="750" alt="Reconstrucciones de G-L2 oficial 100k con Anscombe, P-P uniforme 50k y P-L2 uniforme 50k. PSNR indicado sobre el recorte."><br>
  <em>Reconstrucciones de G-L2 oficial 100k con Anscombe, P-P uniforme 50k y P-L2 uniforme 50k. PSNR indicado sobre el recorte.</em>
</p>

<p align="center"><strong>Residuo z − x: observación menos reconstrucción.</strong></p>

<p align="center">
  <img src="../docs/polo_final_models/polo/peak_30/residuals/z_minus_x_crop.png" width="850" alt="Residuo z − x a peak 30, en el mismo orden que las reconstrucciones. Cero en gris medio; escala común de −0,1 a +0,1."><br>
  <em>Residuo z − x a peak 30.</em>
</p>

<p align="center"><strong>Error y − x: referencia limpia menos reconstrucción.</strong></p>

<p align="center">
  <img src="../docs/polo_final_models/polo/peak_30/residuals/y_minus_x_crop.png" width="850" alt="Error y − x a peak 30, en el mismo orden que las reconstrucciones. Cero en gris medio; escala común de −0,1 a +0,1."><br>
  <em>Error y − x a peak 30.</em>
</p>
