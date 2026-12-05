# TDV, ruido poisson e imágenes astronómicas 

## 1. Objetivos

Se procederá a estudiar el rendimiento de Total Deep Variation entrenado con ruido Poisson con imágenes astronómicas reale y simuladas. En particular:

- Aplicar modelos entrenados con ruido poisson a imágenes astronómicas
- Estudiar generalización a otros operadores *A*.
- Distinguir ventajas comparativas de cada modelo ante ruido real.

Para efecto de datos, se usan [Astronomical Image Denoising Dataset](https://www.kaggle.com/datasets/rudraa07/astronomical-image-denoising-dataset) para análisis cuantitativo, y .fits preprocesados para un análiss cuanlitativo acerca de las estructuras que TDV logra recuperar/perservar. Para un análisis fotométrico se emplean con mayor precisión imágenes simuladas.

## 2. Astronomical Image Denoising Dataset

Se usan las imágenes de `clean/` del [Astronomical Image Denoising Dataset](https://www.kaggle.com/datasets/rudraa07/astronomical-image-denoising-dataset) como referencias y les añadimos ruido Poisson sintético para cada *peak* del barrido.

<p align="center">
  <img src="../results/astroset_poisson_100k/comparison_peaks.png" width="1000" alt="PSNR y SSIM medios frente al peak para los tres modelos y la entrada ruidosa."><br>
  <em>PSNR y SSIM medios sobre 600 referencias PNG de Astroset con ruido Poisson sintético.</em>
</p>

<table align="center">
<tr>
<td valign="top" align="center">
<strong>Peak 10</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P uniforme 100k</td><td align="right">23,78</td><td align="right">0,6907</td></tr>
<tr><td align="left">P-L2 uniforme 100k</td><td align="right">23,97</td><td align="right">0,7205</td></tr>
<tr><td align="left">TDV oficial 100k + Anscombe</td><td align="right">24,25</td><td align="right">0,7396</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>Peak 50</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P uniforme 100k</td><td align="right">27,53</td><td align="right">0,8656</td></tr>
<tr><td align="left">P-L2 uniforme 100k</td><td align="right">27,15</td><td align="right">0,8448</td></tr>
<tr><td align="left">TDV oficial 100k + Anscombe</td><td align="right">28,50</td><td align="right">0,8994</td></tr>
</table>
</td>
<td valign="top" align="center">
<strong>Peak 1000</strong><br><br>
<table>
<tr><th>Modelo</th><th>PSNR medio (dB)</th><th>SSIM medio</th></tr>
<tr><td align="left">P-P uniforme 100k</td><td align="right">33,28</td><td align="right">0,9490</td></tr>
<tr><td align="left">P-L2 uniforme 100k</td><td align="right">29,95</td><td align="right">0,8823</td></tr>
<tr><td align="left">TDV oficial 100k + Anscombe</td><td align="right">36,89</td><td align="right">0,9754</td></tr>
</table>
</td>
</tr>
</table>



## 3. Observaciones astronómicas con ruido real

Cada recorte compara la observación *z* con P-P uniforme 100k, P-L2 uniforme 100k y TDV oficial 100k + Anscombe.


<style>
.astro-sweep { position: relative; margin: 0 0 2rem; }
.astro-sweep > input { position: absolute; opacity: 0; width: 1px; height: 1px; }
.astro-peaks { display: flex; flex-wrap: wrap; gap: .5rem; margin: .65rem 0 1rem; }
.astro-peaks label { border: 1px solid #888; border-radius: .25rem; padding: .25rem .6rem; cursor: pointer; white-space: nowrap; }
.astro-recon { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .5rem; }
.astro-models, .astro-residuals { display: none; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .5rem; }
.astro-recon > figure { grid-column: 2; grid-row: 1; }
.astro-recon > .astro-models { grid-column: 1 / -1; grid-row: 2; }
.astro-residuals { margin: .65rem 0 0; }
.astro-sweep figure { margin: 0; min-width: 0; }
.astro-sweep figcaption { text-align: center; font-size: .85em; margin-bottom: .3rem; }
.astro-sweep img { display: block; width: 100%; height: auto; }
.astro-sweep details { margin-top: .6rem; }
.astro-sweep summary { cursor: pointer; }
.astro-zoom h5 { margin: .75rem 0 .45rem; font-size: .95em; }
.astro-sweep > input[data-peak="5"]:checked ~ .astro-peaks label[data-peak="5"],
.astro-sweep > input[data-peak="10"]:checked ~ .astro-peaks label[data-peak="10"],
.astro-sweep > input[data-peak="20"]:checked ~ .astro-peaks label[data-peak="20"],
.astro-sweep > input[data-peak="30"]:checked ~ .astro-peaks label[data-peak="30"],
.astro-sweep > input[data-peak="50"]:checked ~ .astro-peaks label[data-peak="50"],
.astro-sweep > input[data-peak="100"]:checked ~ .astro-peaks label[data-peak="100"],
.astro-sweep > input[data-peak="500"]:checked ~ .astro-peaks label[data-peak="500"],
.astro-sweep > input[data-peak="1000"]:checked ~ .astro-peaks label[data-peak="1000"] { background: #dbe8ff; color: #14213d; font-weight: bold; }
.astro-sweep > input[data-peak="5"]:focus-visible ~ .astro-peaks label[data-peak="5"],
.astro-sweep > input[data-peak="10"]:focus-visible ~ .astro-peaks label[data-peak="10"],
.astro-sweep > input[data-peak="20"]:focus-visible ~ .astro-peaks label[data-peak="20"],
.astro-sweep > input[data-peak="30"]:focus-visible ~ .astro-peaks label[data-peak="30"],
.astro-sweep > input[data-peak="50"]:focus-visible ~ .astro-peaks label[data-peak="50"],
.astro-sweep > input[data-peak="100"]:focus-visible ~ .astro-peaks label[data-peak="100"],
.astro-sweep > input[data-peak="500"]:focus-visible ~ .astro-peaks label[data-peak="500"],
.astro-sweep > input[data-peak="1000"]:focus-visible ~ .astro-peaks label[data-peak="1000"] { outline: 2px solid #77a8ff; outline-offset: 2px; }
.astro-sweep > input[data-peak="5"]:checked ~ :not(.astro-zoom-details) .astro-peak-5,
.astro-sweep > input[data-peak="10"]:checked ~ :not(.astro-zoom-details) .astro-peak-10,
.astro-sweep > input[data-peak="20"]:checked ~ :not(.astro-zoom-details) .astro-peak-20,
.astro-sweep > input[data-peak="30"]:checked ~ :not(.astro-zoom-details) .astro-peak-30,
.astro-sweep > input[data-peak="50"]:checked ~ :not(.astro-zoom-details) .astro-peak-50,
.astro-sweep > input[data-peak="100"]:checked ~ :not(.astro-zoom-details) .astro-peak-100,
.astro-sweep > input[data-peak="500"]:checked ~ :not(.astro-zoom-details) .astro-peak-500,
.astro-sweep > input[data-peak="1000"]:checked ~ :not(.astro-zoom-details) .astro-peak-1000 { display: grid; }
</style>

### 3.1 Campos estelares

#### LMC · campo denso


<section class="astro-sweep" aria-label="LMC · campo denso">
  <input id="lmc-estrellas-peak-5" type="radio" name="lmc-estrellas-peak" data-peak="5" aria-label="LMC · campo denso, peak 5">
  <input id="lmc-estrellas-peak-10" type="radio" name="lmc-estrellas-peak" data-peak="10" aria-label="LMC · campo denso, peak 10">
  <input id="lmc-estrellas-peak-20" type="radio" name="lmc-estrellas-peak" data-peak="20" aria-label="LMC · campo denso, peak 20">
  <input id="lmc-estrellas-peak-30" type="radio" name="lmc-estrellas-peak" data-peak="30" aria-label="LMC · campo denso, peak 30">
  <input id="lmc-estrellas-peak-50" type="radio" name="lmc-estrellas-peak" data-peak="50" aria-label="LMC · campo denso, peak 50" checked>
  <input id="lmc-estrellas-peak-100" type="radio" name="lmc-estrellas-peak" data-peak="100" aria-label="LMC · campo denso, peak 100">
  <input id="lmc-estrellas-peak-500" type="radio" name="lmc-estrellas-peak" data-peak="500" aria-label="LMC · campo denso, peak 500">
  <input id="lmc-estrellas-peak-1000" type="radio" name="lmc-estrellas-peak" data-peak="1000" aria-label="LMC · campo denso, peak 1000">
  <div class="astro-peaks">
    <label for="lmc-estrellas-peak-5" data-peak="5">Peak 5</label>
    <label for="lmc-estrellas-peak-10" data-peak="10">Peak 10</label>
    <label for="lmc-estrellas-peak-20" data-peak="20">Peak 20</label>
    <label for="lmc-estrellas-peak-30" data-peak="30">Peak 30</label>
    <label for="lmc-estrellas-peak-50" data-peak="50">Peak 50</label>
    <label for="lmc-estrellas-peak-100" data-peak="100">Peak 100</label>
    <label for="lmc-estrellas-peak-500" data-peak="500">Peak 500</label>
    <label for="lmc-estrellas-peak-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-recon">
    <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/z.png" alt="Observación de LMC · campo denso" loading="lazy"></figure>
    <div class="astro-models astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_stars_crop/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Campo denso de estrellas · 330 × 330 px</h5>
      <input id="lmc-estrellas-peak-zoom-1-5" type="radio" name="lmc-estrellas-peak-zoom-1" data-peak="5" aria-label="Campo denso de estrellas · 330 × 330 px, peak 5">
      <input id="lmc-estrellas-peak-zoom-1-10" type="radio" name="lmc-estrellas-peak-zoom-1" data-peak="10" aria-label="Campo denso de estrellas · 330 × 330 px, peak 10">
      <input id="lmc-estrellas-peak-zoom-1-20" type="radio" name="lmc-estrellas-peak-zoom-1" data-peak="20" aria-label="Campo denso de estrellas · 330 × 330 px, peak 20">
      <input id="lmc-estrellas-peak-zoom-1-30" type="radio" name="lmc-estrellas-peak-zoom-1" data-peak="30" aria-label="Campo denso de estrellas · 330 × 330 px, peak 30">
      <input id="lmc-estrellas-peak-zoom-1-50" type="radio" name="lmc-estrellas-peak-zoom-1" data-peak="50" aria-label="Campo denso de estrellas · 330 × 330 px, peak 50" checked>
      <input id="lmc-estrellas-peak-zoom-1-100" type="radio" name="lmc-estrellas-peak-zoom-1" data-peak="100" aria-label="Campo denso de estrellas · 330 × 330 px, peak 100">
      <input id="lmc-estrellas-peak-zoom-1-500" type="radio" name="lmc-estrellas-peak-zoom-1" data-peak="500" aria-label="Campo denso de estrellas · 330 × 330 px, peak 500">
      <input id="lmc-estrellas-peak-zoom-1-1000" type="radio" name="lmc-estrellas-peak-zoom-1" data-peak="1000" aria-label="Campo denso de estrellas · 330 × 330 px, peak 1000">
      <div class="astro-peaks">
        <label for="lmc-estrellas-peak-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="lmc-estrellas-peak-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="lmc-estrellas-peak-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="lmc-estrellas-peak-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="lmc-estrellas-peak-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="lmc-estrellas-peak-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="lmc-estrellas-peak-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="lmc-estrellas-peak-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-recon">
        <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/z.png" alt="Campo denso de estrellas: observación ampliada" loading="lazy"></figure>
      <div class="astro-models astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_10/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_10/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_20/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_20/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_30/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_30/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_50/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_50/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_100/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_100/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_500/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_500/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_1000/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_1000/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
      <div class="astro-residuals astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_10/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_10/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_20/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_20/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_30/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_30/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_50/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_50/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_100/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_100/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_500/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_500/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_1000/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_stars_crop/campo_denso/peak_1000/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </details>
    </div>
  </details>
</section>

#### M20 · canal verde
<section class="astro-sweep" aria-label="M20 · canal verde">
  <input id="m20-verde-peak-5" type="radio" name="m20-verde-peak" data-peak="5" aria-label="M20 · canal verde, peak 5">
  <input id="m20-verde-peak-10" type="radio" name="m20-verde-peak" data-peak="10" aria-label="M20 · canal verde, peak 10">
  <input id="m20-verde-peak-20" type="radio" name="m20-verde-peak" data-peak="20" aria-label="M20 · canal verde, peak 20">
  <input id="m20-verde-peak-30" type="radio" name="m20-verde-peak" data-peak="30" aria-label="M20 · canal verde, peak 30">
  <input id="m20-verde-peak-50" type="radio" name="m20-verde-peak" data-peak="50" aria-label="M20 · canal verde, peak 50" checked>
  <input id="m20-verde-peak-100" type="radio" name="m20-verde-peak" data-peak="100" aria-label="M20 · canal verde, peak 100">
  <input id="m20-verde-peak-500" type="radio" name="m20-verde-peak" data-peak="500" aria-label="M20 · canal verde, peak 500">
  <input id="m20-verde-peak-1000" type="radio" name="m20-verde-peak" data-peak="1000" aria-label="M20 · canal verde, peak 1000">
  <div class="astro-peaks">
    <label for="m20-verde-peak-5" data-peak="5">Peak 5</label>
    <label for="m20-verde-peak-10" data-peak="10">Peak 10</label>
    <label for="m20-verde-peak-20" data-peak="20">Peak 20</label>
    <label for="m20-verde-peak-30" data-peak="30">Peak 30</label>
    <label for="m20-verde-peak-50" data-peak="50">Peak 50</label>
    <label for="m20-verde-peak-100" data-peak="100">Peak 100</label>
    <label for="m20-verde-peak-500" data-peak="500">Peak 500</label>
    <label for="m20-verde-peak-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-recon">
    <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/z.png" alt="Observación de M20 · canal verde" loading="lazy"></figure>
    <div class="astro-models astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/m20_greennoise_G/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Estrella brillante · 220 × 216 px</h5>
      <input id="m20-verde-peak-zoom-1-5" type="radio" name="m20-verde-peak-zoom-1" data-peak="5" aria-label="Estrella brillante · 220 × 216 px, peak 5">
      <input id="m20-verde-peak-zoom-1-10" type="radio" name="m20-verde-peak-zoom-1" data-peak="10" aria-label="Estrella brillante · 220 × 216 px, peak 10">
      <input id="m20-verde-peak-zoom-1-20" type="radio" name="m20-verde-peak-zoom-1" data-peak="20" aria-label="Estrella brillante · 220 × 216 px, peak 20">
      <input id="m20-verde-peak-zoom-1-30" type="radio" name="m20-verde-peak-zoom-1" data-peak="30" aria-label="Estrella brillante · 220 × 216 px, peak 30">
      <input id="m20-verde-peak-zoom-1-50" type="radio" name="m20-verde-peak-zoom-1" data-peak="50" aria-label="Estrella brillante · 220 × 216 px, peak 50" checked>
      <input id="m20-verde-peak-zoom-1-100" type="radio" name="m20-verde-peak-zoom-1" data-peak="100" aria-label="Estrella brillante · 220 × 216 px, peak 100">
      <input id="m20-verde-peak-zoom-1-500" type="radio" name="m20-verde-peak-zoom-1" data-peak="500" aria-label="Estrella brillante · 220 × 216 px, peak 500">
      <input id="m20-verde-peak-zoom-1-1000" type="radio" name="m20-verde-peak-zoom-1" data-peak="1000" aria-label="Estrella brillante · 220 × 216 px, peak 1000">
      <div class="astro-peaks">
        <label for="m20-verde-peak-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="m20-verde-peak-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="m20-verde-peak-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="m20-verde-peak-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="m20-verde-peak-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="m20-verde-peak-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="m20-verde-peak-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="m20-verde-peak-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-recon">
        <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/z.png" alt="Estrella brillante: observación ampliada" loading="lazy"></figure>
      <div class="astro-models astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_10/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_10/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_20/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_20/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_30/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_30/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_50/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_50/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_100/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_100/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_500/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_500/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_1000/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_1000/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
      <div class="astro-residuals astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_10/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_10/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_20/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_20/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_30/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_30/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_50/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_50/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_100/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_100/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_500/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_500/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_1000/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/estrella_beam/peak_1000/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </details>
    </div>
    <div class="astro-zoom astro-sweep">
      <h5>Brazo inferior · 220 × 216 px</h5>
      <input id="m20-verde-peak-zoom-2-5" type="radio" name="m20-verde-peak-zoom-2" data-peak="5" aria-label="Brazo inferior · 220 × 216 px, peak 5">
      <input id="m20-verde-peak-zoom-2-10" type="radio" name="m20-verde-peak-zoom-2" data-peak="10" aria-label="Brazo inferior · 220 × 216 px, peak 10">
      <input id="m20-verde-peak-zoom-2-20" type="radio" name="m20-verde-peak-zoom-2" data-peak="20" aria-label="Brazo inferior · 220 × 216 px, peak 20">
      <input id="m20-verde-peak-zoom-2-30" type="radio" name="m20-verde-peak-zoom-2" data-peak="30" aria-label="Brazo inferior · 220 × 216 px, peak 30">
      <input id="m20-verde-peak-zoom-2-50" type="radio" name="m20-verde-peak-zoom-2" data-peak="50" aria-label="Brazo inferior · 220 × 216 px, peak 50" checked>
      <input id="m20-verde-peak-zoom-2-100" type="radio" name="m20-verde-peak-zoom-2" data-peak="100" aria-label="Brazo inferior · 220 × 216 px, peak 100">
      <input id="m20-verde-peak-zoom-2-500" type="radio" name="m20-verde-peak-zoom-2" data-peak="500" aria-label="Brazo inferior · 220 × 216 px, peak 500">
      <input id="m20-verde-peak-zoom-2-1000" type="radio" name="m20-verde-peak-zoom-2" data-peak="1000" aria-label="Brazo inferior · 220 × 216 px, peak 1000">
      <div class="astro-peaks">
        <label for="m20-verde-peak-zoom-2-5" data-peak="5">Peak 5</label>
        <label for="m20-verde-peak-zoom-2-10" data-peak="10">Peak 10</label>
        <label for="m20-verde-peak-zoom-2-20" data-peak="20">Peak 20</label>
        <label for="m20-verde-peak-zoom-2-30" data-peak="30">Peak 30</label>
        <label for="m20-verde-peak-zoom-2-50" data-peak="50">Peak 50</label>
        <label for="m20-verde-peak-zoom-2-100" data-peak="100">Peak 100</label>
        <label for="m20-verde-peak-zoom-2-500" data-peak="500">Peak 500</label>
        <label for="m20-verde-peak-zoom-2-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-recon">
        <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/z.png" alt="Brazo inferior: observación ampliada" loading="lazy"></figure>
      <div class="astro-models astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_10/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_10/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_20/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_20/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_30/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_30/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_50/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_50/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_100/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_100/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_500/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_500/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_1000/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_1000/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
      <div class="astro-residuals astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_10/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_10/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_20/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_20/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_30/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_30/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_50/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_50/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_100/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_100/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_500/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_500/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_1000/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/m20_greennoise_G/brazo_inferior/peak_1000/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </details>
    </div>
  </details>
</section>

### 3.2 Nebulosidad y bordes

#### B33 

##### B33 · brazo de la nebulosidad

<section class="astro-sweep" aria-label="B33 · brazo de la nebulosidad">
  <input id="b33-brazo-peak-5" type="radio" name="b33-brazo-peak" data-peak="5" aria-label="B33 · brazo de la nebulosidad, peak 5">
  <input id="b33-brazo-peak-10" type="radio" name="b33-brazo-peak" data-peak="10" aria-label="B33 · brazo de la nebulosidad, peak 10">
  <input id="b33-brazo-peak-20" type="radio" name="b33-brazo-peak" data-peak="20" aria-label="B33 · brazo de la nebulosidad, peak 20">
  <input id="b33-brazo-peak-30" type="radio" name="b33-brazo-peak" data-peak="30" aria-label="B33 · brazo de la nebulosidad, peak 30">
  <input id="b33-brazo-peak-50" type="radio" name="b33-brazo-peak" data-peak="50" aria-label="B33 · brazo de la nebulosidad, peak 50" checked>
  <input id="b33-brazo-peak-100" type="radio" name="b33-brazo-peak" data-peak="100" aria-label="B33 · brazo de la nebulosidad, peak 100">
  <input id="b33-brazo-peak-500" type="radio" name="b33-brazo-peak" data-peak="500" aria-label="B33 · brazo de la nebulosidad, peak 500">
  <input id="b33-brazo-peak-1000" type="radio" name="b33-brazo-peak" data-peak="1000" aria-label="B33 · brazo de la nebulosidad, peak 1000">
  <div class="astro-peaks">
    <label for="b33-brazo-peak-5" data-peak="5">Peak 5</label>
    <label for="b33-brazo-peak-10" data-peak="10">Peak 10</label>
    <label for="b33-brazo-peak-20" data-peak="20">Peak 20</label>
    <label for="b33-brazo-peak-30" data-peak="30">Peak 30</label>
    <label for="b33-brazo-peak-50" data-peak="50">Peak 50</label>
    <label for="b33-brazo-peak-100" data-peak="100">Peak 100</label>
    <label for="b33-brazo-peak-500" data-peak="500">Peak 500</label>
    <label for="b33-brazo-peak-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-recon">
    <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/z.png" alt="Observación de B33 · brazo de la nebulosidad" loading="lazy"></figure>
    <div class="astro-models astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_arm_crop/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Borde de la nebulosidad · 260 × 260 px</h5>
      <input id="b33-brazo-peak-zoom-1-5" type="radio" name="b33-brazo-peak-zoom-1" data-peak="5" aria-label="Borde de la nebulosidad · 260 × 260 px, peak 5">
      <input id="b33-brazo-peak-zoom-1-10" type="radio" name="b33-brazo-peak-zoom-1" data-peak="10" aria-label="Borde de la nebulosidad · 260 × 260 px, peak 10">
      <input id="b33-brazo-peak-zoom-1-20" type="radio" name="b33-brazo-peak-zoom-1" data-peak="20" aria-label="Borde de la nebulosidad · 260 × 260 px, peak 20">
      <input id="b33-brazo-peak-zoom-1-30" type="radio" name="b33-brazo-peak-zoom-1" data-peak="30" aria-label="Borde de la nebulosidad · 260 × 260 px, peak 30">
      <input id="b33-brazo-peak-zoom-1-50" type="radio" name="b33-brazo-peak-zoom-1" data-peak="50" aria-label="Borde de la nebulosidad · 260 × 260 px, peak 50" checked>
      <input id="b33-brazo-peak-zoom-1-100" type="radio" name="b33-brazo-peak-zoom-1" data-peak="100" aria-label="Borde de la nebulosidad · 260 × 260 px, peak 100">
      <input id="b33-brazo-peak-zoom-1-500" type="radio" name="b33-brazo-peak-zoom-1" data-peak="500" aria-label="Borde de la nebulosidad · 260 × 260 px, peak 500">
      <input id="b33-brazo-peak-zoom-1-1000" type="radio" name="b33-brazo-peak-zoom-1" data-peak="1000" aria-label="Borde de la nebulosidad · 260 × 260 px, peak 1000">
      <div class="astro-peaks">
        <label for="b33-brazo-peak-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="b33-brazo-peak-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="b33-brazo-peak-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="b33-brazo-peak-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="b33-brazo-peak-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="b33-brazo-peak-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="b33-brazo-peak-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="b33-brazo-peak-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-recon">
        <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/z.png" alt="Borde de la nebulosidad: observación ampliada" loading="lazy"></figure>
      <div class="astro-models astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_10/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_10/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_20/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_20/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_30/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_30/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_50/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_50/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_100/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_100/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_500/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_500/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_1000/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_1000/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
      <div class="astro-residuals astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_10/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_10/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_20/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_20/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_30/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_30/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_50/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_50/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_100/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_100/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_500/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_500/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_1000/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_arm_crop/borde_nebular/peak_1000/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </details>
    </div>
  </details>
</section>

##### B33 · región del haz

<section class="astro-sweep" aria-label="B33 · región del haz">
  <input id="b33-haz-peak-5" type="radio" name="b33-haz-peak" data-peak="5" aria-label="B33 · región del haz, peak 5">
  <input id="b33-haz-peak-10" type="radio" name="b33-haz-peak" data-peak="10" aria-label="B33 · región del haz, peak 10">
  <input id="b33-haz-peak-20" type="radio" name="b33-haz-peak" data-peak="20" aria-label="B33 · región del haz, peak 20">
  <input id="b33-haz-peak-30" type="radio" name="b33-haz-peak" data-peak="30" aria-label="B33 · región del haz, peak 30">
  <input id="b33-haz-peak-50" type="radio" name="b33-haz-peak" data-peak="50" aria-label="B33 · región del haz, peak 50" checked>
  <input id="b33-haz-peak-100" type="radio" name="b33-haz-peak" data-peak="100" aria-label="B33 · región del haz, peak 100">
  <input id="b33-haz-peak-500" type="radio" name="b33-haz-peak" data-peak="500" aria-label="B33 · región del haz, peak 500">
  <input id="b33-haz-peak-1000" type="radio" name="b33-haz-peak" data-peak="1000" aria-label="B33 · región del haz, peak 1000">
  <div class="astro-peaks">
    <label for="b33-haz-peak-5" data-peak="5">Peak 5</label>
    <label for="b33-haz-peak-10" data-peak="10">Peak 10</label>
    <label for="b33-haz-peak-20" data-peak="20">Peak 20</label>
    <label for="b33-haz-peak-30" data-peak="30">Peak 30</label>
    <label for="b33-haz-peak-50" data-peak="50">Peak 50</label>
    <label for="b33-haz-peak-100" data-peak="100">Peak 100</label>
    <label for="b33-haz-peak-500" data-peak="500">Peak 500</label>
    <label for="b33-haz-peak-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-recon">
    <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/z.png" alt="Observación de B33 · región del haz" loading="lazy"></figure>
    <div class="astro-models astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_beam_crop/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Estrella brillante · 520 × 520 px</h5>
      <input id="b33-haz-peak-zoom-1-5" type="radio" name="b33-haz-peak-zoom-1" data-peak="5" aria-label="Estrella brillante · 520 × 520 px, peak 5">
      <input id="b33-haz-peak-zoom-1-10" type="radio" name="b33-haz-peak-zoom-1" data-peak="10" aria-label="Estrella brillante · 520 × 520 px, peak 10">
      <input id="b33-haz-peak-zoom-1-20" type="radio" name="b33-haz-peak-zoom-1" data-peak="20" aria-label="Estrella brillante · 520 × 520 px, peak 20">
      <input id="b33-haz-peak-zoom-1-30" type="radio" name="b33-haz-peak-zoom-1" data-peak="30" aria-label="Estrella brillante · 520 × 520 px, peak 30">
      <input id="b33-haz-peak-zoom-1-50" type="radio" name="b33-haz-peak-zoom-1" data-peak="50" aria-label="Estrella brillante · 520 × 520 px, peak 50" checked>
      <input id="b33-haz-peak-zoom-1-100" type="radio" name="b33-haz-peak-zoom-1" data-peak="100" aria-label="Estrella brillante · 520 × 520 px, peak 100">
      <input id="b33-haz-peak-zoom-1-500" type="radio" name="b33-haz-peak-zoom-1" data-peak="500" aria-label="Estrella brillante · 520 × 520 px, peak 500">
      <input id="b33-haz-peak-zoom-1-1000" type="radio" name="b33-haz-peak-zoom-1" data-peak="1000" aria-label="Estrella brillante · 520 × 520 px, peak 1000">
      <div class="astro-peaks">
        <label for="b33-haz-peak-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="b33-haz-peak-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="b33-haz-peak-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="b33-haz-peak-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="b33-haz-peak-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="b33-haz-peak-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="b33-haz-peak-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="b33-haz-peak-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-recon">
        <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/z.png" alt="Estrella brillante: observación ampliada" loading="lazy"></figure>
      <div class="astro-models astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_10/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_10/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_20/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_20/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_30/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_30/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_50/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_50/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_100/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_100/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_500/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_500/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_1000/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_1000/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
      <div class="astro-residuals astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_10/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_10/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_20/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_20/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_30/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_30/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_50/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_50/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_100/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_100/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_500/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_500/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_1000/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/estrella_beam/peak_1000/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </details>
    </div>
    <div class="astro-zoom astro-sweep">
      <h5>Nebulosidad superior derecha · 520 × 520 px</h5>
      <input id="b33-haz-peak-zoom-2-5" type="radio" name="b33-haz-peak-zoom-2" data-peak="5" aria-label="Nebulosidad superior derecha · 520 × 520 px, peak 5">
      <input id="b33-haz-peak-zoom-2-10" type="radio" name="b33-haz-peak-zoom-2" data-peak="10" aria-label="Nebulosidad superior derecha · 520 × 520 px, peak 10">
      <input id="b33-haz-peak-zoom-2-20" type="radio" name="b33-haz-peak-zoom-2" data-peak="20" aria-label="Nebulosidad superior derecha · 520 × 520 px, peak 20">
      <input id="b33-haz-peak-zoom-2-30" type="radio" name="b33-haz-peak-zoom-2" data-peak="30" aria-label="Nebulosidad superior derecha · 520 × 520 px, peak 30">
      <input id="b33-haz-peak-zoom-2-50" type="radio" name="b33-haz-peak-zoom-2" data-peak="50" aria-label="Nebulosidad superior derecha · 520 × 520 px, peak 50" checked>
      <input id="b33-haz-peak-zoom-2-100" type="radio" name="b33-haz-peak-zoom-2" data-peak="100" aria-label="Nebulosidad superior derecha · 520 × 520 px, peak 100">
      <input id="b33-haz-peak-zoom-2-500" type="radio" name="b33-haz-peak-zoom-2" data-peak="500" aria-label="Nebulosidad superior derecha · 520 × 520 px, peak 500">
      <input id="b33-haz-peak-zoom-2-1000" type="radio" name="b33-haz-peak-zoom-2" data-peak="1000" aria-label="Nebulosidad superior derecha · 520 × 520 px, peak 1000">
      <div class="astro-peaks">
        <label for="b33-haz-peak-zoom-2-5" data-peak="5">Peak 5</label>
        <label for="b33-haz-peak-zoom-2-10" data-peak="10">Peak 10</label>
        <label for="b33-haz-peak-zoom-2-20" data-peak="20">Peak 20</label>
        <label for="b33-haz-peak-zoom-2-30" data-peak="30">Peak 30</label>
        <label for="b33-haz-peak-zoom-2-50" data-peak="50">Peak 50</label>
        <label for="b33-haz-peak-zoom-2-100" data-peak="100">Peak 100</label>
        <label for="b33-haz-peak-zoom-2-500" data-peak="500">Peak 500</label>
        <label for="b33-haz-peak-zoom-2-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-recon">
        <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/z.png" alt="Nebulosidad superior derecha: observación ampliada" loading="lazy"></figure>
      <div class="astro-models astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_10/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_10/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_20/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_20/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_30/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_30/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_50/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_50/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_100/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_100/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_500/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_500/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_1000/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_1000/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
      <div class="astro-residuals astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_10/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_10/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_20/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_20/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_30/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_30/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_50/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_50/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_100/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_100/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_500/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_500/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_1000/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_beam_crop/nebulosidad_superior_derecha/peak_1000/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </details>
    </div>
  </details>
</section>

##### B33 · campo estelar

<section class="astro-sweep" aria-label="B33 · campo estelar">
  <input id="b33-estrellas-peak-5" type="radio" name="b33-estrellas-peak" data-peak="5" aria-label="B33 · campo estelar, peak 5">
  <input id="b33-estrellas-peak-10" type="radio" name="b33-estrellas-peak" data-peak="10" aria-label="B33 · campo estelar, peak 10">
  <input id="b33-estrellas-peak-20" type="radio" name="b33-estrellas-peak" data-peak="20" aria-label="B33 · campo estelar, peak 20">
  <input id="b33-estrellas-peak-30" type="radio" name="b33-estrellas-peak" data-peak="30" aria-label="B33 · campo estelar, peak 30">
  <input id="b33-estrellas-peak-50" type="radio" name="b33-estrellas-peak" data-peak="50" aria-label="B33 · campo estelar, peak 50" checked>
  <input id="b33-estrellas-peak-100" type="radio" name="b33-estrellas-peak" data-peak="100" aria-label="B33 · campo estelar, peak 100">
  <input id="b33-estrellas-peak-500" type="radio" name="b33-estrellas-peak" data-peak="500" aria-label="B33 · campo estelar, peak 500">
  <input id="b33-estrellas-peak-1000" type="radio" name="b33-estrellas-peak" data-peak="1000" aria-label="B33 · campo estelar, peak 1000">
  <div class="astro-peaks">
    <label for="b33-estrellas-peak-5" data-peak="5">Peak 5</label>
    <label for="b33-estrellas-peak-10" data-peak="10">Peak 10</label>
    <label for="b33-estrellas-peak-20" data-peak="20">Peak 20</label>
    <label for="b33-estrellas-peak-30" data-peak="30">Peak 30</label>
    <label for="b33-estrellas-peak-50" data-peak="50">Peak 50</label>
    <label for="b33-estrellas-peak-100" data-peak="100">Peak 100</label>
    <label for="b33-estrellas-peak-500" data-peak="500">Peak 500</label>
    <label for="b33-estrellas-peak-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-recon">
    <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/z.png" alt="Observación de B33 · campo estelar" loading="lazy"></figure>
    <div class="astro-models astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_3255_750s_stars_crop/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Centro del campo estelar · 328 × 328 px</h5>
      <input id="b33-estrellas-peak-zoom-1-5" type="radio" name="b33-estrellas-peak-zoom-1" data-peak="5" aria-label="Centro del campo estelar · 328 × 328 px, peak 5">
      <input id="b33-estrellas-peak-zoom-1-10" type="radio" name="b33-estrellas-peak-zoom-1" data-peak="10" aria-label="Centro del campo estelar · 328 × 328 px, peak 10">
      <input id="b33-estrellas-peak-zoom-1-20" type="radio" name="b33-estrellas-peak-zoom-1" data-peak="20" aria-label="Centro del campo estelar · 328 × 328 px, peak 20">
      <input id="b33-estrellas-peak-zoom-1-30" type="radio" name="b33-estrellas-peak-zoom-1" data-peak="30" aria-label="Centro del campo estelar · 328 × 328 px, peak 30">
      <input id="b33-estrellas-peak-zoom-1-50" type="radio" name="b33-estrellas-peak-zoom-1" data-peak="50" aria-label="Centro del campo estelar · 328 × 328 px, peak 50" checked>
      <input id="b33-estrellas-peak-zoom-1-100" type="radio" name="b33-estrellas-peak-zoom-1" data-peak="100" aria-label="Centro del campo estelar · 328 × 328 px, peak 100">
      <input id="b33-estrellas-peak-zoom-1-500" type="radio" name="b33-estrellas-peak-zoom-1" data-peak="500" aria-label="Centro del campo estelar · 328 × 328 px, peak 500">
      <input id="b33-estrellas-peak-zoom-1-1000" type="radio" name="b33-estrellas-peak-zoom-1" data-peak="1000" aria-label="Centro del campo estelar · 328 × 328 px, peak 1000">
      <div class="astro-peaks">
        <label for="b33-estrellas-peak-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="b33-estrellas-peak-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="b33-estrellas-peak-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="b33-estrellas-peak-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="b33-estrellas-peak-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="b33-estrellas-peak-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="b33-estrellas-peak-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="b33-estrellas-peak-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-recon">
        <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/z.png" alt="Centro del campo estelar: observación ampliada" loading="lazy"></figure>
      <div class="astro-models astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_10/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_10/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_20/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_20/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_30/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_30/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_50/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_50/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_100/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_100/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_500/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_500/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_1000/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_1000/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
      <div class="astro-residuals astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_10/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_10/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_20/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_20/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_30/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_30/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_50/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_50/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_100/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_100/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_500/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_500/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_1000/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_3255_750s_stars_crop/campo_estelar/peak_1000/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </details>
    </div>
  </details>
</section>

#### LMC · región de nebulosidad

<section class="astro-sweep" aria-label="LMC · región de nebulosidad">
  <input id="lmc-nebulosa-peak-5" type="radio" name="lmc-nebulosa-peak" data-peak="5" aria-label="LMC · región de nebulosidad, peak 5">
  <input id="lmc-nebulosa-peak-10" type="radio" name="lmc-nebulosa-peak" data-peak="10" aria-label="LMC · región de nebulosidad, peak 10">
  <input id="lmc-nebulosa-peak-20" type="radio" name="lmc-nebulosa-peak" data-peak="20" aria-label="LMC · región de nebulosidad, peak 20">
  <input id="lmc-nebulosa-peak-30" type="radio" name="lmc-nebulosa-peak" data-peak="30" aria-label="LMC · región de nebulosidad, peak 30">
  <input id="lmc-nebulosa-peak-50" type="radio" name="lmc-nebulosa-peak" data-peak="50" aria-label="LMC · región de nebulosidad, peak 50" checked>
  <input id="lmc-nebulosa-peak-100" type="radio" name="lmc-nebulosa-peak" data-peak="100" aria-label="LMC · región de nebulosidad, peak 100">
  <input id="lmc-nebulosa-peak-500" type="radio" name="lmc-nebulosa-peak" data-peak="500" aria-label="LMC · región de nebulosidad, peak 500">
  <input id="lmc-nebulosa-peak-1000" type="radio" name="lmc-nebulosa-peak" data-peak="1000" aria-label="LMC · región de nebulosidad, peak 1000">
  <div class="astro-peaks">
    <label for="lmc-nebulosa-peak-5" data-peak="5">Peak 5</label>
    <label for="lmc-nebulosa-peak-10" data-peak="10">Peak 10</label>
    <label for="lmc-nebulosa-peak-20" data-peak="20">Peak 20</label>
    <label for="lmc-nebulosa-peak-30" data-peak="30">Peak 30</label>
    <label for="lmc-nebulosa-peak-50" data-peak="50">Peak 50</label>
    <label for="lmc-nebulosa-peak-100" data-peak="100">Peak 100</label>
    <label for="lmc-nebulosa-peak-500" data-peak="500">Peak 500</label>
    <label for="lmc-nebulosa-peak-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-recon">
    <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/z.png" alt="Observación de LMC · región de nebulosidad" loading="lazy"></figure>
    <div class="astro-models astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/l_2730_750s_neb/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Centro de la nebulosidad · 342 × 342 px</h5>
      <input id="lmc-nebulosa-peak-zoom-1-5" type="radio" name="lmc-nebulosa-peak-zoom-1" data-peak="5" aria-label="Centro de la nebulosidad · 342 × 342 px, peak 5">
      <input id="lmc-nebulosa-peak-zoom-1-10" type="radio" name="lmc-nebulosa-peak-zoom-1" data-peak="10" aria-label="Centro de la nebulosidad · 342 × 342 px, peak 10">
      <input id="lmc-nebulosa-peak-zoom-1-20" type="radio" name="lmc-nebulosa-peak-zoom-1" data-peak="20" aria-label="Centro de la nebulosidad · 342 × 342 px, peak 20">
      <input id="lmc-nebulosa-peak-zoom-1-30" type="radio" name="lmc-nebulosa-peak-zoom-1" data-peak="30" aria-label="Centro de la nebulosidad · 342 × 342 px, peak 30">
      <input id="lmc-nebulosa-peak-zoom-1-50" type="radio" name="lmc-nebulosa-peak-zoom-1" data-peak="50" aria-label="Centro de la nebulosidad · 342 × 342 px, peak 50" checked>
      <input id="lmc-nebulosa-peak-zoom-1-100" type="radio" name="lmc-nebulosa-peak-zoom-1" data-peak="100" aria-label="Centro de la nebulosidad · 342 × 342 px, peak 100">
      <input id="lmc-nebulosa-peak-zoom-1-500" type="radio" name="lmc-nebulosa-peak-zoom-1" data-peak="500" aria-label="Centro de la nebulosidad · 342 × 342 px, peak 500">
      <input id="lmc-nebulosa-peak-zoom-1-1000" type="radio" name="lmc-nebulosa-peak-zoom-1" data-peak="1000" aria-label="Centro de la nebulosidad · 342 × 342 px, peak 1000">
      <div class="astro-peaks">
        <label for="lmc-nebulosa-peak-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="lmc-nebulosa-peak-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="lmc-nebulosa-peak-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="lmc-nebulosa-peak-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="lmc-nebulosa-peak-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="lmc-nebulosa-peak-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="lmc-nebulosa-peak-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="lmc-nebulosa-peak-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-recon">
        <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/z.png" alt="Centro de la nebulosidad: observación ampliada" loading="lazy"></figure>
      <div class="astro-models astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_10/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_10/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_20/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_20/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_30/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_30/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_50/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_50/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_100/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_100/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_500/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_500/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_1000/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_1000/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
      <div class="astro-residuals astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_10/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_10/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_20/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_20/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_30/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_30/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_50/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_50/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_100/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_100/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_500/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_500/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_1000/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/centro/peak_1000/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </details>
    </div>
    <div class="astro-zoom astro-sweep">
      <h5>Esquina superior izquierda · 342 × 342 px</h5>
      <input id="lmc-nebulosa-peak-zoom-2-5" type="radio" name="lmc-nebulosa-peak-zoom-2" data-peak="5" aria-label="Esquina superior izquierda · 342 × 342 px, peak 5">
      <input id="lmc-nebulosa-peak-zoom-2-10" type="radio" name="lmc-nebulosa-peak-zoom-2" data-peak="10" aria-label="Esquina superior izquierda · 342 × 342 px, peak 10">
      <input id="lmc-nebulosa-peak-zoom-2-20" type="radio" name="lmc-nebulosa-peak-zoom-2" data-peak="20" aria-label="Esquina superior izquierda · 342 × 342 px, peak 20">
      <input id="lmc-nebulosa-peak-zoom-2-30" type="radio" name="lmc-nebulosa-peak-zoom-2" data-peak="30" aria-label="Esquina superior izquierda · 342 × 342 px, peak 30">
      <input id="lmc-nebulosa-peak-zoom-2-50" type="radio" name="lmc-nebulosa-peak-zoom-2" data-peak="50" aria-label="Esquina superior izquierda · 342 × 342 px, peak 50" checked>
      <input id="lmc-nebulosa-peak-zoom-2-100" type="radio" name="lmc-nebulosa-peak-zoom-2" data-peak="100" aria-label="Esquina superior izquierda · 342 × 342 px, peak 100">
      <input id="lmc-nebulosa-peak-zoom-2-500" type="radio" name="lmc-nebulosa-peak-zoom-2" data-peak="500" aria-label="Esquina superior izquierda · 342 × 342 px, peak 500">
      <input id="lmc-nebulosa-peak-zoom-2-1000" type="radio" name="lmc-nebulosa-peak-zoom-2" data-peak="1000" aria-label="Esquina superior izquierda · 342 × 342 px, peak 1000">
      <div class="astro-peaks">
        <label for="lmc-nebulosa-peak-zoom-2-5" data-peak="5">Peak 5</label>
        <label for="lmc-nebulosa-peak-zoom-2-10" data-peak="10">Peak 10</label>
        <label for="lmc-nebulosa-peak-zoom-2-20" data-peak="20">Peak 20</label>
        <label for="lmc-nebulosa-peak-zoom-2-30" data-peak="30">Peak 30</label>
        <label for="lmc-nebulosa-peak-zoom-2-50" data-peak="50">Peak 50</label>
        <label for="lmc-nebulosa-peak-zoom-2-100" data-peak="100">Peak 100</label>
        <label for="lmc-nebulosa-peak-zoom-2-500" data-peak="500">Peak 500</label>
        <label for="lmc-nebulosa-peak-zoom-2-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-recon">
        <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/z.png" alt="Esquina superior izquierda: observación ampliada" loading="lazy"></figure>
      <div class="astro-models astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_10/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_10/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_20/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_20/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_30/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_30/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_50/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_50/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_100/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_100/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_500/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_500/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_1000/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_1000/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
      <div class="astro-residuals astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_10/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_10/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_20/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_20/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_30/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_30/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_50/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_50/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_100/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_100/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_500/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_500/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_1000/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/l_2730_750s_neb/esquina_superior_izquierda/peak_1000/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </details>
    </div>
  </details>
</section>

### 3.3 Estructura galáctica de bajo contraste

#### Malin 1 · núcleo y estructura exterior


<section class="astro-sweep" aria-label="Malin 1 · núcleo y estructura exterior">
  <input id="malin-1-peak-5" type="radio" name="malin-1-peak" data-peak="5" aria-label="Malin 1 · núcleo y estructura exterior, peak 5">
  <input id="malin-1-peak-10" type="radio" name="malin-1-peak" data-peak="10" aria-label="Malin 1 · núcleo y estructura exterior, peak 10">
  <input id="malin-1-peak-20" type="radio" name="malin-1-peak" data-peak="20" aria-label="Malin 1 · núcleo y estructura exterior, peak 20">
  <input id="malin-1-peak-30" type="radio" name="malin-1-peak" data-peak="30" aria-label="Malin 1 · núcleo y estructura exterior, peak 30">
  <input id="malin-1-peak-50" type="radio" name="malin-1-peak" data-peak="50" aria-label="Malin 1 · núcleo y estructura exterior, peak 50" checked>
  <input id="malin-1-peak-100" type="radio" name="malin-1-peak" data-peak="100" aria-label="Malin 1 · núcleo y estructura exterior, peak 100">
  <input id="malin-1-peak-500" type="radio" name="malin-1-peak" data-peak="500" aria-label="Malin 1 · núcleo y estructura exterior, peak 500">
  <input id="malin-1-peak-1000" type="radio" name="malin-1-peak" data-peak="1000" aria-label="Malin 1 · núcleo y estructura exterior, peak 1000">
  <div class="astro-peaks">
    <label for="malin-1-peak-5" data-peak="5">Peak 5</label>
    <label for="malin-1-peak-10" data-peak="10">Peak 10</label>
    <label for="malin-1-peak-20" data-peak="20">Peak 20</label>
    <label for="malin-1-peak-30" data-peak="30">Peak 30</label>
    <label for="malin-1-peak-50" data-peak="50">Peak 50</label>
    <label for="malin-1-peak-100" data-peak="100">Peak 100</label>
    <label for="malin-1-peak-500" data-peak="500">Peak 500</label>
    <label for="malin-1-peak-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-recon">
    <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/Malin1_crop/z.png" alt="Observación de Malin 1 · núcleo y estructura exterior" loading="lazy"></figure>
    <div class="astro-models astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
    <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
    <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/Malin1_crop/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Núcleo de Malin 1 · 339 × 339 px</h5>
      <input id="malin-1-peak-zoom-1-5" type="radio" name="malin-1-peak-zoom-1" data-peak="5" aria-label="Núcleo de Malin 1 · 339 × 339 px, peak 5">
      <input id="malin-1-peak-zoom-1-10" type="radio" name="malin-1-peak-zoom-1" data-peak="10" aria-label="Núcleo de Malin 1 · 339 × 339 px, peak 10">
      <input id="malin-1-peak-zoom-1-20" type="radio" name="malin-1-peak-zoom-1" data-peak="20" aria-label="Núcleo de Malin 1 · 339 × 339 px, peak 20">
      <input id="malin-1-peak-zoom-1-30" type="radio" name="malin-1-peak-zoom-1" data-peak="30" aria-label="Núcleo de Malin 1 · 339 × 339 px, peak 30">
      <input id="malin-1-peak-zoom-1-50" type="radio" name="malin-1-peak-zoom-1" data-peak="50" aria-label="Núcleo de Malin 1 · 339 × 339 px, peak 50" checked>
      <input id="malin-1-peak-zoom-1-100" type="radio" name="malin-1-peak-zoom-1" data-peak="100" aria-label="Núcleo de Malin 1 · 339 × 339 px, peak 100">
      <input id="malin-1-peak-zoom-1-500" type="radio" name="malin-1-peak-zoom-1" data-peak="500" aria-label="Núcleo de Malin 1 · 339 × 339 px, peak 500">
      <input id="malin-1-peak-zoom-1-1000" type="radio" name="malin-1-peak-zoom-1" data-peak="1000" aria-label="Núcleo de Malin 1 · 339 × 339 px, peak 1000">
      <div class="astro-peaks">
        <label for="malin-1-peak-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="malin-1-peak-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="malin-1-peak-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="malin-1-peak-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="malin-1-peak-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="malin-1-peak-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="malin-1-peak-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="malin-1-peak-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-recon">
        <figure><figcaption>Observación z</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/z.png" alt="Núcleo de Malin 1: observación ampliada" loading="lazy"></figure>
      <div class="astro-models astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_10/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_10/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_20/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_20/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_30/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_30/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_50/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_50/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_100/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_100/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_500/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_500/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-models astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_1000/x_pp.png" alt="Reconstrucción del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/x_pl2.png" alt="Reconstrucción del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_1000/x_anscombe.png" alt="Reconstrucción del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
      <div class="astro-residuals astro-peak-5">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 5" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 5" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-10">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_10/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 10" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_10/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 10" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-20">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_20/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 20" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_20/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 20" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-30">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_30/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 30" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_30/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 30" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-50">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_50/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 50" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_50/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 50" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-100">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_100/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 100" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_100/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 100" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-500">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_500/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 500" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_500/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 500" loading="lazy"></figure>
      </div>
      <div class="astro-residuals astro-peak-1000">
        <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_1000/z_minus_x_pp.png" alt="Residuo del zoom de P-P 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_5/z_minus_x_pl2.png" alt="Residuo del zoom de P-L2 100k, peak 1000" loading="lazy"></figure>
        <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_v2/zooms/Malin1_crop/nucleo/peak_1000/z_minus_x_anscombe.png" alt="Residuo del zoom de TDV + Anscombe, peak 1000" loading="lazy"></figure>
      </div>
      </details>
    </div>
  </details>
</section>



## 4. Poisson sintético sobre imágenes limpias

Dentro de los .fits analizados, habían imágenes con una limpieza previa aparente. Por tanto, como ejercicio práctico, se añadio ruido poisson para observar la debida reconstrucción a nivel de métricas como psnr o ssim.


<style>
.astro-synthetic .astro-reference { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .5rem; width: calc(66.6667% - .1667rem); margin: 0 auto .75rem; }
.astro-synthetic .astro-z { display: none; }
.astro-synthetic .astro-residuals { margin-left: 0; }
.astro-synthetic figcaption small { display: block; }
</style>

### 4.1 Nebulosidad

#### M42 · núcleo brillante

<section class="astro-sweep astro-synthetic" aria-label="M42 · núcleo brillante">
  <input id="synthetic-m42-nucleo-5" name="synthetic-m42-nucleo" type="radio" data-peak="5" aria-label="M42 · núcleo brillante, peak 5">
  <input id="synthetic-m42-nucleo-10" name="synthetic-m42-nucleo" type="radio" data-peak="10" aria-label="M42 · núcleo brillante, peak 10">
  <input id="synthetic-m42-nucleo-20" name="synthetic-m42-nucleo" type="radio" data-peak="20" aria-label="M42 · núcleo brillante, peak 20">
  <input id="synthetic-m42-nucleo-30" name="synthetic-m42-nucleo" type="radio" data-peak="30" aria-label="M42 · núcleo brillante, peak 30">
  <input id="synthetic-m42-nucleo-50" name="synthetic-m42-nucleo" type="radio" data-peak="50" aria-label="M42 · núcleo brillante, peak 50" checked>
  <input id="synthetic-m42-nucleo-100" name="synthetic-m42-nucleo" type="radio" data-peak="100" aria-label="M42 · núcleo brillante, peak 100">
  <input id="synthetic-m42-nucleo-500" name="synthetic-m42-nucleo" type="radio" data-peak="500" aria-label="M42 · núcleo brillante, peak 500">
  <input id="synthetic-m42-nucleo-1000" name="synthetic-m42-nucleo" type="radio" data-peak="1000" aria-label="M42 · núcleo brillante, peak 1000">
  <div class="astro-peaks">
    <label for="synthetic-m42-nucleo-5" data-peak="5">Peak 5</label>
    <label for="synthetic-m42-nucleo-10" data-peak="10">Peak 10</label>
    <label for="synthetic-m42-nucleo-20" data-peak="20">Peak 20</label>
    <label for="synthetic-m42-nucleo-30" data-peak="30">Peak 30</label>
    <label for="synthetic-m42-nucleo-50" data-peak="50">Peak 50</label>
    <label for="synthetic-m42-nucleo-100" data-peak="100">Peak 100</label>
    <label for="synthetic-m42-nucleo-500" data-peak="500">Peak 500</label>
    <label for="synthetic-m42-nucleo-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-reference">
    <figure><figcaption>Referencia y<br><small>Base de PSNR y SSIM</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/y.png" alt="Referencia y de M42 · núcleo brillante" loading="lazy"></figure>
    <figure class="astro-z astro-peak-5"><figcaption>Observación ruidosa z<br><small>PSNR 13,67 dB · SSIM 0,0859</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_5/z.png" alt="Observación z, peak 5" loading="lazy"></figure>
    <figure class="astro-z astro-peak-10"><figcaption>Observación ruidosa z<br><small>PSNR 16,66 dB · SSIM 0,1461</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_10/z.png" alt="Observación z, peak 10" loading="lazy"></figure>
    <figure class="astro-z astro-peak-20"><figcaption>Observación ruidosa z<br><small>PSNR 19,69 dB · SSIM 0,2360</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/z.png" alt="Observación z, peak 20" loading="lazy"></figure>
    <figure class="astro-z astro-peak-30"><figcaption>Observación ruidosa z<br><small>PSNR 21,43 dB · SSIM 0,3023</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_30/z.png" alt="Observación z, peak 30" loading="lazy"></figure>
    <figure class="astro-z astro-peak-50"><figcaption>Observación ruidosa z<br><small>PSNR 23,66 dB · SSIM 0,3975</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_50/z.png" alt="Observación z, peak 50" loading="lazy"></figure>
    <figure class="astro-z astro-peak-100"><figcaption>Observación ruidosa z<br><small>PSNR 26,69 dB · SSIM 0,5374</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_100/z.png" alt="Observación z, peak 100" loading="lazy"></figure>
    <figure class="astro-z astro-peak-500"><figcaption>Observación ruidosa z<br><small>PSNR 33,67 dB · SSIM 0,8134</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_500/z.png" alt="Observación z, peak 500" loading="lazy"></figure>
    <figure class="astro-z astro-peak-1000"><figcaption>Observación ruidosa z<br><small>PSNR 36,68 dB · SSIM 0,8880</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_1000/z.png" alt="Observación z, peak 1000" loading="lazy"></figure>
  </div>
  <div class="astro-synthetic-models">
    <div class="astro-models astro-peak-5">
      <figure><figcaption>P-P 100k<br><small>PSNR 33,47 dB · SSIM 0,8710</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 33,48 dB · SSIM 0,8681</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 33,25 dB · SSIM 0,8669</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
      <figure><figcaption>P-P 100k<br><small>PSNR 34,87 dB · SSIM 0,8862</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 34,96 dB · SSIM 0,8875</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_10/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 34,96 dB · SSIM 0,8856</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
      <figure><figcaption>P-P 100k<br><small>PSNR 36,08 dB · SSIM 0,8974</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 36,08 dB · SSIM 0,8974</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 36,24 dB · SSIM 0,8975</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
      <figure><figcaption>P-P 100k<br><small>PSNR 36,72 dB · SSIM 0,9032</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 36,69 dB · SSIM 0,9023</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_30/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 36,93 dB · SSIM 0,9028</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
      <figure><figcaption>P-P 100k<br><small>PSNR 37,36 dB · SSIM 0,9092</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 37,25 dB · SSIM 0,9074</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_50/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 37,66 dB · SSIM 0,9089</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
      <figure><figcaption>P-P 100k<br><small>PSNR 38,21 dB · SSIM 0,9180</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 37,90 dB · SSIM 0,9127</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_100/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 38,66 dB · SSIM 0,9182</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
      <figure><figcaption>P-P 100k<br><small>PSNR 40,61 dB · SSIM 0,9475</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 38,48 dB · SSIM 0,9173</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_500/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 40,64 dB · SSIM 0,9404</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
      <figure><figcaption>P-P 100k<br><small>PSNR 41,83 dB · SSIM 0,9602</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 38,46 dB · SSIM 0,9164</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_1000/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 41,63 dB · SSIM 0,9512</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_10/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_30/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_50/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_100/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_500/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_1000/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details>
    <summary>Ver residuos y − x</summary>
    <div class="astro-residuals astro-peak-5">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_5/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_5/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_5/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_10/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_10/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_10/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_20/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_30/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_30/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_30/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_50/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_50/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_50/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_100/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_100/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_100/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_500/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_500/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_500/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_1000/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_1000/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop/peak_1000/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Brazos inferiores a la izquierda · 335 × 335 px</h5>
      <input id="synthetic-m42-nucleo-zoom-1-5" type="radio" name="synthetic-m42-nucleo-zoom-1" data-peak="5" aria-label="Brazos inferiores a la izquierda · 335 × 335 px, peak 5">
      <input id="synthetic-m42-nucleo-zoom-1-10" type="radio" name="synthetic-m42-nucleo-zoom-1" data-peak="10" aria-label="Brazos inferiores a la izquierda · 335 × 335 px, peak 10">
      <input id="synthetic-m42-nucleo-zoom-1-20" type="radio" name="synthetic-m42-nucleo-zoom-1" data-peak="20" aria-label="Brazos inferiores a la izquierda · 335 × 335 px, peak 20">
      <input id="synthetic-m42-nucleo-zoom-1-30" type="radio" name="synthetic-m42-nucleo-zoom-1" data-peak="30" aria-label="Brazos inferiores a la izquierda · 335 × 335 px, peak 30">
      <input id="synthetic-m42-nucleo-zoom-1-50" type="radio" name="synthetic-m42-nucleo-zoom-1" data-peak="50" aria-label="Brazos inferiores a la izquierda · 335 × 335 px, peak 50" checked>
      <input id="synthetic-m42-nucleo-zoom-1-100" type="radio" name="synthetic-m42-nucleo-zoom-1" data-peak="100" aria-label="Brazos inferiores a la izquierda · 335 × 335 px, peak 100">
      <input id="synthetic-m42-nucleo-zoom-1-500" type="radio" name="synthetic-m42-nucleo-zoom-1" data-peak="500" aria-label="Brazos inferiores a la izquierda · 335 × 335 px, peak 500">
      <input id="synthetic-m42-nucleo-zoom-1-1000" type="radio" name="synthetic-m42-nucleo-zoom-1" data-peak="1000" aria-label="Brazos inferiores a la izquierda · 335 × 335 px, peak 1000">
      <div class="astro-peaks">
        <label for="synthetic-m42-nucleo-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="synthetic-m42-nucleo-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="synthetic-m42-nucleo-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="synthetic-m42-nucleo-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="synthetic-m42-nucleo-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="synthetic-m42-nucleo-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="synthetic-m42-nucleo-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="synthetic-m42-nucleo-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-reference">
        <figure><figcaption>Referencia y</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/y.png" alt="Brazos inferiores a la izquierda: referencia ampliada" loading="lazy"></figure>
        <figure class="astro-z astro-peak-5"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_5/z.png" alt="Brazos inferiores a la izquierda: observación ampliada, peak 5" loading="lazy"></figure>
        <figure class="astro-z astro-peak-10"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_10/z.png" alt="Brazos inferiores a la izquierda: observación ampliada, peak 10" loading="lazy"></figure>
        <figure class="astro-z astro-peak-20"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_20/z.png" alt="Brazos inferiores a la izquierda: observación ampliada, peak 20" loading="lazy"></figure>
        <figure class="astro-z astro-peak-30"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_30/z.png" alt="Brazos inferiores a la izquierda: observación ampliada, peak 30" loading="lazy"></figure>
        <figure class="astro-z astro-peak-50"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_50/z.png" alt="Brazos inferiores a la izquierda: observación ampliada, peak 50" loading="lazy"></figure>
        <figure class="astro-z astro-peak-100"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_100/z.png" alt="Brazos inferiores a la izquierda: observación ampliada, peak 100" loading="lazy"></figure>
        <figure class="astro-z astro-peak-500"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_500/z.png" alt="Brazos inferiores a la izquierda: observación ampliada, peak 500" loading="lazy"></figure>
        <figure class="astro-z astro-peak-1000"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_1000/z.png" alt="Brazos inferiores a la izquierda: observación ampliada, peak 1000" loading="lazy"></figure>
      </div>
      <div class="astro-synthetic-models">
        <div class="astro-models astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_5/x_pp.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_5/x_pl2.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_5/x_anscombe.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_10/x_pp.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_10/x_pl2.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_10/x_anscombe.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_20/x_pp.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_20/x_pl2.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_20/x_anscombe.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_30/x_pp.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_30/x_pl2.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_30/x_anscombe.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_50/x_pp.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_50/x_pl2.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_50/x_anscombe.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_100/x_pp.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_100/x_pl2.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_100/x_anscombe.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_500/x_pp.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_500/x_pl2.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_500/x_anscombe.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_1000/x_pp.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_1000/x_pl2.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_1000/x_anscombe.png" alt="Brazos inferiores a la izquierda: reconstrucción ampliada de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
        <div class="astro-residuals astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_5/z_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_5/z_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_5/z_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_10/z_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_10/z_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_10/z_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_20/z_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_20/z_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_20/z_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_30/z_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_30/z_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_30/z_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_50/z_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_50/z_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_50/z_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_100/z_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_100/z_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_100/z_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_500/z_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_500/z_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_500/z_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_1000/z_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_1000/z_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_1000/z_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </details>
      <details>
        <summary>Ver residuos del zoom y − x</summary>
        <div class="astro-residuals astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_5/y_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_5/y_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_5/y_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo y menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_10/y_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_10/y_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_10/y_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo y menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_20/y_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_20/y_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_20/y_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo y menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_30/y_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_30/y_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_30/y_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo y menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_50/y_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_50/y_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_50/y_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo y menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_100/y_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_100/y_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_100/y_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo y menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_500/y_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_500/y_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_500/y_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo y menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_1000/y_minus_x_pp.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_1000/y_minus_x_pl2.png" alt="Brazos inferiores a la izquierda: residuo y menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_inferiores_izquierda/peak_1000/y_minus_x_anscombe.png" alt="Brazos inferiores a la izquierda: residuo y menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </details>
    </div>
    <div class="astro-zoom astro-sweep">
      <h5>Brazos oscuros a la derecha · 335 × 335 px</h5>
      <input id="synthetic-m42-nucleo-zoom-2-5" type="radio" name="synthetic-m42-nucleo-zoom-2" data-peak="5" aria-label="Brazos oscuros a la derecha · 335 × 335 px, peak 5">
      <input id="synthetic-m42-nucleo-zoom-2-10" type="radio" name="synthetic-m42-nucleo-zoom-2" data-peak="10" aria-label="Brazos oscuros a la derecha · 335 × 335 px, peak 10">
      <input id="synthetic-m42-nucleo-zoom-2-20" type="radio" name="synthetic-m42-nucleo-zoom-2" data-peak="20" aria-label="Brazos oscuros a la derecha · 335 × 335 px, peak 20">
      <input id="synthetic-m42-nucleo-zoom-2-30" type="radio" name="synthetic-m42-nucleo-zoom-2" data-peak="30" aria-label="Brazos oscuros a la derecha · 335 × 335 px, peak 30">
      <input id="synthetic-m42-nucleo-zoom-2-50" type="radio" name="synthetic-m42-nucleo-zoom-2" data-peak="50" aria-label="Brazos oscuros a la derecha · 335 × 335 px, peak 50" checked>
      <input id="synthetic-m42-nucleo-zoom-2-100" type="radio" name="synthetic-m42-nucleo-zoom-2" data-peak="100" aria-label="Brazos oscuros a la derecha · 335 × 335 px, peak 100">
      <input id="synthetic-m42-nucleo-zoom-2-500" type="radio" name="synthetic-m42-nucleo-zoom-2" data-peak="500" aria-label="Brazos oscuros a la derecha · 335 × 335 px, peak 500">
      <input id="synthetic-m42-nucleo-zoom-2-1000" type="radio" name="synthetic-m42-nucleo-zoom-2" data-peak="1000" aria-label="Brazos oscuros a la derecha · 335 × 335 px, peak 1000">
      <div class="astro-peaks">
        <label for="synthetic-m42-nucleo-zoom-2-5" data-peak="5">Peak 5</label>
        <label for="synthetic-m42-nucleo-zoom-2-10" data-peak="10">Peak 10</label>
        <label for="synthetic-m42-nucleo-zoom-2-20" data-peak="20">Peak 20</label>
        <label for="synthetic-m42-nucleo-zoom-2-30" data-peak="30">Peak 30</label>
        <label for="synthetic-m42-nucleo-zoom-2-50" data-peak="50">Peak 50</label>
        <label for="synthetic-m42-nucleo-zoom-2-100" data-peak="100">Peak 100</label>
        <label for="synthetic-m42-nucleo-zoom-2-500" data-peak="500">Peak 500</label>
        <label for="synthetic-m42-nucleo-zoom-2-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-reference">
        <figure><figcaption>Referencia y</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/y.png" alt="Brazos oscuros a la derecha: referencia ampliada" loading="lazy"></figure>
        <figure class="astro-z astro-peak-5"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_5/z.png" alt="Brazos oscuros a la derecha: observación ampliada, peak 5" loading="lazy"></figure>
        <figure class="astro-z astro-peak-10"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_10/z.png" alt="Brazos oscuros a la derecha: observación ampliada, peak 10" loading="lazy"></figure>
        <figure class="astro-z astro-peak-20"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_20/z.png" alt="Brazos oscuros a la derecha: observación ampliada, peak 20" loading="lazy"></figure>
        <figure class="astro-z astro-peak-30"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_30/z.png" alt="Brazos oscuros a la derecha: observación ampliada, peak 30" loading="lazy"></figure>
        <figure class="astro-z astro-peak-50"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_50/z.png" alt="Brazos oscuros a la derecha: observación ampliada, peak 50" loading="lazy"></figure>
        <figure class="astro-z astro-peak-100"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_100/z.png" alt="Brazos oscuros a la derecha: observación ampliada, peak 100" loading="lazy"></figure>
        <figure class="astro-z astro-peak-500"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_500/z.png" alt="Brazos oscuros a la derecha: observación ampliada, peak 500" loading="lazy"></figure>
        <figure class="astro-z astro-peak-1000"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_1000/z.png" alt="Brazos oscuros a la derecha: observación ampliada, peak 1000" loading="lazy"></figure>
      </div>
      <div class="astro-synthetic-models">
        <div class="astro-models astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_5/x_pp.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_5/x_pl2.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_5/x_anscombe.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_10/x_pp.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_10/x_pl2.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_10/x_anscombe.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_20/x_pp.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_20/x_pl2.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_20/x_anscombe.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_30/x_pp.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_30/x_pl2.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_30/x_anscombe.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_50/x_pp.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_50/x_pl2.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_50/x_anscombe.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_100/x_pp.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_100/x_pl2.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_100/x_anscombe.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_500/x_pp.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_500/x_pl2.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_500/x_anscombe.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_1000/x_pp.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_1000/x_pl2.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_1000/x_anscombe.png" alt="Brazos oscuros a la derecha: reconstrucción ampliada de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
        <div class="astro-residuals astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_5/z_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_5/z_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_5/z_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_10/z_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_10/z_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_10/z_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_20/z_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_20/z_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_20/z_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_30/z_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_30/z_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_30/z_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_50/z_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_50/z_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_50/z_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_100/z_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_100/z_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_100/z_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_500/z_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_500/z_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_500/z_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_1000/z_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_1000/z_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_1000/z_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </details>
      <details>
        <summary>Ver residuos del zoom y − x</summary>
        <div class="astro-residuals astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_5/y_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_5/y_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_5/y_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo y menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_10/y_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_10/y_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_10/y_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo y menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_20/y_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_20/y_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_20/y_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo y menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_30/y_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_30/y_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_30/y_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo y menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_50/y_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_50/y_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_50/y_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo y menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_100/y_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_100/y_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_100/y_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo y menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_500/y_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_500/y_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_500/y_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo y menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_1000/y_minus_x_pp.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_1000/y_minus_x_pl2.png" alt="Brazos oscuros a la derecha: residuo y menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop/brazos_oscuros_derecha/peak_1000/y_minus_x_anscombe.png" alt="Brazos oscuros a la derecha: residuo y menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </details>
    </div>
  </details>
</section>

#### M42 · estrellas y nebulosidad tenue

<section class="astro-sweep astro-synthetic" aria-label="M42 · estrellas y nebulosidad tenue">
  <input id="synthetic-m42-difusa-5" name="synthetic-m42-difusa" type="radio" data-peak="5" aria-label="M42 · estrellas y nebulosidad tenue, peak 5">
  <input id="synthetic-m42-difusa-10" name="synthetic-m42-difusa" type="radio" data-peak="10" aria-label="M42 · estrellas y nebulosidad tenue, peak 10">
  <input id="synthetic-m42-difusa-20" name="synthetic-m42-difusa" type="radio" data-peak="20" aria-label="M42 · estrellas y nebulosidad tenue, peak 20">
  <input id="synthetic-m42-difusa-30" name="synthetic-m42-difusa" type="radio" data-peak="30" aria-label="M42 · estrellas y nebulosidad tenue, peak 30">
  <input id="synthetic-m42-difusa-50" name="synthetic-m42-difusa" type="radio" data-peak="50" aria-label="M42 · estrellas y nebulosidad tenue, peak 50" checked>
  <input id="synthetic-m42-difusa-100" name="synthetic-m42-difusa" type="radio" data-peak="100" aria-label="M42 · estrellas y nebulosidad tenue, peak 100">
  <input id="synthetic-m42-difusa-500" name="synthetic-m42-difusa" type="radio" data-peak="500" aria-label="M42 · estrellas y nebulosidad tenue, peak 500">
  <input id="synthetic-m42-difusa-1000" name="synthetic-m42-difusa" type="radio" data-peak="1000" aria-label="M42 · estrellas y nebulosidad tenue, peak 1000">
  <div class="astro-peaks">
    <label for="synthetic-m42-difusa-5" data-peak="5">Peak 5</label>
    <label for="synthetic-m42-difusa-10" data-peak="10">Peak 10</label>
    <label for="synthetic-m42-difusa-20" data-peak="20">Peak 20</label>
    <label for="synthetic-m42-difusa-30" data-peak="30">Peak 30</label>
    <label for="synthetic-m42-difusa-50" data-peak="50">Peak 50</label>
    <label for="synthetic-m42-difusa-100" data-peak="100">Peak 100</label>
    <label for="synthetic-m42-difusa-500" data-peak="500">Peak 500</label>
    <label for="synthetic-m42-difusa-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-reference">
    <figure><figcaption>Referencia y<br><small>Base de PSNR y SSIM</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/y.png" alt="Referencia y de M42 · estrellas y nebulosidad tenue" loading="lazy"></figure>
    <figure class="astro-z astro-peak-5"><figcaption>Observación ruidosa z<br><small>PSNR 17,24 dB · SSIM 0,1126</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_5/z.png" alt="Observación z, peak 5" loading="lazy"></figure>
    <figure class="astro-z astro-peak-10"><figcaption>Observación ruidosa z<br><small>PSNR 20,24 dB · SSIM 0,1916</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_10/z.png" alt="Observación z, peak 10" loading="lazy"></figure>
    <figure class="astro-z astro-peak-20"><figcaption>Observación ruidosa z<br><small>PSNR 23,21 dB · SSIM 0,3054</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_20/z.png" alt="Observación z, peak 20" loading="lazy"></figure>
    <figure class="astro-z astro-peak-30"><figcaption>Observación ruidosa z<br><small>PSNR 24,99 dB · SSIM 0,3872</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_30/z.png" alt="Observación z, peak 30" loading="lazy"></figure>
    <figure class="astro-z astro-peak-50"><figcaption>Observación ruidosa z<br><small>PSNR 27,23 dB · SSIM 0,4996</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_50/z.png" alt="Observación z, peak 50" loading="lazy"></figure>
    <figure class="astro-z astro-peak-100"><figcaption>Observación ruidosa z<br><small>PSNR 30,21 dB · SSIM 0,6502</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_100/z.png" alt="Observación z, peak 100" loading="lazy"></figure>
    <figure class="astro-z astro-peak-500"><figcaption>Observación ruidosa z<br><small>PSNR 37,22 dB · SSIM 0,8928</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_500/z.png" alt="Observación z, peak 500" loading="lazy"></figure>
    <figure class="astro-z astro-peak-1000"><figcaption>Observación ruidosa z<br><small>PSNR 40,23 dB · SSIM 0,9421</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_1000/z.png" alt="Observación z, peak 1000" loading="lazy"></figure>
  </div>
  <div class="astro-synthetic-models">
    <div class="astro-models astro-peak-5">
      <figure><figcaption>P-P 100k<br><small>PSNR 33,66 dB · SSIM 0,8647</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 33,78 dB · SSIM 0,8667</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 33,47 dB · SSIM 0,8609</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
      <figure><figcaption>P-P 100k<br><small>PSNR 34,80 dB · SSIM 0,8760</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 34,87 dB · SSIM 0,8758</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_10/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 34,96 dB · SSIM 0,8753</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
      <figure><figcaption>P-P 100k<br><small>PSNR 35,71 dB · SSIM 0,8840</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 35,70 dB · SSIM 0,8827</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_20/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 36,10 dB · SSIM 0,8834</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
      <figure><figcaption>P-P 100k<br><small>PSNR 36,21 dB · SSIM 0,8888</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 36,10 dB · SSIM 0,8857</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_30/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 36,73 dB · SSIM 0,8871</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
      <figure><figcaption>P-P 100k<br><small>PSNR 36,73 dB · SSIM 0,8948</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 36,45 dB · SSIM 0,8882</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_50/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 37,39 dB · SSIM 0,8912</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
      <figure><figcaption>P-P 100k<br><small>PSNR 37,39 dB · SSIM 0,9046</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 36,83 dB · SSIM 0,8908</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_100/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 38,18 dB · SSIM 0,9000</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
      <figure><figcaption>P-P 100k<br><small>PSNR 39,77 dB · SSIM 0,9452</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 37,11 dB · SSIM 0,8919</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_500/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 39,84 dB · SSIM 0,9249</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
      <figure><figcaption>P-P 100k<br><small>PSNR 41,10 dB · SSIM 0,9625</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 37,18 dB · SSIM 0,8916</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_1000/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 40,88 dB · SSIM 0,9393</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_10/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_20/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_30/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_50/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_100/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_500/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_1000/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details>
    <summary>Ver residuos y − x</summary>
    <div class="astro-residuals astro-peak-5">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_5/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_5/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_5/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_10/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_10/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_10/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_20/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_20/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_20/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_30/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_30/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_30/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_50/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_50/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_50/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_100/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_100/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_100/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_500/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_500/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_500/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_1000/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_1000/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M42_clean_crop_02/peak_1000/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Centro del campo estelar · 196 × 195 px</h5>
      <input id="synthetic-m42-difusa-zoom-1-5" type="radio" name="synthetic-m42-difusa-zoom-1" data-peak="5" aria-label="Centro del campo estelar · 196 × 195 px, peak 5">
      <input id="synthetic-m42-difusa-zoom-1-10" type="radio" name="synthetic-m42-difusa-zoom-1" data-peak="10" aria-label="Centro del campo estelar · 196 × 195 px, peak 10">
      <input id="synthetic-m42-difusa-zoom-1-20" type="radio" name="synthetic-m42-difusa-zoom-1" data-peak="20" aria-label="Centro del campo estelar · 196 × 195 px, peak 20">
      <input id="synthetic-m42-difusa-zoom-1-30" type="radio" name="synthetic-m42-difusa-zoom-1" data-peak="30" aria-label="Centro del campo estelar · 196 × 195 px, peak 30">
      <input id="synthetic-m42-difusa-zoom-1-50" type="radio" name="synthetic-m42-difusa-zoom-1" data-peak="50" aria-label="Centro del campo estelar · 196 × 195 px, peak 50" checked>
      <input id="synthetic-m42-difusa-zoom-1-100" type="radio" name="synthetic-m42-difusa-zoom-1" data-peak="100" aria-label="Centro del campo estelar · 196 × 195 px, peak 100">
      <input id="synthetic-m42-difusa-zoom-1-500" type="radio" name="synthetic-m42-difusa-zoom-1" data-peak="500" aria-label="Centro del campo estelar · 196 × 195 px, peak 500">
      <input id="synthetic-m42-difusa-zoom-1-1000" type="radio" name="synthetic-m42-difusa-zoom-1" data-peak="1000" aria-label="Centro del campo estelar · 196 × 195 px, peak 1000">
      <div class="astro-peaks">
        <label for="synthetic-m42-difusa-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="synthetic-m42-difusa-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="synthetic-m42-difusa-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="synthetic-m42-difusa-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="synthetic-m42-difusa-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="synthetic-m42-difusa-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="synthetic-m42-difusa-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="synthetic-m42-difusa-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-reference">
        <figure><figcaption>Referencia y</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/y.png" alt="Centro del campo estelar: referencia ampliada" loading="lazy"></figure>
        <figure class="astro-z astro-peak-5"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_5/z.png" alt="Centro del campo estelar: observación ampliada, peak 5" loading="lazy"></figure>
        <figure class="astro-z astro-peak-10"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_10/z.png" alt="Centro del campo estelar: observación ampliada, peak 10" loading="lazy"></figure>
        <figure class="astro-z astro-peak-20"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_20/z.png" alt="Centro del campo estelar: observación ampliada, peak 20" loading="lazy"></figure>
        <figure class="astro-z astro-peak-30"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_30/z.png" alt="Centro del campo estelar: observación ampliada, peak 30" loading="lazy"></figure>
        <figure class="astro-z astro-peak-50"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_50/z.png" alt="Centro del campo estelar: observación ampliada, peak 50" loading="lazy"></figure>
        <figure class="astro-z astro-peak-100"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_100/z.png" alt="Centro del campo estelar: observación ampliada, peak 100" loading="lazy"></figure>
        <figure class="astro-z astro-peak-500"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_500/z.png" alt="Centro del campo estelar: observación ampliada, peak 500" loading="lazy"></figure>
        <figure class="astro-z astro-peak-1000"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_1000/z.png" alt="Centro del campo estelar: observación ampliada, peak 1000" loading="lazy"></figure>
      </div>
      <div class="astro-synthetic-models">
        <div class="astro-models astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_5/x_pp.png" alt="Centro del campo estelar: reconstrucción ampliada de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_5/x_pl2.png" alt="Centro del campo estelar: reconstrucción ampliada de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_5/x_anscombe.png" alt="Centro del campo estelar: reconstrucción ampliada de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_10/x_pp.png" alt="Centro del campo estelar: reconstrucción ampliada de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_10/x_pl2.png" alt="Centro del campo estelar: reconstrucción ampliada de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_10/x_anscombe.png" alt="Centro del campo estelar: reconstrucción ampliada de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_20/x_pp.png" alt="Centro del campo estelar: reconstrucción ampliada de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_20/x_pl2.png" alt="Centro del campo estelar: reconstrucción ampliada de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_20/x_anscombe.png" alt="Centro del campo estelar: reconstrucción ampliada de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_30/x_pp.png" alt="Centro del campo estelar: reconstrucción ampliada de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_30/x_pl2.png" alt="Centro del campo estelar: reconstrucción ampliada de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_30/x_anscombe.png" alt="Centro del campo estelar: reconstrucción ampliada de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_50/x_pp.png" alt="Centro del campo estelar: reconstrucción ampliada de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_50/x_pl2.png" alt="Centro del campo estelar: reconstrucción ampliada de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_50/x_anscombe.png" alt="Centro del campo estelar: reconstrucción ampliada de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_100/x_pp.png" alt="Centro del campo estelar: reconstrucción ampliada de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_100/x_pl2.png" alt="Centro del campo estelar: reconstrucción ampliada de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_100/x_anscombe.png" alt="Centro del campo estelar: reconstrucción ampliada de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_500/x_pp.png" alt="Centro del campo estelar: reconstrucción ampliada de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_500/x_pl2.png" alt="Centro del campo estelar: reconstrucción ampliada de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_500/x_anscombe.png" alt="Centro del campo estelar: reconstrucción ampliada de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_1000/x_pp.png" alt="Centro del campo estelar: reconstrucción ampliada de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_1000/x_pl2.png" alt="Centro del campo estelar: reconstrucción ampliada de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_1000/x_anscombe.png" alt="Centro del campo estelar: reconstrucción ampliada de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
        <div class="astro-residuals astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_5/z_minus_x_pp.png" alt="Centro del campo estelar: residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_5/z_minus_x_pl2.png" alt="Centro del campo estelar: residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_5/z_minus_x_anscombe.png" alt="Centro del campo estelar: residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_10/z_minus_x_pp.png" alt="Centro del campo estelar: residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_10/z_minus_x_pl2.png" alt="Centro del campo estelar: residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_10/z_minus_x_anscombe.png" alt="Centro del campo estelar: residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_20/z_minus_x_pp.png" alt="Centro del campo estelar: residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_20/z_minus_x_pl2.png" alt="Centro del campo estelar: residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_20/z_minus_x_anscombe.png" alt="Centro del campo estelar: residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_30/z_minus_x_pp.png" alt="Centro del campo estelar: residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_30/z_minus_x_pl2.png" alt="Centro del campo estelar: residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_30/z_minus_x_anscombe.png" alt="Centro del campo estelar: residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_50/z_minus_x_pp.png" alt="Centro del campo estelar: residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_50/z_minus_x_pl2.png" alt="Centro del campo estelar: residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_50/z_minus_x_anscombe.png" alt="Centro del campo estelar: residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_100/z_minus_x_pp.png" alt="Centro del campo estelar: residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_100/z_minus_x_pl2.png" alt="Centro del campo estelar: residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_100/z_minus_x_anscombe.png" alt="Centro del campo estelar: residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_500/z_minus_x_pp.png" alt="Centro del campo estelar: residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_500/z_minus_x_pl2.png" alt="Centro del campo estelar: residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_500/z_minus_x_anscombe.png" alt="Centro del campo estelar: residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_1000/z_minus_x_pp.png" alt="Centro del campo estelar: residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_1000/z_minus_x_pl2.png" alt="Centro del campo estelar: residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_1000/z_minus_x_anscombe.png" alt="Centro del campo estelar: residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </details>
      <details>
        <summary>Ver residuos del zoom y − x</summary>
        <div class="astro-residuals astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_5/y_minus_x_pp.png" alt="Centro del campo estelar: residuo y menos x de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_5/y_minus_x_pl2.png" alt="Centro del campo estelar: residuo y menos x de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_5/y_minus_x_anscombe.png" alt="Centro del campo estelar: residuo y menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_10/y_minus_x_pp.png" alt="Centro del campo estelar: residuo y menos x de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_10/y_minus_x_pl2.png" alt="Centro del campo estelar: residuo y menos x de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_10/y_minus_x_anscombe.png" alt="Centro del campo estelar: residuo y menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_20/y_minus_x_pp.png" alt="Centro del campo estelar: residuo y menos x de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_20/y_minus_x_pl2.png" alt="Centro del campo estelar: residuo y menos x de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_20/y_minus_x_anscombe.png" alt="Centro del campo estelar: residuo y menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_30/y_minus_x_pp.png" alt="Centro del campo estelar: residuo y menos x de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_30/y_minus_x_pl2.png" alt="Centro del campo estelar: residuo y menos x de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_30/y_minus_x_anscombe.png" alt="Centro del campo estelar: residuo y menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_50/y_minus_x_pp.png" alt="Centro del campo estelar: residuo y menos x de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_50/y_minus_x_pl2.png" alt="Centro del campo estelar: residuo y menos x de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_50/y_minus_x_anscombe.png" alt="Centro del campo estelar: residuo y menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_100/y_minus_x_pp.png" alt="Centro del campo estelar: residuo y menos x de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_100/y_minus_x_pl2.png" alt="Centro del campo estelar: residuo y menos x de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_100/y_minus_x_anscombe.png" alt="Centro del campo estelar: residuo y menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_500/y_minus_x_pp.png" alt="Centro del campo estelar: residuo y menos x de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_500/y_minus_x_pl2.png" alt="Centro del campo estelar: residuo y menos x de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_500/y_minus_x_anscombe.png" alt="Centro del campo estelar: residuo y menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_1000/y_minus_x_pp.png" alt="Centro del campo estelar: residuo y menos x de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_1000/y_minus_x_pl2.png" alt="Centro del campo estelar: residuo y menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M42_clean_crop_02/centro_estelar/peak_1000/y_minus_x_anscombe.png" alt="Centro del campo estelar: residuo y menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </details>
    </div>
  </details>
</section>

### 4.2 Galaxias

#### M51 · brazos espirales

<section class="astro-sweep astro-synthetic" aria-label="M51 · brazos espirales">
  <input id="synthetic-m51-5" name="synthetic-m51" type="radio" data-peak="5" aria-label="M51 · brazos espirales, peak 5">
  <input id="synthetic-m51-10" name="synthetic-m51" type="radio" data-peak="10" aria-label="M51 · brazos espirales, peak 10">
  <input id="synthetic-m51-20" name="synthetic-m51" type="radio" data-peak="20" aria-label="M51 · brazos espirales, peak 20">
  <input id="synthetic-m51-30" name="synthetic-m51" type="radio" data-peak="30" aria-label="M51 · brazos espirales, peak 30">
  <input id="synthetic-m51-50" name="synthetic-m51" type="radio" data-peak="50" aria-label="M51 · brazos espirales, peak 50" checked>
  <input id="synthetic-m51-100" name="synthetic-m51" type="radio" data-peak="100" aria-label="M51 · brazos espirales, peak 100">
  <input id="synthetic-m51-500" name="synthetic-m51" type="radio" data-peak="500" aria-label="M51 · brazos espirales, peak 500">
  <input id="synthetic-m51-1000" name="synthetic-m51" type="radio" data-peak="1000" aria-label="M51 · brazos espirales, peak 1000">
  <div class="astro-peaks">
    <label for="synthetic-m51-5" data-peak="5">Peak 5</label>
    <label for="synthetic-m51-10" data-peak="10">Peak 10</label>
    <label for="synthetic-m51-20" data-peak="20">Peak 20</label>
    <label for="synthetic-m51-30" data-peak="30">Peak 30</label>
    <label for="synthetic-m51-50" data-peak="50">Peak 50</label>
    <label for="synthetic-m51-100" data-peak="100">Peak 100</label>
    <label for="synthetic-m51-500" data-peak="500">Peak 500</label>
    <label for="synthetic-m51-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-reference">
    <figure><figcaption>Referencia y<br><small>Base de PSNR y SSIM</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/y.png" alt="Referencia y de M51 · brazos espirales" loading="lazy"></figure>
    <figure class="astro-z astro-peak-5"><figcaption>Observación ruidosa z<br><small>PSNR 14,84 dB · SSIM 0,1602</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_5/z.png" alt="Observación z, peak 5" loading="lazy"></figure>
    <figure class="astro-z astro-peak-10"><figcaption>Observación ruidosa z<br><small>PSNR 17,84 dB · SSIM 0,2363</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_10/z.png" alt="Observación z, peak 10" loading="lazy"></figure>
    <figure class="astro-z astro-peak-20"><figcaption>Observación ruidosa z<br><small>PSNR 20,86 dB · SSIM 0,3371</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_20/z.png" alt="Observación z, peak 20" loading="lazy"></figure>
    <figure class="astro-z astro-peak-30"><figcaption>Observación ruidosa z<br><small>PSNR 22,62 dB · SSIM 0,4031</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_30/z.png" alt="Observación z, peak 30" loading="lazy"></figure>
    <figure class="astro-z astro-peak-50"><figcaption>Observación ruidosa z<br><small>PSNR 24,84 dB · SSIM 0,4892</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_50/z.png" alt="Observación z, peak 50" loading="lazy"></figure>
    <figure class="astro-z astro-peak-100"><figcaption>Observación ruidosa z<br><small>PSNR 27,86 dB · SSIM 0,6055</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_100/z.png" alt="Observación z, peak 100" loading="lazy"></figure>
    <figure class="astro-z astro-peak-500"><figcaption>Observación ruidosa z<br><small>PSNR 34,84 dB · SSIM 0,8324</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_500/z.png" alt="Observación z, peak 500" loading="lazy"></figure>
    <figure class="astro-z astro-peak-1000"><figcaption>Observación ruidosa z<br><small>PSNR 37,85 dB · SSIM 0,8980</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_1000/z.png" alt="Observación z, peak 1000" loading="lazy"></figure>
  </div>
  <div class="astro-synthetic-models">
    <div class="astro-models astro-peak-5">
      <figure><figcaption>P-P 100k<br><small>PSNR 38,28 dB · SSIM 0,9298</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 38,95 dB · SSIM 0,9635</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 38,24 dB · SSIM 0,9549</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
      <figure><figcaption>P-P 100k<br><small>PSNR 39,48 dB · SSIM 0,9278</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 40,91 dB · SSIM 0,9735</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_10/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 40,59 dB · SSIM 0,9704</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
      <figure><figcaption>P-P 100k<br><small>PSNR 41,17 dB · SSIM 0,9514</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 42,66 dB · SSIM 0,9787</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_20/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 42,67 dB · SSIM 0,9781</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
      <figure><figcaption>P-P 100k<br><small>PSNR 42,40 dB · SSIM 0,9587</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 43,63 dB · SSIM 0,9810</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_30/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 43,75 dB · SSIM 0,9810</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
      <figure><figcaption>P-P 100k<br><small>PSNR 43,27 dB · SSIM 0,9527</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 44,81 dB · SSIM 0,9832</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_50/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 45,06 dB · SSIM 0,9841</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
      <figure><figcaption>P-P 100k<br><small>PSNR 44,15 dB · SSIM 0,9647</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 46,15 dB · SSIM 0,9852</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_100/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 46,66 dB · SSIM 0,9877</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
      <figure><figcaption>P-P 100k<br><small>PSNR 46,27 dB · SSIM 0,9802</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 48,30 dB · SSIM 0,9878</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_500/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 50,14 dB · SSIM 0,9937</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
      <figure><figcaption>P-P 100k<br><small>PSNR 47,08 dB · SSIM 0,9830</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 48,56 dB · SSIM 0,9881</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_1000/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 51,48 dB · SSIM 0,9951</small></figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_10/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_20/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_30/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_50/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_100/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_500/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_1000/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details>
    <summary>Ver residuos y − x</summary>
    <div class="astro-residuals astro-peak-5">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_5/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_5/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_5/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_10/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_10/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_10/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_20/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_20/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_20/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_30/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_30/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_30/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_50/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_50/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_50/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_100/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_100/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_100/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_500/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_500/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_500/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_1000/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_1000/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/M51_clean/peak_1000/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Zona de encuentro entre las galaxias · 689 × 689 px</h5>
      <input id="synthetic-m51-zoom-1-5" type="radio" name="synthetic-m51-zoom-1" data-peak="5" aria-label="Zona de encuentro entre las galaxias · 689 × 689 px, peak 5">
      <input id="synthetic-m51-zoom-1-10" type="radio" name="synthetic-m51-zoom-1" data-peak="10" aria-label="Zona de encuentro entre las galaxias · 689 × 689 px, peak 10">
      <input id="synthetic-m51-zoom-1-20" type="radio" name="synthetic-m51-zoom-1" data-peak="20" aria-label="Zona de encuentro entre las galaxias · 689 × 689 px, peak 20">
      <input id="synthetic-m51-zoom-1-30" type="radio" name="synthetic-m51-zoom-1" data-peak="30" aria-label="Zona de encuentro entre las galaxias · 689 × 689 px, peak 30">
      <input id="synthetic-m51-zoom-1-50" type="radio" name="synthetic-m51-zoom-1" data-peak="50" aria-label="Zona de encuentro entre las galaxias · 689 × 689 px, peak 50" checked>
      <input id="synthetic-m51-zoom-1-100" type="radio" name="synthetic-m51-zoom-1" data-peak="100" aria-label="Zona de encuentro entre las galaxias · 689 × 689 px, peak 100">
      <input id="synthetic-m51-zoom-1-500" type="radio" name="synthetic-m51-zoom-1" data-peak="500" aria-label="Zona de encuentro entre las galaxias · 689 × 689 px, peak 500">
      <input id="synthetic-m51-zoom-1-1000" type="radio" name="synthetic-m51-zoom-1" data-peak="1000" aria-label="Zona de encuentro entre las galaxias · 689 × 689 px, peak 1000">
      <div class="astro-peaks">
        <label for="synthetic-m51-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="synthetic-m51-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="synthetic-m51-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="synthetic-m51-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="synthetic-m51-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="synthetic-m51-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="synthetic-m51-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="synthetic-m51-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-reference">
        <figure><figcaption>Referencia y</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/y.png" alt="Zona de encuentro entre las galaxias: referencia ampliada" loading="lazy"></figure>
        <figure class="astro-z astro-peak-5"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_5/z.png" alt="Zona de encuentro entre las galaxias: observación ampliada, peak 5" loading="lazy"></figure>
        <figure class="astro-z astro-peak-10"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_10/z.png" alt="Zona de encuentro entre las galaxias: observación ampliada, peak 10" loading="lazy"></figure>
        <figure class="astro-z astro-peak-20"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_20/z.png" alt="Zona de encuentro entre las galaxias: observación ampliada, peak 20" loading="lazy"></figure>
        <figure class="astro-z astro-peak-30"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_30/z.png" alt="Zona de encuentro entre las galaxias: observación ampliada, peak 30" loading="lazy"></figure>
        <figure class="astro-z astro-peak-50"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_50/z.png" alt="Zona de encuentro entre las galaxias: observación ampliada, peak 50" loading="lazy"></figure>
        <figure class="astro-z astro-peak-100"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_100/z.png" alt="Zona de encuentro entre las galaxias: observación ampliada, peak 100" loading="lazy"></figure>
        <figure class="astro-z astro-peak-500"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_500/z.png" alt="Zona de encuentro entre las galaxias: observación ampliada, peak 500" loading="lazy"></figure>
        <figure class="astro-z astro-peak-1000"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_1000/z.png" alt="Zona de encuentro entre las galaxias: observación ampliada, peak 1000" loading="lazy"></figure>
      </div>
      <div class="astro-synthetic-models">
        <div class="astro-models astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_5/x_pp.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_5/x_pl2.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_5/x_anscombe.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_10/x_pp.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_10/x_pl2.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_10/x_anscombe.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_20/x_pp.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_20/x_pl2.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_20/x_anscombe.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_30/x_pp.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_30/x_pl2.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_30/x_anscombe.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_50/x_pp.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_50/x_pl2.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_50/x_anscombe.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_100/x_pp.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_100/x_pl2.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_100/x_anscombe.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_500/x_pp.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_500/x_pl2.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_500/x_anscombe.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_1000/x_pp.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_1000/x_pl2.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_1000/x_anscombe.png" alt="Zona de encuentro entre las galaxias: reconstrucción ampliada de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
        <div class="astro-residuals astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_5/z_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_5/z_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_5/z_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_10/z_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_10/z_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_10/z_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_20/z_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_20/z_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_20/z_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_30/z_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_30/z_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_30/z_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_50/z_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_50/z_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_50/z_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_100/z_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_100/z_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_100/z_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_500/z_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_500/z_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_500/z_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_1000/z_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_1000/z_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_1000/z_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </details>
      <details>
        <summary>Ver residuos del zoom y − x</summary>
        <div class="astro-residuals astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_5/y_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_5/y_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_5/y_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_10/y_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_10/y_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_10/y_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_20/y_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_20/y_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_20/y_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_30/y_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_30/y_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_30/y_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_50/y_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_50/y_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_50/y_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_100/y_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_100/y_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_100/y_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_500/y_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_500/y_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_500/y_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_1000/y_minus_x_pp.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_1000/y_minus_x_pl2.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/M51_clean/encuentro_de_galaxias/peak_1000/y_minus_x_anscombe.png" alt="Zona de encuentro entre las galaxias: residuo y menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </details>
    </div>
  </details>
</section>

#### M81 · disco y núcleo

<section class="astro-sweep astro-synthetic" aria-label="M81 · disco y núcleo">
  <input id="synthetic-m81-5" name="synthetic-m81" type="radio" data-peak="5" aria-label="M81 · disco y núcleo, peak 5">
  <input id="synthetic-m81-10" name="synthetic-m81" type="radio" data-peak="10" aria-label="M81 · disco y núcleo, peak 10">
  <input id="synthetic-m81-20" name="synthetic-m81" type="radio" data-peak="20" aria-label="M81 · disco y núcleo, peak 20">
  <input id="synthetic-m81-30" name="synthetic-m81" type="radio" data-peak="30" aria-label="M81 · disco y núcleo, peak 30">
  <input id="synthetic-m81-50" name="synthetic-m81" type="radio" data-peak="50" aria-label="M81 · disco y núcleo, peak 50" checked>
  <input id="synthetic-m81-100" name="synthetic-m81" type="radio" data-peak="100" aria-label="M81 · disco y núcleo, peak 100">
  <input id="synthetic-m81-500" name="synthetic-m81" type="radio" data-peak="500" aria-label="M81 · disco y núcleo, peak 500">
  <input id="synthetic-m81-1000" name="synthetic-m81" type="radio" data-peak="1000" aria-label="M81 · disco y núcleo, peak 1000">
  <div class="astro-peaks">
    <label for="synthetic-m81-5" data-peak="5">Peak 5</label>
    <label for="synthetic-m81-10" data-peak="10">Peak 10</label>
    <label for="synthetic-m81-20" data-peak="20">Peak 20</label>
    <label for="synthetic-m81-30" data-peak="30">Peak 30</label>
    <label for="synthetic-m81-50" data-peak="50">Peak 50</label>
    <label for="synthetic-m81-100" data-peak="100">Peak 100</label>
    <label for="synthetic-m81-500" data-peak="500">Peak 500</label>
    <label for="synthetic-m81-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-reference">
    <figure><figcaption>Referencia y<br><small>Base de PSNR y SSIM</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/y.png" alt="Referencia y de M81 · disco y núcleo" loading="lazy"></figure>
    <figure class="astro-z astro-peak-5"><figcaption>Observación ruidosa z<br><small>PSNR 15,80 dB · SSIM 0,1918</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_5/z.png" alt="Observación z, peak 5" loading="lazy"></figure>
    <figure class="astro-z astro-peak-10"><figcaption>Observación ruidosa z<br><small>PSNR 18,83 dB · SSIM 0,2595</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_10/z.png" alt="Observación z, peak 10" loading="lazy"></figure>
    <figure class="astro-z astro-peak-20"><figcaption>Observación ruidosa z<br><small>PSNR 21,83 dB · SSIM 0,3532</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_20/z.png" alt="Observación z, peak 20" loading="lazy"></figure>
    <figure class="astro-z astro-peak-30"><figcaption>Observación ruidosa z<br><small>PSNR 23,58 dB · SSIM 0,4151</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_30/z.png" alt="Observación z, peak 30" loading="lazy"></figure>
    <figure class="astro-z astro-peak-50"><figcaption>Observación ruidosa z<br><small>PSNR 25,78 dB · SSIM 0,5007</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_50/z.png" alt="Observación z, peak 50" loading="lazy"></figure>
    <figure class="astro-z astro-peak-100"><figcaption>Observación ruidosa z<br><small>PSNR 28,82 dB · SSIM 0,6211</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_100/z.png" alt="Observación z, peak 100" loading="lazy"></figure>
    <figure class="astro-z astro-peak-500"><figcaption>Observación ruidosa z<br><small>PSNR 35,80 dB · SSIM 0,8528</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_500/z.png" alt="Observación z, peak 500" loading="lazy"></figure>
    <figure class="astro-z astro-peak-1000"><figcaption>Observación ruidosa z<br><small>PSNR 38,84 dB · SSIM 0,9141</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_1000/z.png" alt="Observación z, peak 1000" loading="lazy"></figure>
  </div>
  <div class="astro-synthetic-models">
    <div class="astro-models astro-peak-5">
      <figure><figcaption>P-P 100k<br><small>PSNR 31,33 dB · SSIM 0,7427</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 35,21 dB · SSIM 0,9327</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 35,05 dB · SSIM 0,9152</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
      <figure><figcaption>P-P 100k<br><small>PSNR 33,90 dB · SSIM 0,8175</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 37,18 dB · SSIM 0,9515</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_10/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 36,89 dB · SSIM 0,9478</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
      <figure><figcaption>P-P 100k<br><small>PSNR 36,89 dB · SSIM 0,9063</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 39,06 dB · SSIM 0,9600</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_20/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 38,65 dB · SSIM 0,9593</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
      <figure><figcaption>P-P 100k<br><small>PSNR 37,66 dB · SSIM 0,9212</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 40,00 dB · SSIM 0,9643</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_30/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 39,91 dB · SSIM 0,9658</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
      <figure><figcaption>P-P 100k<br><small>PSNR 38,35 dB · SSIM 0,9265</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 41,04 dB · SSIM 0,9685</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_50/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 41,43 dB · SSIM 0,9712</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
      <figure><figcaption>P-P 100k<br><small>PSNR 40,50 dB · SSIM 0,9455</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 42,08 dB · SSIM 0,9721</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_100/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 42,99 dB · SSIM 0,9775</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
      <figure><figcaption>P-P 100k<br><small>PSNR 42,60 dB · SSIM 0,9593</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 42,99 dB · SSIM 0,9716</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_500/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 46,70 dB · SSIM 0,9877</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
      <figure><figcaption>P-P 100k<br><small>PSNR 43,99 dB · SSIM 0,9683</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 42,83 dB · SSIM 0,9702</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_1000/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 48,35 dB · SSIM 0,9908</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_10/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_20/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_30/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_50/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_100/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_500/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_1000/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details>
    <summary>Ver residuos y − x</summary>
    <div class="astro-residuals astro-peak-5">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_5/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_5/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_5/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_10/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_10/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_10/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_20/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_20/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_20/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_30/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_30/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_30/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_50/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_50/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_50/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_100/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_100/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_100/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_500/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_500/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_500/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_1000/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_1000/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m81_clean/peak_1000/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details class="astro-zoom-details">
    <summary>Ver zooms</summary>
    <div class="astro-zoom astro-sweep">
      <h5>Brazos del disco, fuera del centro · 285 × 285 px</h5>
      <input id="synthetic-m81-zoom-1-5" type="radio" name="synthetic-m81-zoom-1" data-peak="5" aria-label="Brazos del disco, fuera del centro · 285 × 285 px, peak 5">
      <input id="synthetic-m81-zoom-1-10" type="radio" name="synthetic-m81-zoom-1" data-peak="10" aria-label="Brazos del disco, fuera del centro · 285 × 285 px, peak 10">
      <input id="synthetic-m81-zoom-1-20" type="radio" name="synthetic-m81-zoom-1" data-peak="20" aria-label="Brazos del disco, fuera del centro · 285 × 285 px, peak 20">
      <input id="synthetic-m81-zoom-1-30" type="radio" name="synthetic-m81-zoom-1" data-peak="30" aria-label="Brazos del disco, fuera del centro · 285 × 285 px, peak 30">
      <input id="synthetic-m81-zoom-1-50" type="radio" name="synthetic-m81-zoom-1" data-peak="50" aria-label="Brazos del disco, fuera del centro · 285 × 285 px, peak 50" checked>
      <input id="synthetic-m81-zoom-1-100" type="radio" name="synthetic-m81-zoom-1" data-peak="100" aria-label="Brazos del disco, fuera del centro · 285 × 285 px, peak 100">
      <input id="synthetic-m81-zoom-1-500" type="radio" name="synthetic-m81-zoom-1" data-peak="500" aria-label="Brazos del disco, fuera del centro · 285 × 285 px, peak 500">
      <input id="synthetic-m81-zoom-1-1000" type="radio" name="synthetic-m81-zoom-1" data-peak="1000" aria-label="Brazos del disco, fuera del centro · 285 × 285 px, peak 1000">
      <div class="astro-peaks">
        <label for="synthetic-m81-zoom-1-5" data-peak="5">Peak 5</label>
        <label for="synthetic-m81-zoom-1-10" data-peak="10">Peak 10</label>
        <label for="synthetic-m81-zoom-1-20" data-peak="20">Peak 20</label>
        <label for="synthetic-m81-zoom-1-30" data-peak="30">Peak 30</label>
        <label for="synthetic-m81-zoom-1-50" data-peak="50">Peak 50</label>
        <label for="synthetic-m81-zoom-1-100" data-peak="100">Peak 100</label>
        <label for="synthetic-m81-zoom-1-500" data-peak="500">Peak 500</label>
        <label for="synthetic-m81-zoom-1-1000" data-peak="1000">Peak 1000</label>
      </div>
      <div class="astro-reference">
        <figure><figcaption>Referencia y</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/y.png" alt="Brazos del disco, fuera del centro: referencia ampliada" loading="lazy"></figure>
        <figure class="astro-z astro-peak-5"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_5/z.png" alt="Brazos del disco, fuera del centro: observación ampliada, peak 5" loading="lazy"></figure>
        <figure class="astro-z astro-peak-10"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_10/z.png" alt="Brazos del disco, fuera del centro: observación ampliada, peak 10" loading="lazy"></figure>
        <figure class="astro-z astro-peak-20"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_20/z.png" alt="Brazos del disco, fuera del centro: observación ampliada, peak 20" loading="lazy"></figure>
        <figure class="astro-z astro-peak-30"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_30/z.png" alt="Brazos del disco, fuera del centro: observación ampliada, peak 30" loading="lazy"></figure>
        <figure class="astro-z astro-peak-50"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_50/z.png" alt="Brazos del disco, fuera del centro: observación ampliada, peak 50" loading="lazy"></figure>
        <figure class="astro-z astro-peak-100"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_100/z.png" alt="Brazos del disco, fuera del centro: observación ampliada, peak 100" loading="lazy"></figure>
        <figure class="astro-z astro-peak-500"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_500/z.png" alt="Brazos del disco, fuera del centro: observación ampliada, peak 500" loading="lazy"></figure>
        <figure class="astro-z astro-peak-1000"><figcaption>Observación ruidosa z</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_1000/z.png" alt="Brazos del disco, fuera del centro: observación ampliada, peak 1000" loading="lazy"></figure>
      </div>
      <div class="astro-synthetic-models">
        <div class="astro-models astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_5/x_pp.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_5/x_pl2.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_5/x_anscombe.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_10/x_pp.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_10/x_pl2.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_10/x_anscombe.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_20/x_pp.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_20/x_pl2.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_20/x_anscombe.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_30/x_pp.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_30/x_pl2.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_30/x_anscombe.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_50/x_pp.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_50/x_pl2.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_50/x_anscombe.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_100/x_pp.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_100/x_pl2.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_100/x_anscombe.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_500/x_pp.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_500/x_pl2.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_500/x_anscombe.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-models astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_1000/x_pp.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_1000/x_pl2.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_1000/x_anscombe.png" alt="Brazos del disco, fuera del centro: reconstrucción ampliada de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </div>
      <details>
        <summary>Ver residuos del zoom z − x</summary>
        <div class="astro-residuals astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_5/z_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_5/z_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_5/z_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_10/z_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_10/z_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_10/z_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_20/z_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_20/z_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_20/z_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_30/z_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_30/z_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_30/z_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_50/z_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_50/z_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_50/z_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_100/z_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_100/z_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_100/z_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_500/z_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_500/z_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_500/z_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_1000/z_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_1000/z_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_1000/z_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </details>
      <details>
        <summary>Ver residuos del zoom y − x</summary>
        <div class="astro-residuals astro-peak-5">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_5/y_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-P 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_5/y_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-L2 100k, peak 5" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_5/y_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo y menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-10">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_10/y_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-P 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_10/y_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-L2 100k, peak 10" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_10/y_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo y menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-20">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_20/y_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-P 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_20/y_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-L2 100k, peak 20" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_20/y_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo y menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-30">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_30/y_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-P 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_30/y_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-L2 100k, peak 30" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_30/y_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo y menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-50">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_50/y_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-P 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_50/y_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-L2 100k, peak 50" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_50/y_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo y menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-100">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_100/y_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-P 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_100/y_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-L2 100k, peak 100" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_100/y_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo y menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-500">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_500/y_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-P 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_500/y_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-L2 100k, peak 500" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_500/y_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo y menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
        </div>
        <div class="astro-residuals astro-peak-1000">
          <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_1000/y_minus_x_pp.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-P 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_1000/y_minus_x_pl2.png" alt="Brazos del disco, fuera del centro: residuo y menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
          <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/zooms/Harry_m81_clean/brazos_del_disco/peak_1000/y_minus_x_anscombe.png" alt="Brazos del disco, fuera del centro: residuo y menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
        </div>
      </details>
    </div>
  </details>
</section>

#### M82 · galaxia de canto

<section class="astro-sweep astro-synthetic" aria-label="M82 · galaxia de canto">
  <input id="synthetic-m82-5" name="synthetic-m82" type="radio" data-peak="5" aria-label="M82 · galaxia de canto, peak 5">
  <input id="synthetic-m82-10" name="synthetic-m82" type="radio" data-peak="10" aria-label="M82 · galaxia de canto, peak 10">
  <input id="synthetic-m82-20" name="synthetic-m82" type="radio" data-peak="20" aria-label="M82 · galaxia de canto, peak 20">
  <input id="synthetic-m82-30" name="synthetic-m82" type="radio" data-peak="30" aria-label="M82 · galaxia de canto, peak 30">
  <input id="synthetic-m82-50" name="synthetic-m82" type="radio" data-peak="50" aria-label="M82 · galaxia de canto, peak 50" checked>
  <input id="synthetic-m82-100" name="synthetic-m82" type="radio" data-peak="100" aria-label="M82 · galaxia de canto, peak 100">
  <input id="synthetic-m82-500" name="synthetic-m82" type="radio" data-peak="500" aria-label="M82 · galaxia de canto, peak 500">
  <input id="synthetic-m82-1000" name="synthetic-m82" type="radio" data-peak="1000" aria-label="M82 · galaxia de canto, peak 1000">
  <div class="astro-peaks">
    <label for="synthetic-m82-5" data-peak="5">Peak 5</label>
    <label for="synthetic-m82-10" data-peak="10">Peak 10</label>
    <label for="synthetic-m82-20" data-peak="20">Peak 20</label>
    <label for="synthetic-m82-30" data-peak="30">Peak 30</label>
    <label for="synthetic-m82-50" data-peak="50">Peak 50</label>
    <label for="synthetic-m82-100" data-peak="100">Peak 100</label>
    <label for="synthetic-m82-500" data-peak="500">Peak 500</label>
    <label for="synthetic-m82-1000" data-peak="1000">Peak 1000</label>
  </div>
  <div class="astro-reference">
    <figure><figcaption>Referencia y<br><small>Base de PSNR y SSIM</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/y.png" alt="Referencia y de M82 · galaxia de canto" loading="lazy"></figure>
    <figure class="astro-z astro-peak-5"><figcaption>Observación ruidosa z<br><small>PSNR 21,15 dB · SSIM 0,5894</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_5/z.png" alt="Observación z, peak 5" loading="lazy"></figure>
    <figure class="astro-z astro-peak-10"><figcaption>Observación ruidosa z<br><small>PSNR 24,19 dB · SSIM 0,6591</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_10/z.png" alt="Observación z, peak 10" loading="lazy"></figure>
    <figure class="astro-z astro-peak-20"><figcaption>Observación ruidosa z<br><small>PSNR 27,20 dB · SSIM 0,7436</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_20/z.png" alt="Observación z, peak 20" loading="lazy"></figure>
    <figure class="astro-z astro-peak-30"><figcaption>Observación ruidosa z<br><small>PSNR 28,96 dB · SSIM 0,7905</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_30/z.png" alt="Observación z, peak 30" loading="lazy"></figure>
    <figure class="astro-z astro-peak-50"><figcaption>Observación ruidosa z<br><small>PSNR 31,24 dB · SSIM 0,8422</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_50/z.png" alt="Observación z, peak 50" loading="lazy"></figure>
    <figure class="astro-z astro-peak-100"><figcaption>Observación ruidosa z<br><small>PSNR 34,12 dB · SSIM 0,8974</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_100/z.png" alt="Observación z, peak 100" loading="lazy"></figure>
    <figure class="astro-z astro-peak-500"><figcaption>Observación ruidosa z<br><small>PSNR 41,21 dB · SSIM 0,9699</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_500/z.png" alt="Observación z, peak 500" loading="lazy"></figure>
    <figure class="astro-z astro-peak-1000"><figcaption>Observación ruidosa z<br><small>PSNR 44,23 dB · SSIM 0,9834</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_1000/z.png" alt="Observación z, peak 1000" loading="lazy"></figure>
  </div>
  <div class="astro-synthetic-models">
    <div class="astro-models astro-peak-5">
      <figure><figcaption>P-P 100k<br><small>PSNR 28,47 dB · SSIM 0,4372</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_5/x_pp.png" alt="Reconstrucción de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 36,51 dB · SSIM 0,9548</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_5/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 36,62 dB · SSIM 0,9548</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_5/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-10">
      <figure><figcaption>P-P 100k<br><small>PSNR 32,04 dB · SSIM 0,6814</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_10/x_pp.png" alt="Reconstrucción de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 40,14 dB · SSIM 0,9759</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_10/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 38,79 dB · SSIM 0,9722</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_10/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-20">
      <figure><figcaption>P-P 100k<br><small>PSNR 36,26 dB · SSIM 0,8831</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_20/x_pp.png" alt="Reconstrucción de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 42,19 dB · SSIM 0,9805</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_20/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 41,57 dB · SSIM 0,9814</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_20/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-30">
      <figure><figcaption>P-P 100k<br><small>PSNR 38,97 dB · SSIM 0,9268</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_30/x_pp.png" alt="Reconstrucción de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 43,15 dB · SSIM 0,9811</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_30/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 43,03 dB · SSIM 0,9849</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_30/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-50">
      <figure><figcaption>P-P 100k<br><small>PSNR 40,83 dB · SSIM 0,9436</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_50/x_pp.png" alt="Reconstrucción de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 43,70 dB · SSIM 0,9822</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_50/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 44,17 dB · SSIM 0,9878</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_50/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-100">
      <figure><figcaption>P-P 100k<br><small>PSNR 43,36 dB · SSIM 0,9663</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_100/x_pp.png" alt="Reconstrucción de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 44,73 dB · SSIM 0,9830</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_100/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 46,13 dB · SSIM 0,9909</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_100/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-500">
      <figure><figcaption>P-P 100k<br><small>PSNR 47,25 dB · SSIM 0,9875</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_500/x_pp.png" alt="Reconstrucción de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 46,24 dB · SSIM 0,9838</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_500/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 50,07 dB · SSIM 0,9955</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_500/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-models astro-peak-1000">
      <figure><figcaption>P-P 100k<br><small>PSNR 48,76 dB · SSIM 0,9916</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_1000/x_pp.png" alt="Reconstrucción de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k<br><small>PSNR 46,17 dB · SSIM 0,9836</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_1000/x_pl2.png" alt="Reconstrucción de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe<br><small>PSNR 51,96 dB · SSIM 0,9970</small></figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_1000/x_anscombe.png" alt="Reconstrucción de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </div>
  <details>
    <summary>Ver residuos z − x</summary>
    <div class="astro-residuals astro-peak-5">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_5/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_5/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_5/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_10/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_10/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_10/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_20/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_20/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_20/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_30/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_30/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_30/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_50/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_50/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_50/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_100/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_100/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_100/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_500/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_500/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_500/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_1000/z_minus_x_pp.png" alt="Residuo z menos x de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_1000/z_minus_x_pl2.png" alt="Residuo z menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_1000/z_minus_x_anscombe.png" alt="Residuo z menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
  <details>
    <summary>Ver residuos y − x</summary>
    <div class="astro-residuals astro-peak-5">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_5/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_5/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 5" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_5/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 5" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-10">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_10/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_10/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 10" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_10/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 10" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-20">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_20/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_20/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 20" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_20/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 20" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-30">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_30/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_30/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 30" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_30/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 30" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-50">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_50/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_50/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 50" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_50/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 50" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-100">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_100/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_100/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 100" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_100/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 100" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-500">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_500/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_500/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 500" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_500/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 500" loading="lazy"></figure>
    </div>
    <div class="astro-residuals astro-peak-1000">
      <figure><figcaption>P-P 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_1000/y_minus_x_pp.png" alt="Residuo y menos x de P-P 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>P-L2 100k</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_1000/y_minus_x_pl2.png" alt="Residuo y menos x de P-L2 100k, peak 1000" loading="lazy"></figure>
      <figure><figcaption>TDV + Anscombe</figcaption><img src="../results/astro_set_historico/clean_poisson/Harry_m82_clean/peak_1000/y_minus_x_anscombe.png" alt="Residuo y menos x de TDV + Anscombe, peak 1000" loading="lazy"></figure>
    </div>
  </details>
</section>


## 5. Preservación fotométrica relativa

Las estrellas se seleccionan sobre la referencia *y*. Para cada fuente se usan el mismo centro, la misma apertura y el mismo anillo de fondo en *y*, *z* y las tres reconstrucciones. 

### 5.1 Comparación de flujos por estrella


#### 5.1.1 Campos astronómicos con Poisson añadido


<details>
  <summary><strong>M81</strong> · peak 50 · FITS lineal</summary>
  <p align="center">
    <img src="../results/astro_set_v2/fotometria_lineal/m81/peak_50/aperturas.png" width="500" alt="M81: aperturas y anillos de fondo de las estrellas medidas." loading="lazy">
  </p>
  <p align="center">
    <img src="../results/astro_set_v2/fotometria_lineal/m81/peak_50/flujo_x_vs_y.png" width="1000" alt="M81: flujo F(x) frente a F(y) para los tres modelos." loading="lazy">
    <img src="../results/astro_set_v2/fotometria_lineal/m81/peak_50/flujo_x_vs_z.png" width="1000" alt="M81: flujo F(x) frente a F(z) para los tres modelos." loading="lazy">
  </p>
  <p align="center">
    <img src="../results/astro_set_v2/fotometria_lineal/m81/peak_50/magnitud_x_vs_y.png" width="1000" alt="M81: magnitud instrumental m(x) frente a m(y) para los tres modelos." loading="lazy">
    <img src="../results/astro_set_v2/fotometria_lineal/m81/peak_50/magnitud_x_vs_z.png" width="1000" alt="M81: magnitud instrumental m(x) frente a m(z) para los tres modelos." loading="lazy">
  </p>
</details>

<details>
  <summary><strong>M82</strong> · peak 50 · FITS lineal</summary>
  <p align="center">
    <img src="../results/astro_set_v2/fotometria_lineal/m82/peak_50/aperturas.png" width="500" alt="M82: aperturas y anillos de fondo de las estrellas medidas." loading="lazy">
  </p>
  <p align="center">
    <img src="../results/astro_set_v2/fotometria_lineal/m82/peak_50/flujo_x_vs_y.png" width="1000" alt="M82: flujo F(x) frente a F(y) para los tres modelos." loading="lazy">
    <img src="../results/astro_set_v2/fotometria_lineal/m82/peak_50/flujo_x_vs_z.png" width="1000" alt="M82: flujo F(x) frente a F(z) para los tres modelos." loading="lazy">
  </p>
  <p align="center">
    <img src="../results/astro_set_v2/fotometria_lineal/m82/peak_50/magnitud_x_vs_y.png" width="1000" alt="M82: magnitud instrumental m(x) frente a m(y) para los tres modelos." loading="lazy">
    <img src="../results/astro_set_v2/fotometria_lineal/m82/peak_50/magnitud_x_vs_z.png" width="1000" alt="M82: magnitud instrumental m(x) frente a m(z) para los tres modelos." loading="lazy">
  </p>
</details>

<details>
  <summary><strong>M42 · campo estelar</strong> · peak 50</summary>
  <p align="center">
    <img src="../results/astro_set_historico/fotometria_filtrada/m42/peak_50/aperturas.png" width="500" alt="M42 · campo estelar: aperturas y anillos de fondo de las estrellas medidas." loading="lazy">
  </p>
  <p align="center">
    <img src="../results/astro_set_historico/fotometria_filtrada/m42/peak_50/flujo_x_vs_y.png" width="1000" alt="M42 · campo estelar: flujo F(x) frente a F(y) para los tres modelos." loading="lazy">
    <img src="../results/astro_set_historico/fotometria_filtrada/m42/peak_50/flujo_x_vs_z.png" width="1000" alt="M42 · campo estelar: flujo F(x) frente a F(z) para los tres modelos." loading="lazy">
  </p>
</details>

#### 5.1.2 Campos controlados con Poisson añadido

<details>
  <summary><strong>Gaussiano medio</strong> · peak 20 · 190 estrellas</summary>
  <p align="center">
    <img src="../results/astro_set_historico/fotometria_filtrada/gauss/peak_20/aperturas.png" width="500" alt="Gaussiano medio: aperturas y anillos de fondo de las estrellas medidas." loading="lazy">
  </p>
  <p align="center">
    <img src="../results/astro_set_historico/fotometria_filtrada/gauss/peak_20/flujo_x_vs_y.png" width="1000" alt="Gaussiano medio: flujo F(x) frente a F(y) para los tres modelos." loading="lazy">
    <img src="../results/astro_set_historico/fotometria_filtrada/gauss/peak_20/flujo_x_vs_z.png" width="1000" alt="Gaussiano medio: flujo F(x) frente a F(z) para los tres modelos." loading="lazy">
  </p>
</details>

<details>
  <summary><strong>Moffat medio</strong> · peak 20 · 185 estrellas</summary>
  <p align="center">
    <img src="../results/astro_set_historico/fotometria_filtrada/moffat/peak_20/aperturas.png" width="500" alt="Moffat medio: aperturas y anillos de fondo de las estrellas medidas." loading="lazy">
  </p>
  <p align="center">
    <img src="../results/astro_set_historico/fotometria_filtrada/moffat/peak_20/flujo_x_vs_y.png" width="1000" alt="Moffat medio: flujo F(x) frente a F(y) para los tres modelos." loading="lazy">
    <img src="../results/astro_set_historico/fotometria_filtrada/moffat/peak_20/flujo_x_vs_z.png" width="1000" alt="Moffat medio: flujo F(x) frente a F(z) para los tres modelos." loading="lazy">
  </p>
</details>

### 5.2 Proporciones de recuperación/pérdida de flujo


#### 5.2.1 Mediana de F(x)/F(y)

| Campo | Peak | Estrellas | P-P | P-L2 | Anscombe |
| --- | ---: | ---: | ---: | ---: | ---: |
| M81 · FITS lineal | 50 | 19 | 0,553 | 0,450 | 0,959 |
| M82 · FITS lineal | 50 | 150 | 0,433 | 0,239 | 0,406 |
| M42 | 50 | 10 | 0,861 | 0,859 | 0,979 |
| Gaussiano | 20 | 190 | 0,949 | 0,932 | 0,961 |
| Moffat | 20 | 185 | 0,961 | 0,956 | 0,985 |

#### 5.2.2 Mediana de F(x)/F(z)

| Campo | Peak | Estrellas | P-P | P-L2 | Anscombe |
| --- | ---: | ---: | ---: | ---: | ---: |
| M81 · FITS lineal | 50 | 19 | 0,931 | 0,485 | 0,961 |
| M82 · FITS lineal | 50 | 116 | 0,479 | 0,266 | 0,452 |
| M42 | 50 | 10 | 0,885 | 0,861 | 1,003 |
| Gaussiano | 20 | 190 | 0,954 | 0,943 | 0,962 |
| Moffat | 20 | 185 | 0,956 | 0,953 | 0,990 |