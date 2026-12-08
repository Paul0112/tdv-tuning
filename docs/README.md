# Documentación y resultados

Esta carpeta reúne los avances de la investigación sobre la adaptación de Total Deep Variation (TDV) al ruido Poisson y los resultados exportados para las comparaciones con imágenes naturales y astronómicas.

## Presentaciones y notas

Los documentos de [`ppts/`](ppts/) describen los experimentos, las condiciones de evaluación y sus resultados. Las tres presentaciones sobre entrenamiento forman una secuencia que va del diagnóstico de estabilidad al estudio de generalización y la comparación final de modelos.

| Documento | Contenido |
| --- | --- |
| [`caracterizacion_tdv_preentrenado.md`](ppts/caracterizacion_tdv_preentrenado.md) | Avance de septiembre. Caracterización inicial del TDV preentrenado: Sensibilidad a parámetros, tipos de ruido, cuantización, primeras pruebas fotométricas y adaptación a Poisson. |
| [`entrenamiento_tdv_estabilidad_gradientes.md`](ppts/entrenamiento_tdv_estabilidad_gradientes.md) | Estabilidad y diagnóstico de gradientes en el entrenamiento: Primeras corridas con ruido Poisson y análisis de gradientes, rechazos de actualizaciones y artefactos. |
| [`entrenamiento_tdv_generalizacion_anscombe.md`](ppts/entrenamiento_tdv_generalizacion_anscombe.md) | Generalización a distintos niveles de ruido y comparación con Anscombe: Efecto de entrenar con niveles de ruido fijos o variables y comparación con TDV + Anscombe. |
| [`entrenamiento_tdv_convergencia_comparacion.md`](ppts/entrenamiento_tdv_convergencia_comparacion.md) |Comparación final de modelos TDV y convergencia del entrenamiento: Comparaciones por modelo, número de iteraciones y escala de conteo, incluida la evaluación a 100 mil iteraciones en gris y color. |
| [`derivacion_gradiente_proximal.md`](ppts/derivacion_gradiente_proximal.md) | Gradiente y operador proximal para fidelidades cuadrática y Poisson: Derivación de los pasos de reconstrucción de TDV. |
| [`astroset_reconstruccion_revisada.md`](ppts/astroset_reconstruccion_revisada.md) | Versión revisada de AstroSet, correción de tratamiento de FITS. Incluye observaciones con ruido real, recortes con Poisson añadido y fotometría en campos estelares simulados. |
| [`astroset_reconstruccion_inicial.md`](ppts/astroset_reconstruccion_inicial.md) | Primera presentación de AstroSet, conservada como registro de los ensayos exploratorios. |

La revisión de AstroSet corrigió el orden del procesamiento en la sección 3, sobre observaciones con ruido real. En el ensayo inicial se aplicó TDV después de un estiramiento de intensidades (*stretch*). La versión revisada aplica TDV sobre los FITS en escala lineal y reserva el estiramiento para visualizar las imágenes. Ambas versiones documentan la evolución del protocolo.

Para usar los selectores de *peak* de AstroSet, abre la vista previa de Markdown en VS Code. Los selectores dependen del HTML y CSS incluidos en el documento.

## Resultados exportados

[`results/`](results/) contiene las figuras, recortes, mapas de residuos, métricas y protocolos asociados a los experimentos. Estas son las rutas para encontrar los resultados principales:

| Ruta | Contenido |
| --- | --- |
| [`images/`](results/images/) | Figuras y paneles usados en los avances y el informe. |
| [`diagnosticos_1/`](results/diagnosticos_1/) y [`diagnosticos_3_100k/`](results/diagnosticos_3_100k/) | Resultados de los diagnósticos iniciales y de la comparación de modelos de 100 mil iteraciones. |
| [`astro_set_v2/`](results/astro_set_v2/) y [`astro_set_historico/`](results/astro_set_historico/) | Imágenes astronómicas, reconstrucciones y ampliaciones que muestran las galerías de AstroSet. |
| [`fotometria_stars_fits/`](results/fotometria_stars_fits/) | Barrido fotométrico a *peak* 10, 50 y 1000. Incluye selección de estrellas, flujos por fuente, gráficos y un CSV resumen. La comparación del informe usa los campos sintéticos con referencia limpia. |
| G-L2 directo | Evaluación a *peak* 10 en campos [gaussianos](results/fotometria_gl2_directo_gauss_peak10/), [Moffat](results/fotometria_gl2_directo_moffat_peak10/) y [Airy](results/fotometria_gl2_directo_airy_peak10/), con un resumen por perfil. |
| [`tests_simulations/`](results/tests_simulations/) | Resultados de las primeras pruebas en campos estelares simulados. |
| [`astroset_poisson_100k/`](results/astroset_poisson_100k/) y [`astro_calibration/`](results/astro_calibration/) | Evaluaciones exploratorias con el conjunto AstroSet Denoising de Kaggle, excluidas del informe final. |

Las carpetas que llevan nombres de modelos o corridas guardan comparaciones específicas, curvas o parámetros. Los archivos PNG y JPG son para inspección visual. Los CSV y JSON contienen las mediciones y, cuando se exportaron, las condiciones de evaluación.

Para ubicar los archivos de entrada y sus descargas, consulta el [README de datos](../data/README.md). Los pesos usados para generar las reconstrucciones están descritos en el [README de checkpoints](../checkpoints/README.md).
