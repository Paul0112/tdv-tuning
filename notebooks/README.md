# Notebooks de TDV

Los notebooks recorren los ensayos de sensibilidad del TDV preentrenado y su adaptación al ruido Poisson. Incluyen pruebas con imágenes naturales, observaciones astronómicas y campos estelares simulados.

| Notebook | Qué hace |
| --- | --- |
| [`hyperparameter_sensibility.ipynb`](hyperparameter_sensibility.ipynb) | Evalúa la sensibilidad del TDV preentrenado al nivel de ruido supuesto, al número de pasos `S`, al tiempo `T`, al peso de fidelidad `lambda` y al número de macrobloques. |
| [`bits_depth.ipynb`](bits_depth.ipynb) | Estudia cómo la cuantización y el recorte de intensidades afectan la reconstrucción. Incluye una rampa en gris, una imagen natural y comparaciones entre color y gris. |
| [`noise_types.ipynb`](noise_types.ipynb) | Aplica TDV a degradaciones gaussianas, Poisson, sal y pimienta y mezclas de ruido gaussiano y Poisson. Compara distintos niveles de ruido y ajustes del escalado en inferencia. |
| [`parameter_testing.ipynb`](parameter_testing.ipynb) | Notebook inicial de toda la seria, a partir de este se derivaron los demás cuadernos, con análisis más específicos. |
| [`domain_shift.ipynb`](domain_shift.ipynb) | Explora cómo se comporta TDV en imágenes astronómicas simuladas y observaciones reales. Incluye pruebas de procesamiento en escala lineal y con estiramientos de intensidades. |
| [`checkpoints_inference.ipynb`](checkpoints_inference.ipynb) | Compara pesos gaussianos y entrenados con ruido Poisson en CBSD68 y en imágenes de ejemplo. Incluye barridos de *peak*, Anscombe, pruebas con fidelidad Poisson y observaciones de artefactos. |
| [`photometry_anscombe.ipynb`](photometry_anscombe.ipynb) | Evalúa la conservación de flujo mediante fotometría por aperturas. Compara TDV directo, TDV + Anscombe y una variante con fidelidad Poisson. Incluye visualización de detecciones estelares y ejemplos astronómicos. |
| [`tests_simulations.ipynb`](tests_simulations.ipynb) | Genera campos estelares con perfiles gaussiano, Moffat y Airy. Añade ruido Poisson y compara reconstrucción, residuos y flujos por fuente para distintas dificultades y niveles de conteo. |

## Datos, pesos y resultados

- El [README de datos](../data/README.md) explica dónde están las imágenes de ejemplo y cómo obtener los datos descargables.
- El [README de checkpoints](../checkpoints/README.md) describe los pesos y registros de entrenamiento.
- El [índice de documentación](../docs/README.md) enlaza las presentaciones, figuras y métricas exportadas. La [revisión de AstroSet](../docs/ppts/astroset_reconstruccion_revisada.md) documenta el protocolo en escala lineal para las observaciones con ruido real.
- El [README de `utils/`](utils/README.md) describe las funciones compartidas y los scripts de evaluación.

