# Proyecto 1 — Registro de actualizaciones

Este archivo funciona como bitácora de cambios del proyecto. No está centrado en una sola sección; sirve para ir dejando constancia de cada avance mientras se complete el notebook principal.

## Actualización 1

Fecha: 2026-10-13

### Cambios realizados

- Se revisó la especificación técnica del proyecto y el PDF de la asignación.
- Se verificó que el notebook ya tenía la base del problema: carga del dataset, selección de variables, limpieza y visualización.
- Se confirmó que faltaba la parte de preparación del dataset para entrenamiento.

### Resultado

Quedó definido que el proyecto aún no estaba listo para entrenar modelos, porque faltaban:

- construcción del dataset supervisado,
- split temporal,
- escalado,
- preparación de entradas y etiquetas.

## Actualización 2

Fecha: 2026-10-13

### Cambios realizados

- Se incorporó la sección de preparación del dataset supervisado al notebook principal.
- Se definió la relación temporal:
  - entrada: `(x_t, y_t, z_t)`
  - etiqueta: `(x_t+1, y_t+1, z_t+1)`
- Se generaron las muestras con la secuencia continua de 1500 pasos.
- Se generaron 1499 pares de datos, porque la ventana tiene 1500 puntos y la relación t → t+1 produce N - 1 muestras.
- Se realizó partición cronológica:
  - train: 70%
  - validation: 15%
  - test: 15%
- Se aplicó `MinMaxScaler` sobre train y luego sobre validation/test.

### Resultado

La preparación del dataset quedó en línea con la especificación del proyecto y con el enunciado del PDF. La red ya puede pasar a la etapa de modelado.

## Actualización 3

Fecha: 2026-10-13

### Cambios realizados

- Se dejó documentada la lógica de trabajo para seguir avanzando por secciones.
- Se aclaró que el proyecto debe continuar en el mismo notebook `.ipynb` y no como varios archivos separados.

### Resultado

El flujo de trabajo queda ordenado para seguir con:

- activación sigmoide y pérdida MSE,
- Modelo A (NumPy),
- Modelo B (PyTorch),
- entrenamiento, tuning y comparación,
- visualizaciones y extensión.

## Actualización 4

Fecha: 2026-10-13

### Cambios realizados

- Se agregó la Sección 5 del proyecto al notebook principal.
- Se definió la activación sigmoide y su derivada.
- Se incorporó la función de pérdida MSE.
- Se añadió una verificación rápida con valores de prueba para validar la estabilidad numérica del cálculo.

### Resultado

La base matemática del entrenamiento quedó establecida en el notebook para ambos modelos. Esto coincide con la especificación del proyecto y con el material del curso (W2 y W4).

## Actualización 5

Fecha: 2026-10-13

### Cambios realizados

- Se incorporó la Sección 6 del proyecto al notebook principal.
- Se implementó una primera versión del Modelo A desde cero con NumPy.
- Se definió la arquitectura 3 → 3 → 3.
- Se programó el forward pass con activación sigmoide.
- Se incorporó la estructura de backpropagation siguiendo la regla de la cadena.
- Se dejó preparada la actualización de pesos con gradient descent por batch.

### Resultado

El notebook ya incluye la estructura funcional del Modelo A y su lógica básica de entrenamiento. Esto cumple con la intención de la Sección 6 del proyecto, pero aún no sustituye la etapa final de entrenamiento real, evaluación ni tuning.

## Estado actual frente a la especificación

Hasta este punto, el notebook cumple con las siguientes partes del proyecto:

- carga del dataset Jena Climate,
- selección de variables x, y, z,
- ventana temporal de 1500 pasos,
- limpieza y EDA,
- preparación del dataset supervisado,
- split temporal,
- normalización con MinMaxScaler,
- definición de sigmoid y MSE,
- estructura inicial del Modelo A.

Faltan todavía por completar, según la especificación del proyecto y del PDF:

- entrenar y validar Modelo A,
- implementar Modelo B en PyTorch,
- comparar A vs B con hiperparámetros,
- evaluar en test,
- generar resultados y visualizaciones comparativas,
- desarrollar la extensión multi-paso,
- redactar conclusiones finales.

## Nota

Este documento funciona como registro de avances y no como una afirmación de que el proyecto ya está terminado. La intención es reflejar con precisión lo que sí quedó implementado y lo que falta para cerrar la entrega final.
