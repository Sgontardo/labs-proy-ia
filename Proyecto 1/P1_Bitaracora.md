# Proyecto 1 — Bitácora (registro único del proyecto)

**Materia:** IA:AA (AI:ML) INFO-02020 — 202715
**Institución:** UCAB, Escuela de Ingeniería de Software
**Profesor:** Didi Ramsaran Chin
**Entrega:** 17 de octubre de 2026, 23:59 (GMT-4)
**Archivo entregable:** `Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P1_202626.ipynb`
**Equipo (6):** Gerhard Castro, Lisa García, Sergio Gontardo, Andrés Cardozo, Zahed Chacour, José Flores

> Este es el **único** documento de bitácora del proyecto. Fusiona el registro de avances anterior y
> deja constancia de lo implementado, lo pendiente, las decisiones técnicas y los resultados.
> La fuente de verdad técnica sigue siendo `P1_Especificaciones_Tecnicas.md`.

---

## 1. Estado general

| Área | Estado |
|------|--------|
| Dataset (Opción B: Jena Climate) y variables `x, y, z` | ✅ Implementado |
| Ventana continua de 1500 pasos | ✅ Implementado |
| EDA, limpieza y tratamiento de faltantes | ✅ Implementado |
| Dataset supervisado `t → t+1` + split temporal | ✅ Implementado |
| Escalado `MinMaxScaler` (fit solo con train) | ✅ Implementado |
| Sigmoide + pérdida MSE | ✅ Implementado |
| Modelo A (3→3→3, NumPy, backprop derivado) | ✅ Implementado y verificado |
| Modelo B (3→16→3, PyTorch) | ✅ Implementado |
| Tuning de hiperparámetros (épocas y learning rate) | ✅ Implementado |
| Evaluación final en test (MSE/MAE/R²) | ✅ Implementado |
| Visualizaciones (sistema y predicciones) | ✅ Implementado |
| Extensión: rollout multi-paso + baseline lineal | ✅ Implementado |
| Conclusiones | ✅ Completadas con cifras reales |
| Ejecución de punta a punta del notebook | ✅ Ejecutado, 0 errores, 11 gráficas |
| Declaración de uso de IA | ⏳ Pendiente (se deja para el final, según indicación) |
| Preparación de la defensa | ⏳ Pendiente |

---

## 2. Implementado en detalle (secciones del notebook)

- **Sección 0.** Setup de librerías y semilla (`SEED = 42`) para reproducibilidad.
- **Sección 1.** Descripción del sistema y del problema (pipeline W2 slide 17).
- **Secciones 2–3.** Descarga/carga de Jena Climate, selección de `T (degC)`, `p (mbar)`, `rh (%)` y recorte de 1500 pasos.
- **Sección 4.** EDA (NaN, duplicados, tipos, `describe`, correlaciones), limpieza por interpolación, dataset supervisado
  (`1499` pares), split cronológico 70/15/15 y `MinMaxScaler` ajustado solo con train.
- **Sección 5.** Sigmoide, su derivada y MSE, con verificación de estabilidad numérica.
- **Sección 6.** Modelo A desde cero (NumPy): forward, backprop y actualización por *batch gradient descent*.
- **Sección 7.** Visualización del sistema (series temporales y diagrama de fase 3D).
- **Sección 8.** Derivación matemática del backpropagation + verificación con diferencias finitas.
- **Sección 9.** Métricas (MSE/MAE/R²) y *baseline* de persistencia; aviso de extrapolación.
- **Sección 10.** Entrenamiento y búsqueda de hiperparámetros del Modelo A (+ nota validación vs test).
- **Sección 11.** Modelo B en PyTorch (3→16→3), mini-lotes y Adam, con su propia búsqueda.
- **Sección 12.** Comparación final en test + **12.1 Baseline lineal (OLS)**.
- **Sección 13.** Visualización de predicciones (series, real vs predicho, espacio de fase, histogramas de error).
- **Sección 14.** Extensión: rollout autoregresivo multi-paso (MLP y modelo lineal) vs persistencia.
- **Sección 15.** Resumen automático de resultados.
- **Sección 16.** Conclusiones.

---

## 3. Decisiones técnicas

- **Split temporal sin `shuffle`** (70/15/15): respeta la causalidad de la serie; un `KFold` aleatorio filtraría el futuro.
- **Hiperparámetros por validación; test usado una sola vez.** La clase resuelve la selección con validación y cross-validation
  (*W2 slides 16 y 26; W4 slide 19*) y ubica la validación dentro de *Optimization* (*W2 slide 17*); el test se reserva para la
  evaluación final de datos no vistos (*W2 slide 27*). Elegir con test sería optimista (*data leakage*).
- **Escalado solo con train** para evitar fuga de información; misma transformación aplicada a validación y test.
- **Extensión *model based* (*W1 slide 21*)**: se añade un baseline lineal (OLS), más explicable, para comprobar si el MLP
  aporta algo sobre un modelo simple.

---

## 4. Resultados de la ejecución (semilla 42)

Mejores hiperparámetros: **Modelo A:** lr = 1.0, 10000 épocas. **Modelo B:** lr = 0.01, 400 épocas.

MSE normalizado en test: **A = 0.0057**, **B = 0.0033**.

R² promedio en test (unidades originales):

| Modelo | R² promedio |
|--------|-------------|
| Persistencia | 0.9893 |
| Lineal (OLS) | **0.9897** |
| Modelo A (3-3-3) | −2.1820 |
| Modelo B (3-16-3) | −0.2584 |

Hallazgo clave: en test, el **71.2 %** de las etiquetas de **presión** salen del rango `[0, 1]` visto en train, por lo que la
sigmoide **satura y no puede extrapolar** (R² de presión: A = −8.48, B = −2.67). El **modelo lineal**, al ser no acotado,
extrapola y es el único que supera a la persistencia (R² = 0.9897 y mejor rollout).

Rollout (RMSE normalizado): a 1 h / 8 h → persistencia 0.315 / 1.292; A 0.736 / 1.648; B 0.726 / 2.355; lineal 0.312 / 1.193.
El modelo lineal supera a la persistencia en 46 de 48 horizontes (desde h = 3).

---

## 5. Pendiente

- **Declaración de uso de IA** (sección 16 del notebook): completar siguiendo la guía de *W1D1* (se dejó para el final).
- **Defensa (5 puntos):** preparar la explicación oral por integrante (backprop, split temporal, validación vs test, resultados).
- Revisar la redacción final y el nombre del archivo antes de entregar.

---

## 6. Registro de cambios

### Actualización 1 — 2026-10-13
- Revisión de la especificación técnica y del PDF.
- Se confirmó que faltaba la preparación del dataset supervisado (construcción, split, escalado).

### Actualización 2 — 2026-10-13
- Se incorporó la preparación del dataset supervisado al notebook: relación `(x_t,y_t,z_t) → (x_t+1,y_t+1,z_t+1)`,
  1499 pares, split cronológico 70/15/15 y `MinMaxScaler` (fit con train).

### Actualización 3 — 2026-10-13
- Se dejó documentada la lógica de trabajo por secciones y que todo va en un solo `.ipynb`.

### Actualización 4 — 2026-10-13
- Se agregó la Sección 5: sigmoide, su derivada y MSE, con verificación numérica.

### Actualización 5 — 2026-10-13
- Se agregó la Sección 6: Modelo A (3→3→3) con forward, backprop y gradient descent por lote.

### Actualización 6 — 2026-10-14
- Se completaron Modelo B (PyTorch), tuning, comparación, evaluación en test y visualizaciones.
- Se añadió la extensión: rollout multi-paso **+ baseline lineal (OLS)** como extensión *model based*.
- Se añadió una nota explícita en la Sección 10 sobre por qué se elige con validación y no con test.
- Se ejecutó el notebook completo: 23 celdas de código, 0 errores, 11 gráficas.
- Se completaron las conclusiones con las cifras reales de la ejecución.
- Se centralizó la bitácora en este archivo único.
