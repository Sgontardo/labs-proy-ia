# Proyecto 1 — Especificaciones Técnicas
## Perceptrón Multicapa (Redes Neuronales Poco Profundas) para la predicción de sistemas no lineales / series temporales

**Materia:** IA:AA (AI:ML) INFO-02020 — 202715
**Institución:** UCAB, Escuela de Ingeniería de Software
**Profesor:** Didi Ramsaran Chin
**Entrega:** 17 de octubre de 2026, 23:59 (GMT-4)
**Archivo:** `Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P1_202626.ipynb`
**Equipo (6):** Castro, García, Gontardo, Cardozo, Chacour, Flores

> Este documento es la fuente de verdad técnica del proyecto. Sirve de contexto para que
> cada integrante entienda **qué** se construye, **por qué** y **cómo se conecta con las clases**.

---

## 1. Resumen del proyecto

Se construyen **dos perceptrones multicapa (MLP)** que aprenden a predecir el **siguiente paso**
de una serie temporal empírica no lineal: el **Jena Climate Dataset**.

Dado el estado del sistema en el tiempo `t`, definido por tres variables `(x, y, z)`, el modelo
debe predecir el estado en `t + 1`:

```
Entrada:  (x_t,  y_t,  z_t)
Etiqueta: (x_t+1, y_t+1, z_t+1)
```

| Modelo | Arquitectura | Implementación | Activación |
|--------|--------------|----------------|------------|
| **A** | 3 → **3** → 3 | Desde cero con NumPy (incluye backprop) | Sigmoide |
| **B** | 3 → **16** → 3 | Con librería: **PyTorch** | Sigmoide |

---

## 2. Alineación con el material del curso (W1–W4)

Todo lo que se aplica proviene de las presentaciones de clase:

| Semana / Diapositiva | Concepto de clase | Dónde se aplica |
|----------------------|-------------------|-----------------|
| **W1** (18–19) | Uso de IA en el curso | Reglas de trabajo del equipo |
| **W1** (21–22) | Criterios de extensión (model/content/complexity) | Sección 11 (extensión) |
| **W2** (8–11) | Matemática de ML: MSE, activaciones, gradient descent | Pérdida, sigmoide, optimización |
| **W2** (12) | Data handling y preprocesado | Sección 4 (EDA) |
| **W2** (16) | Generalización, over/underfitting, validación | Secciones 8–10 |
| **W2** (17) | **Pipeline de ML**: Preprocessing → Training → Optimization → Testing | Estructura del notebook |
| **W3** (3–5) | Perceptrón: forward pass, activación, aprendizaje = ajuste de pesos | Base conceptual del Modelo A |
| **W4** (6–8) | Arquitectura MLP (entrada/oculta/salida), feedforward | Sección 7 (Modelo A) |
| **W4** (9–16) | **Backpropagation**: regla de la cadena, Jacobiano, MSE | Derivación del Modelo A |
| **W4** (17) | Batch / Mini-batch / Stochastic GD | Entrenamiento A y B |
| **W4** (18) | Vanishing / exploding gradient | Sección de discusión |
| **W4** (19–20) | Entonación de hiperparámetros (validación, hand/random/Bayesian) | Sección 10 (tuning) |

---

## 3. Dataset: Jena Climate (Opción B)

- **Fuente:** Max Planck Institute for Biogeochemistry, Jena, Alemania.
- **Frecuencia:** cada 10 minutos.
- **Espejo de descarga (sin cuenta Kaggle):**
  `https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip`
- **Variables elegidas (3 continuas):**

| Símbolo | Columna del CSV | Unidad | Descripción |
|---------|-----------------|--------|-------------|
| `x` | `T (degC)` | °C | Temperatura del aire |
| `y` | `p (mbar)` | mbar | Presión atmosférica |
| `z` | `rh (%)` | % | Humedad relativa |

- **Recorte:** se toma una **secuencia continua de 1500 pasos** (sin mezclar). Parametrizable
  (`START_ROW`, `N_STEPS = 1500`).

> **Justificación de la elección de variables:** las tres tienen dinámica continua, escalas muy
> distintas (lo que obliga a normalizar) y una relación física entre sí (sistema atmosférico).

---

## 4. Preparación de datos (pipeline de W2 slide 17)

### 4.1 Exploración (EDA)
- Dimensiones, tipos, `describe()`, valores faltantes (`NaN`) y duplicados.
- Estadísticas y correlaciones; series temporales y diagrama de fase 3D.

### 4.2 Limpieza
- Tratar `NaN` (interpolación o eliminación justificada) y duplicados.
- Verificar continuidad temporal de la ventana elegida.

### 4.3 Dataset supervisado (t → t + 1)
```
X[i] = [x_t, y_t, z_t]
Y[i] = [x_t+1, y_t+1, z_t+1]    para i = 0 ... N-2
```
Con `N = 1500` puntos se obtienen `1499` pares.

### 4.4 Escalado (obligatorio)
La **sigmoide** devuelve valores en `(0, 1)`. Por eso se normaliza cada variable con
**MinMaxScaler** a `[0, 1]`, **ajustando el escalador solo con el conjunto de entrenamiento**
(evitar *data leakage*), y se aplica la misma transformación a validación y test.
Las predicciones se **des-escalan** antes de graficar/comparar.

### 4.5 Particiones (train / validation / test)
- **Split cronológico** (sin `shuffle`), porque son series temporales.
- Sugerido: 70% train / 15% validation / 15% test.
- Validación para **seleccionar hiperparámetros**; test solo para el **reporte final** (W2 slide 16).
- *Nota de defensa:* `KFold` aleatorio filtra el futuro; para series temporales se usa
  `TimeSeriesSplit` o un split cronológico.

---

## 5. Función de activación y de pérdida (W2 slides 9–10)

**Sigmoide:**
```
σ(z) = 1 / (1 + e^(−z))
σ'(z) = σ(z) · (1 − σ(z))
```
> Estabilidad numérica: usar `np.clip(z, -250, 250)` antes de `exp` (evita overflow).

**Pérdida (MSE):**
```
L = (1/N) · Σ ‖y_pred − y_real‖²
```

---

## 6. Modelo A — MLP desde cero (NumPy)

**Arquitectura:** 3 entradas → 3 ocultas (sigmoide) → 3 salidas (sigmoide).

### 6.1 Forward pass
Con `x ∈ R³`, `W1 ∈ R^(3×3)`, `b1 ∈ R³`, `W2 ∈ R^(3×3)`, `b2 ∈ R³`:
```
a1 = σ(W1 · x + b1)      # activaciones ocultas
ŷ  = σ(W2 · a1 + b2)     # salida
```

### 6.2 Backpropagation (W4 slides 9–16) — regla de la cadena
Sea `δ_out = (ŷ − y) ⊙ σ'(z2)` con `z2 = W2·a1 + b2`.

```
Gradientes de la capa de salida:
  ∂L/∂W2 = δ_out · a1ᵀ
  ∂L/∂b2 = δ_out

Propagación hacia la capa oculta:
  δ_hidden = (W2ᵀ · δ_out) ⊙ σ'(z1),   z1 = W1·x + b1

Gradientes de la capa oculta:
  ∂L/∂W1 = δ_hidden · xᵀ
  ∂L/∂b1 = δ_hidden
```

### 6.3 Actualización — Gradient Descent (Batch GD, W4 slide 17)
```
θ ← θ − η · ∂L/∂θ        (η = learning rate)
```
Se promedian los gradientes sobre **todo** el lote de entrenamiento por cada época.

> **Punto de defensa (W4 slide 18):** al multiplicar derivadas `< 1` de la sigmoide en redes
> profundas aparece el **desvanecimiento del gradiente**; aquí la red es superficial (1 capa oculta),
> por lo que el efecto es leve, pero debe mencionarse.

---

## 7. Modelo B — MLP en PyTorch

**Arquitectura:** 3 entradas → **16 ocultas** → 3 salidas, sigmoide.

Componentes:
```python
nn.Linear(3, 16) → nn.Sigmoid() → nn.Linear(16, 3) → nn.Sigmoid()
nn.MSELoss()
torch.optim.SGD / Adam
TensorDataset + DataLoader (mini-batch)
```
Diff-conceptual con el Modelo A: aquí el **autograd** calcula los gradientes (no se programan),
y el entrenamiento es por **mini-batch** (W4 slide 17). El resto del pipeline es idéntico para
que la comparación sea justa (mismos datos, split y escalado).

---

## 8. Entrenamiento y evaluación

- **Modelo A:** bucle de épocas con Batch GD; guardar **historial de pérdida** train/validación.
- **Modelo B:** bucle de épocas sobre `DataLoader`; mismo historial.
- **Métricas** (sobre datos escalados y des-escalados): MSE, MAE, R².
- **Curvas de pérdida** train vs validación para diagnosticar over/underfitting (W2 slide 16).

---

## 9. Entonación de hiperparámetros (W4 slides 19–20)

- Hiperparámetros a explorar: **épocas** y **learning rate** (exigidos por el proyecto).
- Método: búsqueda en rejilla/aleatoria sobre el conjunto de **validación** (W4 slide 20).
- Criterio de mejor modelo: **menor error de validación** y buena generalización a test.
- Comparación final **A vs B** con la mejor configuración de cada uno.

---

## 10. Extension (5 puntos) — Predicción multi-paso (rollout autoregresivo)

**Categoría:** extensión basada en complejidad/análisis (W1 slide 21).

En lugar de predecir solo `t+1`, se alimenta la predicción como nueva entrada para predecir
`t+2, t+3, ...`:
```
x̂_{t+1} = f(x_t)
x̂_{t+2} = f(x̂_{t+1})   # usa la predicción, no el dato real
...
```
Se mide cómo crece el error con el horizonte `h` (MSE vs h) y se discute el límite de
predictibilidad de un sistema no lineal/ruidoso.

---

## 11. Visualizaciones

1. Series temporales de `x, y, z` de la ventana de 1500 pasos.
2. Diagrama de fase / trayectoria 3D del sistema.
3. Dispersión real vs predicho (t+1) por variable.
4. Curvas de pérdida (train vs validación) por modelo.
5. Tabla comparativa A vs B (métricas y mejores hiperparámetros).
6. (Extensión) Curva MSE vs horizonte de predicción `h`.

---

## 12. Convenciones de código y notebook

- **Celdas Markdown** antes de cada sección, guiando al lector (exigido por el profesor).
- **Comentarios por bloque** explicando *qué* hace y *por qué*.
- Semilla fija (`SEED = 42`) para reproducibilidad.
- Referenciar las diapositivas del curso donde aplique (p. ej. `# W4 slide 17: batch GD`).
- Cada commit deja el notebook **ejecutable de punta a punta**.

---

## 13. Uso de IA en el curso (W1 slides 18–19) — reglas del equipo

- La IA se usa para **potenciar** el trabajo, no para reemplazar el entendimiento.
- **No** usar prompts del tipo "resuelve el proyecto".
- Todos deben poder **explicar** el código y su relación con el proyecto (defensa, W1 slide 22).
- El trabajo debe ser entendido y defendido por cada integrante.

---

## 14. División sugerida del trabajo (6 integrantes)

| Rol | Responsabilidad | Secciones |
|-----|-----------------|-----------|
| 1. Datos | Descarga, EDA, limpieza, escalado, splits | 3, 4 |
| 2. Modelo A (math) | Forward/backprop desde cero + derivación | 6 |
| 3. Modelo A (train) | Bucle de entrenamiento y métricas A | 8 |
| 4. Modelo B | Implementación PyTorch + mini-batch | 7 |
| 5. Tuning/Comparación | Búsqueda de hiperparámetros A vs B | 9 |
| 6. Extensión/Visualización | Multi-paso + gráficas + conclusiones | 10, 11 |

> Todos revisan y entienden el notebook completo para la defensa.

---

## 15. Referencias del curso

1. Ramsaran Chin, D. (2026). *W1 — Introduction to AI*. INFO-02020, UCAB.
2. Ramsaran Chin, D. (2026). *W2 — Introduction to Machine Learning*. INFO-02020, UCAB.
3. Ramsaran Chin, D. (2026). *W3 — The Perceptron*. INFO-02020, UCAB.
4. Ramsaran Chin, D. (2026). *W4 — The Perceptron & Multilayer Perceptron*. INFO-02020, UCAB.
5. Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*. O'Reilly.
6. Müller, A. & Guido, S. (2017). *Introduction to Machine Learning with Python*. O'Reilly.
