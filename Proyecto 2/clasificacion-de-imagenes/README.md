# Proyecto 2 — CNN para clasificación de imágenes

**Integrantes:** Gerhard Castro · Lisa García · Sergio Gontardo · Andrés Cardozo · Zahed Chacour · José Flores  
**Materia:** IA:AA (AI:ML) INFO-02020 — 202715 · UCAB  
**Profesor:** Didi Ramsaran Chin  
**Entregable:** `Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb`

## Qué contiene el notebook

Un solo notebook, ejecutado de punta a punta:

- **Secciones 1-11:** proyecto completo con CIFAR-10 y la extensión; la **sección 12** contiene la declaración de uso de IA.
  - CIFAR-10: EDA, split, normalización, augmentación, convolución a mano en NumPy, MLP, CNN,
    C1–C3, evaluación en test, matriz de confusión, errores, filtros, mapas de activación, Grad-CAM
    y t-SNE.
  - Extensión: reentrenamiento de la misma arquitectura con **Bingsu/Gameplay_Images** (10 juegos,
    64×64), comparación desde cero vs. fine-tuning, olvido catastrófico, Grad-CAM y discusión de
    *domain shift*, atajos de interfaz y fuga por frames casi duplicados.
- **Sección 13:** anexo de demo para probar imágenes con los pesos ya entrenados, sin reentrenar y
  sin descargar datasets. Incluye CIFAR-10, videojuegos, imagen suelta e imágenes ajenas.

Cada bloque de código va precedido por una explicación de **qué hace**, **por qué importa** y **qué
mirar en el resultado**. Las conclusiones de la sección 11 se generan con las cifras reales.

## Estructura del repositorio

```
clasificacion-de-imagenes/
├── Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb
├── pesos/
│   ├── cnn_best.pt
│   ├── cnn_juegos.pt
│   └── cnn_juegos_finetune.pt
├── imagenes_ejemplo/
│   ├── cifar10/   (4 imágenes)
│   ├── juegos/    (4 imágenes)
│   └── ajenas/    (2 imágenes)
├── docs/
│   ├── P2_IAAA_202715.pdf
│   ├── P2_Especificaciones_Tecnicas.md
│   ├── P2_Esqueleto_Pseudocodigo.ipynb
│   └── RUNBOOK_REMOTO.md
├── README.md
├── README_ENTREGA.md
├── requirements.txt
├── requirements_demo.txt
├── preparar_entrega.py
└── .gitignore
```

`pesos/` e `imagenes_ejemplo/` se versionan para que el repositorio sea autocontenido. El ZIP de
entrega se genera aparte y está ignorado por `.gitignore`.

## Requisitos

- Python 3.12 (recomendado).
- Para **entrenar**: GPU NVIDIA con driver actualizado o CPU; PyTorch con CUDA si hay GPU.
- Para la **demo**: CPU es suficiente.
- ~6 GB libres para datos, caché y checkpoints (solo si vuelves a entrenar).

### Demo (sección 13)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements_demo.txt
```

### Entrenamiento completo

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip

# Instala PyTorch con CUDA usando el comando del selector oficial:
# https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
```

Verifica la GPU:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Cómo probar imágenes (demo, sin reentrenar)

1. Abre Jupyter **desde la carpeta que contiene `pesos/` e `imagenes_ejemplo/`**:
   ```powershell
   jupyter lab
   ```
2. Abre el notebook y ve a la **sección 13**.
3. **No ejecutes todo el notebook.** Ejecuta solo las celdas de la sección 13.
4. Copia tus imágenes en:
   ```
   imagenes_ejemplo/cifar10/
   imagenes_ejemplo/juegos/
   imagenes_ejemplo/ajenas/
   ```
5. Ejecuta la celda de la sección 13.6, 13.7 o 13.9 según corresponda. Verás la tabla con
   `Archivo`, `Real`, `Predicción`, `Confianza` y `Top-3`, más las figuras con Grad-CAM.
6. Para una imagen suelta, cambia `RUTA_IMAGEN_CIFAR` o `RUTA_IMAGEN_JUEGO` en la sección 13.8.

La sección 13 **no entrena**, **no descarga datasets** y funciona en CPU. El notebook ya tiene los
outputs de la demo; para verlos no hace falta ejecutar nada.

### Conjunto cerrado

Los modelos siempre responden una de sus 10 clases. Si la imagen no pertenece a ninguna, la
predicción se fuerza. El ejemplo incluido lo demuestra: las imágenes de `ajenas/` (un perro y un barco de
CIFAR-10) se clasifican como clases de videojuegos con confianza alta. El umbral `UMBRAL_NO_SE` (0.50) es solo una ayuda visual; no es un detector
de out-of-distribution.

## Entrenamiento (secciones 1–11)

Las secciones 1–11 **sí entrenan** y descargan los datasets (CIFAR-10 ~170 MB y Bingsu ~2,5 GiB).

Para ejecutar el notebook completo:

```powershell
jupyter nbconvert --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=-1 `
  "Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb"
```

Tiempo estimado:

| Equipo | CIFAR-10 (MLP + 3 CNNs) | Videojuegos (desde cero + fine-tuning) | Total |
|---|---|---|---|
| RTX 3060 | ~20–35 min | ~20–40 min | ~40–75 min |
| CPU (6–8 hilos) | ~3,5–4,5 h | ~50–90 min | ~4,5–6 h |

`ENTRENAR = True` está puesto para reproducir el entrenamiento desde cero. No lo ejecutes completo
para la demo: usa solo la sección 13.

## Generar el ZIP de entrega

Con el notebook ejecutado y los pesos en `pesos/`:

```powershell
python preparar_entrega.py
```

El script:

- Valida que el notebook tenga outputs, no tenga errores e incluya la sección 13.
- Valida los tres checkpoints.
- Copia el notebook único, `pesos/`, `imagenes_ejemplo/`, `README_ENTREGA.md` y
  `requirements_demo.txt`.
- Genera `Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626_Demo.zip`.

El ZIP queda fuera del repositorio (ignorado por `*.zip`).

## Documentos de referencia

En `docs/`:

- `P2_IAAA_202715.pdf`: enunciado del proyecto.
- `P2_Especificaciones_Tecnicas.md`: especificación técnica del equipo.
- `P2_Esqueleto_Pseudocodigo.ipynb`: esqueleto de pseudocódigo del profesor.
- `RUNBOOK_REMOTO.md`: notas de ejecución en la PC con GPU y SSH.

## Créditos y licencias

- **CIFAR-10:** Krizhevsky (2009), Universidad de Toronto.
  <https://www.cs.toronto.edu/~kriz/cifar.html>
- **Bingsu/Gameplay_Images:** 10.000 capturas de 10 videojuegos, licencia **CC-BY-4.0**.
  <https://huggingface.co/datasets/Bingsu/Gameplay_Images>
- **Grad-CAM:** Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization*, ICCV.

## Nota sobre los pesos

Los archivos de `pesos/` son el resultado del entrenamiento. **No los borres**: son lo que permite
que la sección 13 funcione sin reentrenar. Si necesitas volver a entrenar, usa las secciones 1–11
del notebook y vuelve a guardar los checkpoints.
