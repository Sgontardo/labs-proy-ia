# Entrega — Proyecto 2: CNN para clasificación de imágenes

**Integrantes:** Gerhard Castro · Lisa García · Sergio Gontardo · Andrés Cardozo · Zahed Chacour · José Flores  
**Materia:** IA:AA (AI:ML) INFO-02020 — 202715 · UCAB  
**Profesor:** Didi Ramsaran Chin

Este paquete contiene **un solo notebook ejecutado** con el proyecto completo y, al final, una
**sección 13 de demo** para probar imágenes con los modelos ya entrenados. También incluye los pesos
y las imágenes de ejemplo.

## Contenido

| Archivo / carpeta | Qué es |
|---|---|
| `Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb` | Notebook único: secciones 1–11 con el proyecto y los resultados, sección 12 con la declaración de IA y **sección 13** con la demo de inferencia. |
| `pesos/cnn_best.pt` | Modelo final de CIFAR-10 (10 clases, entrada 32×32). |
| `pesos/cnn_juegos.pt` | Modelo final de videojuegos (10 juegos, entrada 64×64). |
| `pesos/cnn_juegos_finetune.pt` | Modelo con fine-tuning desde CIFAR-10 (opcional, para comparar). |
| `imagenes_ejemplo/` | Imágenes de ejemplo de CIFAR-10, videojuegos y dos imágenes ajenas, con la clase en el nombre cuando corresponde. |
| `requirements_demo.txt` | Dependencias para ejecutar la sección 13 (demo). |
| `requirements.txt` | Dependencias para reproducir el entrenamiento completo. |

## Para la defensa / probar imágenes

> **Importante:** el notebook ya está ejecutado. Para ver los resultados **no hace falta ejecutar
> nada**. Para probar una imagen en vivo, ve directamente a la **sección 13** y ejecuta solo esas
> celdas. **No ejecutes todo el notebook**: las secciones 1–11 entrenan y tardan ~1 hora.

1. Descomprime el ZIP.
2. Instala Python 3.12 y crea un entorno:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements_demo.txt
   ```
3. Abre Jupyter **desde la carpeta que contiene `pesos/` e `imagenes_ejemplo/`**:
   ```powershell
   jupyter lab
   ```
4. Abre el notebook y ve a la **sección 13**.
5. Ejecuta las celdas de la 13 en orden. Debe aparecer:
   ```
   ✅ Modelo 'cifar10' cargado...
   ✅ Modelo 'juegos' cargado...
   ```
6. Para probar tus imágenes, cópialas en:
   ```
   imagenes_ejemplo/cifar10/
   imagenes_ejemplo/juegos/
   imagenes_ejemplo/ajenas/
   ```
   y vuelve a ejecutar la celda de la sección correspondiente (13.6, 13.7 o 13.9).
7. Para una imagen suelta, cambia `RUTA_IMAGEN_CIFAR` o `RUTA_IMAGEN_JUEGO` en la sección 13.8 y
   ejecuta la celda.

> La sección 13 funciona en **CPU**. No hace falta GPU para la demo.

## Qué hace cada modelo

- **CIFAR-10:** clasifica objetos en 10 clases (avión, automóvil, pájaro, gato, venado, perro, rana,
  caballo, barco, camión). Se entrenó con imágenes de 32×32; una foto grande se recorta y se reduce
  mucho, así que puede fallar en fotos reales.
- **Videojuegos:** clasifica capturas de 10 juegos (Among Us, Apex Legends, Fortnite, Forza Horizon,
  Free Fire, Genshin Impact, God of War, Minecraft, Roblox, Terraria). Se entrenó con el frame
  completo a 64×64.
- **Fine-tuning:** parte del modelo de CIFAR-10 y se ajusta con videojuegos. Sirve para comparar
  transferencia vs. entrenamiento desde cero.

## Conjunto cerrado: qué pasa con una imagen ajena

Los modelos son de **conjunto cerrado**: siempre responden una de sus 10 clases. Si la imagen no
pertenece a ninguna (una persona, una taza, un port?til, un juego que no está en la lista), la
predicción se fuerza a la clase más parecida.

- La demo muestra el **top-3** y la **confianza**.
- Si la confianza máxima es menor que `UMBRAL_NO_SE` (0.50 por defecto), la etiqueta se muestra como
  **“NO LO SÉ”**.
- Ese umbral **no es un detector de out-of-distribution**: una imagen ajena puede recibir confianza
  alta y una clase equivocada.
- El ejemplo incluido lo demuestra: las imágenes de `imagenes_ejemplo/ajenas/` se clasifican
  como clases de videojuegos con confianza alta. Es el caso típico de sobreconfianza en conjunto
  cerrado.
- Para desactivar el umbral, cambia `UMBRAL_NO_SE = None` en la sección 13.1.

## Secciones 1–11: proyecto y entrenamiento

El notebook conserva el proyecto completo:

- CIFAR-10: EDA, split, normalización, augmentación, convolución a mano, MLP, CNN, C1–C3,
  evaluación en test, matriz de confusión, errores, filtros, mapas de activación, Grad-CAM y t-SNE.
- Extensión: reentrenamiento de la misma arquitectura con **Bingsu/Gameplay_Images** (10 juegos,
  64×64), comparación desde cero vs. fine-tuning, Grad-CAM y discusión de *domain shift*, atajos de
  interfaz y fuga por frames casi duplicados.

Las secciones 1–11 **sí entrenan** y descargan los datasets (CIFAR-10 ~170 MB y Bingsu ~2,5 GiB).
No es necesario volver a ejecutarlas para la demo: los pesos ya están en `pesos/` y la sección 13
los carga.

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
