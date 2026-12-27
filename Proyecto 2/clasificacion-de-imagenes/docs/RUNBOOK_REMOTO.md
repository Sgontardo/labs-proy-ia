# Runbook — ejecutar el entrenamiento en la PC con GPU

Este documento es para el equipo. No forma parte del ZIP de entrega.

## 1. Preparar la PC con GPU (una sola vez)

1. Driver NVIDIA actualizado. Verificar:
   ```powershell
   nvidia-smi
   ```
2. Python 3.12 instalado (64 bits).
3. OpenSSH Server activo:
   - Configuración → Aplicaciones → Características opcionales → Agregar una característica →
     **OpenSSH Server**.
   ```powershell
   Start-Service sshd
   Set-Service -Name sshd -StartupType Automatic
   ```
4. Firewall: permitir SSH **solo en la red privada**.
5. Evitar que la PC se suspenda durante la corrida:
   ```powershell
   powercfg /change standby-timeout-ac 0
   ```
6. Espacio libre: al menos 10 GB.
7. Obtener la IP local:
   ```powershell
   ipconfig
   ```
   Ejemplo: `192.168.1.50`.

## 2. Conectarse desde la PC del proyecto

Probar:
```powershell
Test-NetConnection 192.168.1.50 -Port 22
ssh usuario@192.168.1.50
```

### Opción recomendada: clave SSH

En la PC del proyecto:
```powershell
ssh-keygen -t ed25519 -f "$HOME\.ssh\id_ed25519_p2"
```

Copiar el contenido de `C:\Users\Sergio\.ssh\id_ed25519_p2.pub` al archivo
`C:\Users\usuario\.ssh\authorized_keys` de la PC con GPU (crear la carpeta `.ssh` si no existe).

Probar sin contraseña:
```powershell
ssh -i "$HOME\.ssh\id_ed25519_p2" usuario@192.168.1.50 "hostname"
```

> No compartas contraseñas por chat. La clave privada se queda en la PC del proyecto.

## 3. Copiar el proyecto

Usar una ruta **sin espacios** en la PC con GPU, por ejemplo `C:\proyecto_p2`.

Desde la PC del proyecto:
```powershell
scp -r `
  ".gitignore" `
  "requirements.txt" `
  "Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb" `
  "README_ENTREGA.md" `
  "requirements_demo.txt" `
  "usuario@192.168.1.50:C:/proyecto_p2/"
```

No copies `data/`, `pesos/`, `imagenes_ejemplo/` ni `.venv/`: se generan en la PC con GPU.

## 4. Crear el entorno en la PC con GPU

Por SSH:
```powershell
ssh usuario@192.168.1.50
cd C:\proyecto_p2
py -3.12 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
```

Instalar PyTorch con CUDA usando el comando del selector oficial
(<https://pytorch.org/get-started/locally/>). Ejemplo de forma:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

Luego:
```powershell
pip install numpy matplotlib seaborn scikit-learn tqdm jupyter nbformat ipykernel datasets
```

Verificar:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Debe imprimir `True` y `NVIDIA GeForce RTX 3060`.

## 5. Ejecutar el notebook

### Opción A: sesión SSH abierta

```powershell
cd C:\proyecto_p2
.\.venv\Scripts\python -m jupyter nbconvert `
  --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=-1 `
  "Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb"
```

Mantener la ventana abierta hasta que termine.

### Opción B: proceso separado (sobrevive a cortes de SSH)

```powershell
$py = "C:\proyecto_p2\.venv\Scripts\python.exe"
$nb = "C:\proyecto_p2\Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb"
$args = @("-u", "-m", "jupyter", "nbconvert",
          "--to", "notebook", "--execute", "--inplace",
          "--ExecutePreprocessor.timeout=-1", $nb)
Start-Process -FilePath $py -ArgumentList $args `
  -WorkingDirectory "C:\proyecto_p2" `
  -RedirectStandardOutput "C:\proyecto_p2\run.log" `
  -RedirectStandardError "C:\proyecto_p2\run.err" `
  -NoNewWindow
```

Revisar:
```powershell
Get-Process python | Select Id,CPU,StartTime
Get-Content C:\proyecto_p2\run.err -Tail 20
Get-Content C:\proyecto_p2\run.log -Tail 20
```

> `jupyter nbconvert` puede no mostrar progreso en el log hasta el final. Para ver el avance en
> vivo, usa Jupyter Lab remoto (`jupyter lab --ip=0.0.0.0 --port=8888 --no-browser`) o revisa el
> uso de GPU con `nvidia-smi`.

## 6. Copiar los resultados de vuelta

Desde la PC del proyecto:
```powershell
scp "usuario@192.168.1.50:C:/proyecto_p2/Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb" .
scp -r "usuario@192.168.1.50:C:/proyecto_p2/pesos" .
scp -r "usuario@192.168.1.50:C:/proyecto_p2/imagenes_ejemplo" .
```

Guardar una copia de seguridad:
```powershell
Copy-Item pesos pesos_backup -Recurse
```

## 7. Empaquetar la entrega

En la PC del proyecto:
```powershell
python preparar_entrega.py
```

El script valida el notebook ejecutado (con la sección 13 de demo) y copia el notebook único, los pesos y las imágenes. Genera:

```
Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626_Demo.zip
```

## 8. Checklist antes de entregar

- [ ] El notebook principal tiene outputs y **ningún** `output_type == "error"`.
- [ ] `pesos/cnn_best.pt` y `pesos/cnn_juegos.pt` existen y cargan.
- [ ] La **sección 13** del notebook muestra resultados con imágenes reales (no "NO LO SÉ" en todas).
- [ ] `imagenes_ejemplo/` tiene ejemplos de CIFAR-10 y videojuegos.
- [ ] El ZIP contiene el notebook único, `pesos/`, `imagenes_ejemplo/`, README y requirements.
- [ ] `pesos/` está respaldado en OneDrive/USB.
- [ ] La sección 12 (declaración de IA) está completa.

## 9. Problemas típicos

| Síntoma | Causa / solución |
|---|---|
| `torch.cuda.is_available() == False` | Se instaló el wheel de CPU. Desinstalar `torch torchvision` y reinstalar con el índice CUDA. |
| El notebook se queda en la descarga | CIFAR-10 (~170 MB) o Bingsu (~2,5 GiB). Revisar internet y espacio. |
| `module '__main__' has no attribute 'DatasetJuegos'` | `num_workers > 0` en Windows. El notebook ya usa `NUM_WORKERS = 0`. |
| Se corta el SSH | Usar la opción B (proceso separado) o Jupyter Lab remoto. |
| La PC se suspende | `powercfg /change standby-timeout-ac 0`. |
| Falta `cnn_juegos_finetune.pt` | Es opcional; la demo funciona con `cnn_best.pt` y `cnn_juegos.pt`. |
