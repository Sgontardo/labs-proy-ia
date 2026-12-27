"""Prepara el ZIP de entrega con el notebook ejecutado y su sección 13 de demo.

Uso:
    python preparar_entrega.py

Requiere que el notebook principal ya se haya ejecutado, que incluya la
sección 13 de demo y que existan los checkpoints finales en pesos/.
"""

import json
import shutil
import zipfile
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

NOMBRE_NB = "Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626.ipynb"
NOMBRE_ZIP = "Castro_Garcia_Gontardo_Cardozo_Chacour_Flores_IAAA_P2_202626_Demo.zip"
ENTREGA = Path("entrega")
PESOS = Path("pesos")
EJEMPLOS = Path("imagenes_ejemplo")
PERMITIR_SIN_OUTPUTS = False

CHECKPOINTS = [
    ("cnn_best.pt", "CIFAR-10", True),
    ("cnn_juegos.pt", "Videojuegos", True),
    ("cnn_juegos_finetune.pt", "Videojuegos (fine-tuning)", False),
]


def validar_notebook_principal():
    ruta = Path(NOMBRE_NB)
    if not ruta.exists():
        print(f"[ERROR] No existe {ruta}")
        return False
    nb = json.loads(ruta.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    outputs = sum(len(c.get("outputs", [])) for c in code_cells)
    errores = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                errores.append((i, o.get("ename"), o.get("evalue")))
    print(f"Notebook principal: {len(code_cells)} celdas de código, "
          f"{outputs} outputs, {len(errores)} errores.")
    tiene_demo = any(
        "Demo de inferencia" in "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "markdown"
    )
    print("Sección 13 (demo):", "sí" if tiene_demo else "NO")
    if not tiene_demo:
        print("[WARN] El notebook no tiene la sección 13 de demo.")
    if errores:
        print("[ERROR] Hay errores en el notebook principal:")
        for i, ename, evalue in errores:
            print(f"   celda {i}: {ename}: {evalue}")
        return False
    if outputs == 0:
        print("[ERROR] El notebook principal no tiene outputs. "
              "Ejecútalo antes de la entrega final.")
        if not PERMITIR_SIN_OUTPUTS:
            return False
    return True


def validar_checkpoint(nombre, descripcion, requerido):
    ruta = PESOS / nombre
    if not ruta.exists():
        if requerido:
            print(f"[ERROR] Falta {ruta} ({descripcion})")
            return False
        print(f"[INFO]  Opcional no encontrado: {ruta} ({descripcion})")
        return True
    if torch is None:
        print(f"[WARN]  torch no está instalado; no se pudo validar {ruta.name}")
        return True
    contenido = torch.load(ruta, map_location="cpu", weights_only=True)
    faltan = [k for k in ("estado", "clases", "media", "std", "tamano")
              if k not in contenido]
    if faltan:
        print(f"[WARN]  {ruta.name} no tiene {faltan}; la demo podría fallar.")
    clases = contenido.get("clases", [])
    print(f"[OK] {ruta.name}: {len(clases)} clases, tamano={contenido.get('tamano')}, "
          f"val_acc={contenido.get('val_acc')}")
    return True


def copiar_archivo(origen, destino):
    if not origen.exists():
        print(f"[WARN]  No existe {origen}; se omite.")
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    if origen.is_dir():
        shutil.copytree(origen, destino, dirs_exist_ok=True)
    else:
        shutil.copy2(origen, destino)
    print(f"   copiado: {origen} -> {destino}")


def crear_zip():
    ruta_zip = Path(NOMBRE_ZIP)
    if ruta_zip.exists():
        ruta_zip.unlink()
    shutil.make_archive(
        str(ruta_zip.with_suffix("")), "zip", root_dir=str(ENTREGA)
    )
    tam_mb = ruta_zip.stat().st_size / (1024 * 1024)
    print(f"\n[ZIP] ZIP creado: {ruta_zip} ({tam_mb:.2f} MB)")
    with zipfile.ZipFile(ruta_zip) as z:
        print("Contenido:")
        for info in z.infolist():
            print(f"   {info.filename} ({info.file_size / 1024:.1f} KB)")


def main():
    print("=" * 70)
    print("PREPARAR ENTREGA - Proyecto 2")
    print("=" * 70)

    if not validar_notebook_principal():
        raise SystemExit("Corrige el notebook principal antes de empaquetar.")

    for nombre, desc, req in CHECKPOINTS:
        if not validar_checkpoint(nombre, desc, req):
            raise SystemExit("Faltan checkpoints requeridos.")

    if ENTREGA.exists():
        shutil.rmtree(ENTREGA)
    ENTREGA.mkdir()

    print("\nCopiando archivos...")
    copiar_archivo(Path(NOMBRE_NB), ENTREGA / NOMBRE_NB)

    (ENTREGA / "pesos").mkdir(exist_ok=True)
    for nombre, _, req in CHECKPOINTS:
        origen = PESOS / nombre
        if origen.exists():
            copiar_archivo(origen, ENTREGA / "pesos" / nombre)
        elif req:
            raise SystemExit(f"Falta {origen}")

    if EJEMPLOS.exists():
        copiar_archivo(EJEMPLOS, ENTREGA / "imagenes_ejemplo")
    else:
        print(f"[WARN]  No existe {EJEMPLOS}; el ZIP no tendrá imágenes de ejemplo.")

    crear_zip()
    print("\nListo. Revisa el ZIP antes de subirlo.")


if __name__ == "__main__":
    main()
