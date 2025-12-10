"""
Script para redimensionar imágenes del dataset augmentado a un tamaño fijo.

- Lee imágenes de dataset_augmented
- Redimensiona a un tamaño constante
- Guarda en carpeta de salida (crea si no existe, limpia si existe)
- Mantiene estructura de carpetas
"""

import shutil
from pathlib import Path

import cv2
import numpy as np

# =====================
# CONFIG (ajustar aquí)
# =====================
SOURCE_DIR = Path("./dataset_splitted")        # Carpeta origen
OUTPUT_DIR = Path("unet_dataset")      # Carpeta destino
TARGET_WIDTH = 224                          # Ancho objetivo
TARGET_HEIGHT = 224                         # Alto objetivo

# Extensiones de imagen soportadas
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# =====================
# Funciones auxiliares
# =====================
def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def prepare_output_dir(path: Path) -> None:
    """Crea el directorio de salida. Si existe, elimina su contenido."""
    if path.exists():
        print(f"Limpiando directorio existente: {path}")
        shutil.rmtree(path)
    print(f"Creando directorio: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {path}")
    return img


def resize_image(img: np.ndarray, 
                width: int, height: int
    ) -> np.ndarray:
    """Redimensiona imagen usando interpolación 
    INTER_AREA para reducción de tamaño."""
    return cv2.resize(img, 
            (width, height), 
            interpolation=cv2.INTER_AREA
        )


def save_image(img: np.ndarray, path: Path, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        cv2.imwrite(str(path), img)


def iter_images(root: Path):
    """Itera sobre todas las imágenes en el directorio y subdirectorios."""
    for p in root.rglob("*"):
        if p.is_file() and is_image_file(p):
            yield p


def process_image(src_path: Path, src_root: Path, dst_root: Path) -> bool:
    """Procesa una imagen: carga, redimensiona y guarda."""
    try:
        # Mantener estructura de carpetas relativa
        rel_path = src_path.relative_to(src_root)
        dst_path = dst_root / rel_path

        # Cargar imagen
        img = load_image(src_path)

        # Redimensionar
        resized = resize_image(img, TARGET_WIDTH, TARGET_HEIGHT)

        # Guardar
        save_image(resized, dst_path)

        return True
    except Exception as e:
        print(f"Error procesando {src_path}: {e}")
        return False


# =====================
# Ejecución principal
# =====================
def main():
    if not SOURCE_DIR.exists():
        raise SystemExit(f"No se encontró el directorio fuente: {SOURCE_DIR}")

    print(f"Origen: {SOURCE_DIR.resolve()}")
    print(f"Destino: {OUTPUT_DIR.resolve()}")
    print(f"Tamaño objetivo: {TARGET_WIDTH}x{TARGET_HEIGHT}")
    print()

    # Preparar directorio de salida (crear o limpiar)
    prepare_output_dir(OUTPUT_DIR)
    print()

    # Procesar todas las imágenes
    total_images = 0
    successful = 0

    for src_img in iter_images(SOURCE_DIR):
        total_images += 1
        if process_image(src_img, SOURCE_DIR, OUTPUT_DIR):
            successful += 1
            if successful % 10 == 0:
                print(f"Procesadas: {successful}/{total_images}")

    print()
    print(f"Imágenes encontradas: {total_images}")
    print(f"Imágenes redimensionadas: {successful}")
    print(f"Errores: {total_images - successful}")


if __name__ == "__main__":
    main()
