"""
Versión simplificada: augmentación de dataset de caries (1:2) usando constantes.

- No usa argparse ni parámetros por línea de comandos.
- Configuración ajustable mediante constantes en la sección CONFIG.
- Mantiene estructura de carpetas, nombres descriptivos y fases de augmentación.
"""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import albumentations as A
import cv2
import numpy as np

# =====================
# CONFIG
# =====================
SOURCE_DIR = Path("Caries_Dataset")         # Carpeta origen
DEST_DIR = Path("dataset_augmented")        # Carpeta destino
IMAGES_PER_ORIGINAL = 2                     # Relación 1:2
RANDOM_SEED = 42
OVERWRITE = False                           # Sobrescribir si existe
DRY_RUN = False                             # Solo mostrar sin escribir

# Rangos de transformaciones
ROTATION_DEG_MIN, ROTATION_DEG_MAX = 3.0, 20.0
ZOOM_MIN, ZOOM_MAX = -0.03, 0.03
BRIGHT_DELTA_MIN, BRIGHT_DELTA_MAX = 0.05, 0.15
CONTRAST_DELTA_MIN, CONTRAST_DELTA_MAX = 0.05, 0.20
SHIFT_PCT_MIN, SHIFT_PCT_MAX = 0.01, 0.03

# Extensiones de imagen soportadas
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# =====================
# Funciones auxiliares
# =====================
def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_image_cv2(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {path}")
    return img


def save_image_cv2(img: np.ndarray, path: Path, quality: int = 95) -> None:
    ensure_dir(path.parent)
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        cv2.imwrite(str(path), img)


def sample_nonzero_uniform(a: float, b: float, min_abs: float = 1e-6) -> float:
    assert a < 0 < b
    for _ in range(100):
        x = random.uniform(a, b)
        if abs(x) >= min_abs:
            return x
    return a if abs(a) >= min_abs else b


def apply_transform(img: np.ndarray, transform: A.BasicTransform) -> np.ndarray:
    return A.Compose([transform])(image=img)["image"]


# =====================
# Transformaciones
# =====================
def rotation_cv(img: np.ndarray, degrees: float) -> np.ndarray:
    t = A.Affine(rotate=degrees, fit_output=False,
                 interpolation=cv2.INTER_CUBIC, border_mode=cv2.BORDER_REFLECT_101, p=1.0)
    return apply_transform(img, t)


def zoom_cv(img: np.ndarray, zoom_delta: float) -> np.ndarray:
    factor = 1.0 + zoom_delta
    t = A.Affine(scale=(factor, factor), fit_output=False,
                 interpolation=cv2.INTER_CUBIC, border_mode=cv2.BORDER_REFLECT_101, p=1.0)
    return apply_transform(img, t)


def adjust_brightness_cv(img: np.ndarray, delta: float, sign: int) -> np.ndarray:
    factor = 1.0 + sign * delta
    t = A.ColorJitter(brightness=(factor, factor), contrast=0, saturation=0, hue=0, p=1.0)
    return apply_transform(img, t)


def adjust_contrast_cv(img: np.ndarray, delta: float, sign: int) -> np.ndarray:
    factor = 1.0 + sign * delta
    t = A.ColorJitter(brightness=0, contrast=(factor, factor), saturation=0, hue=0, p=1.0)
    return apply_transform(img, t)


def shift_cv(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    h, w = img.shape[:2]
    tx_pct = dx / float(w) if w > 0 else 0.0
    ty_pct = dy / float(h) if h > 0 else 0.0
    t = A.Affine(translate_percent={"x": tx_pct, "y": ty_pct},
                 interpolation=cv2.INTER_CUBIC, border_mode=cv2.BORDER_REFLECT_101, p=1.0)
    return apply_transform(img, t)


def flip_h_cv(img: np.ndarray) -> np.ndarray:
    return apply_transform(img, A.HorizontalFlip(p=1.0))


def flip_v_cv(img: np.ndarray) -> np.ndarray:
    return apply_transform(img, A.VerticalFlip(p=1.0))


@dataclass
class AugmentedImage:
    image: np.ndarray
    suffix: str


def choose_two_distinct_phases() -> List[str]:
    return random.sample(["size", "color", "position"], 2)


def augment_size(img: np.ndarray) -> AugmentedImage:
    """Aplica rotación o zoom."""
    if random.random() < 0.5:
        deg = sample_nonzero_uniform(ROTATION_DEG_MIN, ROTATION_DEG_MAX)
        sign = random.choice([-1, 1])
        out = rotation_cv(img, sign * deg)
        suffix = f"rotation{sign:+d}{abs(deg):.0f}deg".replace("+", "+").replace("-", "-")
    else:
        z = sample_nonzero_uniform(ZOOM_MIN, ZOOM_MAX)
        out = zoom_cv(img, z)
        suffix = f"zoom{'+ ' if z>0 else '- '}{abs(z)*100:.1f}p".replace(" ", "")
    return AugmentedImage(out, suffix)


def augment_color(img: np.ndarray) -> AugmentedImage:
    """Aplica cambio de brillo o contraste."""
    if random.random() < 0.5:
        delta = sample_nonzero_uniform(BRIGHT_DELTA_MIN, BRIGHT_DELTA_MAX)
        sign = random.choice([-1, 1])
        out = adjust_brightness_cv(img, delta, sign)
        suffix = f"bright{'+ ' if sign>0 else '- '}{delta:.2f}".replace(" ", "")
    else:
        delta = sample_nonzero_uniform(CONTRAST_DELTA_MIN, CONTRAST_DELTA_MAX)
        sign = random.choice([-1, 1])
        out = adjust_contrast_cv(img, delta, sign)
        suffix = f"contrast{'+ ' if sign>0 else '- '}{delta:.2f}".replace(" ", "")
    return AugmentedImage(out, suffix)


def augment_position(img: np.ndarray, h: int, w: int) -> AugmentedImage:
    """Aplica desplazamiento o flips."""
    if random.random() < 0.5:
        pct = sample_nonzero_uniform(SHIFT_PCT_MIN, SHIFT_PCT_MAX)
        sign = random.choice([-1, 1])
        axis = random.choice(["H", "V"])
        dx = int(round(sign * pct * w)) if axis == "H" else 0
        dy = int(round(sign * pct * h)) if axis == "V" else 0
        out = shift_cv(img, dx, dy)
        suffix = f"shift{axis}{'+ ' if sign>0 else '- '}{pct*100:.1f}p".replace(" ", "")
        return AugmentedImage(out, suffix)
    else:
        if random.random() < 0.5:
            return AugmentedImage(flip_h_cv(img), "fliph")
        else:
            return AugmentedImage(flip_v_cv(img), "flipv")


def make_augmentation(img: np.ndarray, phase: str) -> AugmentedImage:
    """Selecciona la fase y aplica la augmentación correspondiente."""
    h, w = img.shape[:2]

    if phase == "size":
        return augment_size(img)
    elif phase == "color":
        return augment_color(img)
    elif phase == "position":
        return augment_position(img, h, w)
    else:
        raise ValueError(f"Fase desconocida: {phase}")


def iter_images(root: Path) -> Iterable[Path]:
    for p in root.rglob("*"):
        if p.is_file() and is_image_file(p):
            yield p


def process_image(src_path: Path, dst_dir: Path) -> int:
    written = 0
    stem, ext = src_path.stem, src_path.suffix
    img = load_image_cv2(src_path)

    # Guardar original
    original_out = dst_dir / f"{stem}_original{ext}"
    if OVERWRITE or not original_out.exists():
        save_image_cv2(img, original_out)
        written += 1

    # Generar 2 aumentaciones
    phases = choose_two_distinct_phases()
    for phase in phases:
        aug = make_augmentation(img, phase)
        aug_out = dst_dir / f"{stem}_{aug.suffix}{ext}"
        if OVERWRITE or not aug_out.exists():
            save_image_cv2(aug.image, aug_out)
            written += 1
    return written


# =====================
# Ejecución principal
# =====================
def main():
    random.seed(RANDOM_SEED)

    if not SOURCE_DIR.exists():
        raise SystemExit(f"No se encontró el directorio fuente: {SOURCE_DIR}")

    print(f"Origen: {SOURCE_DIR.resolve()}")
    print(f"Destino: {DEST_DIR.resolve()}")
    print(f"Semilla: {RANDOM_SEED}")

    total_images = 0
    total_written = 0

    for src_img in iter_images(SOURCE_DIR):
        rel_dir = src_img.parent.relative_to(SOURCE_DIR)
        dst_dir = DEST_DIR / rel_dir
        total_images += 1
        total_written += process_image(src_img, dst_dir)

    print(f"Imágenes procesadas: {total_images}")
    print(f"Archivos escritos: {total_written}")


if __name__ == "__main__":
    main()
