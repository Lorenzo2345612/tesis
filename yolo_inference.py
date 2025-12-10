from ultralytics import YOLO
from pathlib import Path
import numpy as np
from PIL import Image


# Cargar el modelo entrenado
model_path = "runs/classify/train4/weights/last.pt"

def reshape_image(image, target_size=(240, 240)):
    """Redimensiona la imagen al tamaño objetivo."""
    img = Image.fromarray(image)
    img = img.resize(target_size)
    return np.array(img)

# Función simple para probar varias imágenes
def test_image(image_path):
    """Función simple para probar una imagen"""
    model = YOLO(model_path)

    image = reshape_image(np.array(Image.open(image_path).convert("RGB")))

    results = model.predict(image)
    result = results[0]
    
    probs = result.probs.data.tolist()
    class_names = model.names
    
    max_prob_idx = probs.index(max(probs))
    predicted_class = class_names[max_prob_idx]
    confidence = max(probs)
    
    print(f"Imagen: {image_path}")
    print(f"Predicción: {predicted_class} ({confidence*100:.1f}%)")
    return predicted_class, confidence

# Ejemplo de uso
if __name__ == "__main__":
    image_file = "./test2/test1.jpg"
    cls, confidence = test_image(image_file)
    print(f"Clase predicha: {cls}, Probabilidad: {confidence}")
