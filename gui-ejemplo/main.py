"""
GUI para clasificaci�n de caries dentales con m�ltiples modelos
Eval�a im�genes con YOLOv8, MobileNetV2 y ResNet34 (UNet)
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
import os

# Clases de clasificaci�n
CLASSES = ['AdvanceEnamel_Caries', 'EarlyStageEnamel_Caries', 'NoEnamel_Caries']

# Mapeo de clases a nombres m�s amigables
CLASS_NAMES = {
    'AdvanceEnamel_Caries': 'Caries Avanzada',
    'EarlyStageEnamel_Caries': 'Caries Temprana',
    'NoEnamel_Caries': 'Sin Caries'
}

# Colores para cada clase
CLASS_COLORS = {
    'AdvanceEnamel_Caries': '#FF4444',      # Rojo
    'EarlyStageEnamel_Caries': '#FFAA00',  # Naranja
    'NoEnamel_Caries': '#44FF44'            # Verde
}


class CariesClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Clasificador de Caries Dentales - Multi-Modelo")
        self.root.geometry("1400x800")
        self.root.configure(bg='#f0f0f0')

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.models_loaded = False
        self.current_image_path = None
        self.true_class = None

        # Transformaci�n para las im�genes
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        self.setup_ui()
        self.load_models()

    def setup_ui(self):
        """Configura la interfaz de usuario"""
        # T�tulo
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill=tk.X, padx=0, pady=0)
        title_frame.pack_propagate(False)

        title_label = tk.Label(
            title_frame,
            text="Clasificador de Caries Dentales",
            font=('Helvetica', 24, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=20)

        # Bot�n para cargar imagen
        button_frame = tk.Frame(self.root, bg='#f0f0f0')
        button_frame.pack(pady=20)

        self.load_btn = tk.Button(
            button_frame,
            text="Cargar Imagen",
            command=self.load_image,
            font=('Helvetica', 14, 'bold'),
            bg='#3498db',
            fg='white',
            padx=30,
            pady=15,
            cursor='hand2',
            relief=tk.RAISED,
            bd=3
        )
        self.load_btn.pack(side=tk.LEFT, padx=10)

        # Indicador de estado del dispositivo
        device_text = f"Dispositivo: {self.device.type.upper()}"
        if self.device.type == 'cuda':
            device_text += f" ({torch.cuda.get_device_name(0)})"

        self.device_label = tk.Label(
            button_frame,
            text=device_text,
            font=('Helvetica', 10),
            bg='#f0f0f0',
            fg='#7f8c8d'
        )
        self.device_label.pack(side=tk.LEFT, padx=20)

        # Frame para las im�genes
        images_frame = tk.Frame(self.root, bg='#f0f0f0')
        images_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        # Configurar grid con 4 columnas
        for i in range(4):
            images_frame.grid_columnconfigure(i, weight=1, uniform='col')

        # Frame para imagen original
        self.original_frame = self.create_image_frame(
            images_frame, "Imagen Original", 0
        )

        # Frame para YOLOv8
        self.yolo_frame = self.create_image_frame(
            images_frame, "YOLOv8", 1
        )

        # Frame para MobileNetV2
        self.mobilenet_frame = self.create_image_frame(
            images_frame, "MobileNetV2", 2
        )

        # Frame para ResNet34 (UNet)
        self.unet_frame = self.create_image_frame(
            images_frame, "ResNet34", 3
        )

        # Frame para informaci�n adicional
        info_frame = tk.Frame(self.root, bg='#ecf0f1', relief=tk.RIDGE, bd=2)
        info_frame.pack(fill=tk.X, padx=20, pady=10)

        self.info_label = tk.Label(
            info_frame,
            text="Cargue una imagen para comenzar la clasificaci�n",
            font=('Helvetica', 11),
            bg='#ecf0f1',
            fg='#34495e',
            pady=15
        )
        self.info_label.pack()

    def create_image_frame(self, parent, title, col):
        """Crea un frame para mostrar imagen y predicci�n"""
        frame = tk.Frame(parent, bg='white', relief=tk.RIDGE, bd=2)
        frame.grid(row=0, column=col, padx=10, pady=10, sticky='nsew')

        # T�tulo
        title_label = tk.Label(
            frame,
            text=title,
            font=('Helvetica', 14, 'bold'),
            bg='white',
            fg='#2c3e50'
        )
        title_label.pack(pady=10)

        # Canvas para la imagen
        canvas = tk.Canvas(frame, width=300, height=300, bg='#ecf0f1', highlightthickness=0)
        canvas.pack(padx=10, pady=5)

        # Label para la predicci�n
        pred_label = tk.Label(
            frame,
            text="",
            font=('Helvetica', 12, 'bold'),
            bg='white',
            wraplength=280,
            justify=tk.CENTER
        )
        pred_label.pack(pady=10)

        # Label para probabilidades
        prob_label = tk.Label(
            frame,
            text="",
            font=('Helvetica', 9),
            bg='white',
            fg='#7f8c8d',
            wraplength=280,
            justify=tk.LEFT
        )
        prob_label.pack(pady=5)

        return {
            'frame': frame,
            'canvas': canvas,
            'pred_label': pred_label,
            'prob_label': prob_label
        }

    def remove_prefix(self, state_dict, prefix='_orig_mod.'):
        """Remueve el prefijo '_orig_mod.' de las claves del state_dict"""
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace(prefix, '')
            new_state_dict[new_key] = value
        return new_state_dict

    def load_models(self):
        """Carga los tres modelos"""
        try:
            self.info_label.config(text="Cargando modelos...")
            self.root.update()

            # Obtener el directorio del script
            script_dir = os.path.dirname(os.path.abspath(__file__))

            # Cargar YOLOv8
            yolo_path = os.path.join(script_dir, 'yolo_best.pt')
            self.yolo_model = YOLO(yolo_path)

            # Cargar MobileNetV2
            mobilenet_path = os.path.join(script_dir, 'mobilenet_best.pth')
            self.mobilenet_model = models.mobilenet_v2(pretrained=False)
            self.mobilenet_model.classifier[1] = nn.Linear(
                self.mobilenet_model.last_channel, len(CLASSES)
            )
            # Cargar state_dict y remover prefijo si existe
            state_dict = torch.load(mobilenet_path, map_location=self.device)
            state_dict = self.remove_prefix(state_dict)
            self.mobilenet_model.load_state_dict(state_dict)
            self.mobilenet_model = self.mobilenet_model.to(self.device)
            self.mobilenet_model.eval()

            # Cargar ResNet34 (UNet)
            unet_path = os.path.join(script_dir, 'unet_best.pth')
            self.unet_model = models.resnet34(pretrained=False)
            in_features = self.unet_model.fc.in_features
            self.unet_model.fc = nn.Linear(in_features, len(CLASSES))
            # Cargar state_dict y remover prefijo si existe
            state_dict = torch.load(unet_path, map_location=self.device)
            state_dict = self.remove_prefix(state_dict)
            self.unet_model.load_state_dict(state_dict)
            self.unet_model = self.unet_model.to(self.device)
            self.unet_model.eval()

            self.models_loaded = True
            self.info_label.config(
                text="Modelos cargados correctamente. Listo para clasificar.",
                fg='#27ae60'
            )

        except Exception as e:
            messagebox.showerror("Error", f"Error al cargar modelos:\n{str(e)}")
            self.info_label.config(
                text=f"Error al cargar modelos: {str(e)}",
                fg='#e74c3c'
            )

    def load_image(self):
        """Carga una imagen y realiza las predicciones"""
        if not self.models_loaded:
            messagebox.showwarning("Advertencia", "Los modelos a�n no est�n cargados")
            return

        file_path = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[
                ("Im�genes", "*.jpg *.jpeg *.png *.bmp"),
                ("Todos los archivos", "*.*")
            ]
        )

        if not file_path:
            return

        self.current_image_path = file_path

        # Intentar extraer la clase real del nombre del archivo o ruta
        self.true_class = self.extract_true_class(file_path)

        try:
            # Cargar y mostrar imagen original
            original_img = Image.open(file_path).convert('RGB')
            self.display_image(
                self.original_frame,
                original_img,
                self.true_class if self.true_class else "Clase desconocida"
            )

            # Realizar predicciones
            self.predict_with_yolo(file_path)
            self.predict_with_mobilenet(original_img)
            self.predict_with_unet(original_img)

            self.info_label.config(
                text=f"Clasificaci�n completada para: {os.path.basename(file_path)}",
                fg='#27ae60'
            )

        except Exception as e:
            messagebox.showerror("Error", f"Error al procesar imagen:\n{str(e)}")
            self.info_label.config(
                text=f"Error: {str(e)}",
                fg='#e74c3c'
            )

    def extract_true_class(self, file_path):
        """Extrae la clase real del nombre del archivo o ruta"""
        path_lower = file_path.lower()

        for class_name in CLASSES:
            if class_name.lower() in path_lower:
                return class_name

        # Intentar extraer de la carpeta padre
        parent_dir = os.path.basename(os.path.dirname(file_path))
        for class_name in CLASSES:
            if class_name.lower() in parent_dir.lower():
                return class_name

        return None

    def predict_with_yolo(self, image_path):
        """Realiza predicci�n con YOLOv8"""
        try:
            results = self.yolo_model.predict(image_path, verbose=False)
            result = results[0]
            probs = result.probs

            pred_class = result.names[probs.top1]
            confidence = probs.top1conf.item()

            # Cargar imagen para mostrar
            img = Image.open(image_path).convert('RGB')

            # Mostrar resultado
            self.display_image(
                self.yolo_frame,
                img,
                pred_class,
                confidence,
                probs_data=probs.data.cpu().numpy(),
                class_names=result.names
            )

        except Exception as e:
            self.yolo_frame['pred_label'].config(
                text=f"Error: {str(e)}",
                fg='#e74c3c'
            )

    def predict_with_mobilenet(self, image):
        """Realiza predicci�n con MobileNetV2"""
        try:
            # Preparar imagen
            img_tensor = self.transform(image).unsqueeze(0).to(self.device)

            # Predicci�n
            with torch.no_grad():
                output = self.mobilenet_model(img_tensor)
                probs = torch.softmax(output, dim=1)[0]
                pred_idx = output.argmax(1).item()

            pred_class = CLASSES[pred_idx]
            confidence = probs[pred_idx].item()

            # Mostrar resultado
            self.display_image(
                self.mobilenet_frame,
                image,
                pred_class,
                confidence,
                probs_data=probs.cpu().numpy(),
                class_names={i: CLASSES[i] for i in range(len(CLASSES))}
            )

        except Exception as e:
            self.mobilenet_frame['pred_label'].config(
                text=f"Error: {str(e)}",
                fg='#e74c3c'
            )

    def predict_with_unet(self, image):
        """Realiza predicci�n con ResNet34 (UNet)"""
        try:
            # Preparar imagen
            img_tensor = self.transform(image).unsqueeze(0).to(self.device)

            # Predicci�n
            with torch.no_grad():
                output = self.unet_model(img_tensor)
                probs = torch.softmax(output, dim=1)[0]
                pred_idx = output.argmax(1).item()

            pred_class = CLASSES[pred_idx]
            confidence = probs[pred_idx].item()

            # Mostrar resultado
            self.display_image(
                self.unet_frame,
                image,
                pred_class,
                confidence,
                probs_data=probs.cpu().numpy(),
                class_names={i: CLASSES[i] for i in range(len(CLASSES))}
            )

        except Exception as e:
            self.unet_frame['pred_label'].config(
                text=f"Error: {str(e)}",
                fg='#e74c3c'
            )

    def display_image(self, frame_dict, image, pred_class, confidence=None,
                     probs_data=None, class_names=None):
        """Muestra imagen con anotaci�n de clase"""
        # Redimensionar imagen
        img_display = image.copy()
        img_display.thumbnail((300, 300), Image.Resampling.LANCZOS)

        # A�adir anotaci�n de texto
        draw = ImageDraw.Draw(img_display)

        # Intentar usar una fuente m�s grande
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()

        # Determinar color seg�n la clase
        color = CLASS_COLORS.get(pred_class, '#3498db')

        # Dibujar texto en la imagen
        text = CLASS_NAMES.get(pred_class, pred_class)

        # Calcular posici�n del texto
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        # Fondo para el texto
        padding = 5
        draw.rectangle(
            [(5, 5), (text_width + padding * 2 + 5, text_height + padding * 2 + 5)],
            fill=color
        )
        draw.text((padding + 5, padding + 5), text, fill='white', font=font)

        # Convertir a PhotoImage
        photo = ImageTk.PhotoImage(img_display)

        # Mostrar en canvas
        canvas = frame_dict['canvas']
        canvas.delete("all")
        canvas.create_image(150, 150, image=photo)
        canvas.image = photo  # Mantener referencia

        # Actualizar etiqueta de predicci�n
        if confidence is not None:
            pred_text = f"{CLASS_NAMES.get(pred_class, pred_class)}\nConfianza: {confidence*100:.2f}%"

            # Determinar si es correcta (si conocemos la clase real)
            if self.true_class and pred_class == self.true_class:
                pred_text += "\n Correcto"
                pred_color = '#27ae60'
            elif self.true_class and pred_class != self.true_class:
                pred_text += "\n Incorrecto"
                pred_color = '#e74c3c'
            else:
                pred_color = color
        else:
            pred_text = CLASS_NAMES.get(pred_class, pred_class)
            pred_color = color

        frame_dict['pred_label'].config(text=pred_text, fg=pred_color)

        # Mostrar probabilidades
        if probs_data is not None and class_names is not None:
            prob_text = "Probabilidades:\n"
            for i, prob in enumerate(probs_data):
                class_name = class_names[i] if isinstance(class_names, dict) else class_names.get(i, f"Class {i}")
                friendly_name = CLASS_NAMES.get(class_name, class_name)
                prob_text += f"{friendly_name}: {prob*100:.1f}%\n"

            frame_dict['prob_label'].config(text=prob_text)


def main():
    root = tk.Tk()
    app = CariesClassifierGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
