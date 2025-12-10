"""
Evaluación Completa de Modelos de Clasificación de Caries
==========================================================
Evalúa MobileNetV2, ResNet34 (unet), y YOLOv8 con métricas detalladas:
- Precision, Recall, F1-Score (One vs All)
- Especificidad
- ROC-AUC (One vs All)
- NPV (Negative Predictive Value)
- Matriz de Confusión
- Ejemplos de clasificaciones correctas e incorrectas

Autor: Script de evaluación
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
import os
from typing import Dict, Tuple, List
import json


def remove_prefix(state_dict, prefix='_orig_mod.'):
    # Remover el prefijo '_orig_mod.' de todas las claves
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace('_orig_mod.', '')
        new_state_dict[new_key] = value

    return new_state_dict


class ModelEvaluator:
    """Clase para evaluar modelos de clasificación"""

    def __init__(self, classes: List[str], output_dir: str):
        self.classes = classes
        self.n_classes = len(classes)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = output_dir

        # Crear directorio de salida
        os.makedirs(output_dir, exist_ok=True)

        print(f"Using device: {self.device}")
        print(f"Output directory: {output_dir}")

    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray) -> Dict:
        """
        Calcula todas las métricas solicitadas

        Args:
            y_true: Etiquetas verdaderas (1D array)
            y_pred: Predicciones (1D array)
            y_probs: Probabilidades para cada clase (2D array: [n_samples, n_classes])

        Returns:
            Diccionario con todas las métricas
        """
        # Matriz de confusión
        cm = confusion_matrix(y_true, y_pred)

        # Precision, Recall, F1-Score por clase
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )

        # Métricas promedio
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )

        # Especificidad y NPV por clase (One vs All)
        specificity = []
        npv = []

        for i in range(self.n_classes):
            # True Negatives, False Positives, False Negatives, True Positives
            tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
            fp = cm[:, i].sum() - cm[i, i]
            fn = cm[i, :].sum() - cm[i, i]
            tp = cm[i, i]

            # Especificidad = TN / (TN + FP)
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            specificity.append(spec)

            # NPV = TN / (TN + FN)
            npv_val = tn / (tn + fn) if (tn + fn) > 0 else 0
            npv.append(npv_val)

        # ROC-AUC (One vs All)
        roc_auc = []
        try:
            # One-hot encoding para y_true
            y_true_onehot = np.zeros((len(y_true), self.n_classes))
            y_true_onehot[np.arange(len(y_true)), y_true] = 1

            # Calcular ROC-AUC para cada clase
            for i in range(self.n_classes):
                auc = roc_auc_score(y_true_onehot[:, i], y_probs[:, i])
                roc_auc.append(auc)
        except Exception as e:
            print(f"Warning: No se pudo calcular ROC-AUC: {e}")
            roc_auc = [0.0] * self.n_classes

        # Organizar resultados
        metrics = {
            'confusion_matrix': cm.tolist(),
            'per_class': {},
            'macro_avg': {
                'precision': float(precision_macro),
                'recall': float(recall_macro),
                'f1_score': float(f1_macro),
                'specificity': float(np.mean(specificity)),
                'roc_auc': float(np.mean(roc_auc)),
                'npv': float(np.mean(npv))
            },
            'accuracy': float(np.sum(np.diag(cm)) / np.sum(cm))
        }

        # Métricas por clase
        for i, class_name in enumerate(self.classes):
            metrics['per_class'][class_name] = {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1_score': float(f1[i]),
                'specificity': float(specificity[i]),
                'roc_auc': float(roc_auc[i]),
                'npv': float(npv[i]),
                'support': int(support[i])
            }

        return metrics

    def plot_confusion_matrix(self, cm: np.ndarray, title: str, save_path: str):
        """Grafica y guarda la matriz de confusión"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.classes, yticklabels=self.classes)
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Matriz de confusión guardada en: {save_path}")

    def save_classification_examples(self, image_paths: List[str], y_true: np.ndarray,
                                     y_pred: np.ndarray, y_probs: np.ndarray):
        """Guarda ejemplos de clasificaciones correctas e incorrectas"""

        correct_indices = np.where(y_true == y_pred)[0]
        incorrect_indices = np.where(y_true != y_pred)[0]

        # Seleccionar hasta 10 ejemplos de cada tipo
        num_examples = min(10, len(correct_indices))
        num_errors = min(10, len(incorrect_indices))

        selected_correct = np.random.choice(correct_indices, size=num_examples, replace=False) if len(correct_indices) > 0 else []
        selected_incorrect = np.random.choice(incorrect_indices, size=num_errors, replace=False) if len(incorrect_indices) > 0 else []

        # Crear archivo de texto con ejemplos
        examples_file = os.path.join(self.output_dir, 'classification_examples.txt')

        with open(examples_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("EJEMPLOS DE CLASIFICACIÓN\n")
            f.write("="*80 + "\n\n")

            # Clasificaciones correctas
            f.write("CLASIFICACIONES CORRECTAS (10 ejemplos)\n")
            f.write("-"*80 + "\n\n")

            for idx, sample_idx in enumerate(selected_correct, 1):
                true_class = self.classes[y_true[sample_idx]]
                pred_class = self.classes[y_pred[sample_idx]]
                confidence = y_probs[sample_idx][y_pred[sample_idx]]
                image_path = image_paths[sample_idx] if sample_idx < len(image_paths) else "N/A"

                f.write(f"Ejemplo {idx}:\n")
                f.write(f"  Imagen:      {os.path.basename(image_path)}\n")
                f.write(f"  Ruta:        {image_path}\n")
                f.write(f"  Clase Real:  {true_class}\n")
                f.write(f"  Predicción:  {pred_class}\n")
                f.write(f"  Confianza:   {confidence:.4f}\n")
                f.write(f"  Probabilidades: {', '.join([f'{self.classes[i]}: {y_probs[sample_idx][i]:.4f}' for i in range(self.n_classes)])}\n")
                f.write("\n")

            # Clasificaciones incorrectas
            f.write("\n" + "="*80 + "\n")
            f.write("CLASIFICACIONES INCORRECTAS (10 ejemplos)\n")
            f.write("-"*80 + "\n\n")

            for idx, sample_idx in enumerate(selected_incorrect, 1):
                true_class = self.classes[y_true[sample_idx]]
                pred_class = self.classes[y_pred[sample_idx]]
                confidence = y_probs[sample_idx][y_pred[sample_idx]]
                image_path = image_paths[sample_idx] if sample_idx < len(image_paths) else "N/A"

                f.write(f"Error {idx}:\n")
                f.write(f"  Imagen:      {os.path.basename(image_path)}\n")
                f.write(f"  Ruta:        {image_path}\n")
                f.write(f"  Clase Real:  {true_class}\n")
                f.write(f"  Predicción:  {pred_class} (INCORRECTA)\n")
                f.write(f"  Confianza:   {confidence:.4f}\n")
                f.write(f"  Probabilidades: {', '.join([f'{self.classes[i]}: {y_probs[sample_idx][i]:.4f}' for i in range(self.n_classes)])}\n")
                f.write("\n")

            # Estadísticas generales
            f.write("\n" + "="*80 + "\n")
            f.write("ESTADÍSTICAS GENERALES\n")
            f.write("-"*80 + "\n")
            f.write(f"Total de imágenes evaluadas: {len(y_true)}\n")
            f.write(f"Clasificaciones correctas:   {len(correct_indices)} ({len(correct_indices)/len(y_true)*100:.2f}%)\n")
            f.write(f"Clasificaciones incorrectas: {len(incorrect_indices)} ({len(incorrect_indices)/len(y_true)*100:.2f}%)\n")
            f.write("="*80 + "\n")

        print(f"Ejemplos de clasificación guardados en: {examples_file}")

    def save_metrics_txt(self, metrics: Dict, model_name: str):
        """Guarda las métricas en un archivo de texto"""
        metrics_file = os.path.join(self.output_dir, 'metrics.txt')

        with open(metrics_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write(f"REPORTE DE MÉTRICAS - {model_name}\n")
            f.write("="*80 + "\n\n")

            f.write(f"Accuracy Global: {metrics['accuracy']:.4f}\n\n")

            f.write("-"*80 + "\n")
            f.write("MÉTRICAS PROMEDIO (Macro)\n")
            f.write("-"*80 + "\n")
            for metric_name, value in metrics['macro_avg'].items():
                f.write(f"  {metric_name.upper():15s}: {value:.4f}\n")

            f.write("\n" + "-"*80 + "\n")
            f.write("MÉTRICAS POR CLASE (One vs All)\n")
            f.write("-"*80 + "\n\n")

            for class_name, class_metrics in metrics['per_class'].items():
                f.write(f"Clase: {class_name}\n")
                f.write(f"  Support:      {class_metrics['support']}\n")
                f.write(f"  Precision:    {class_metrics['precision']:.4f}\n")
                f.write(f"  Recall:       {class_metrics['recall']:.4f}\n")
                f.write(f"  F1-Score:     {class_metrics['f1_score']:.4f}\n")
                f.write(f"  Specificity:  {class_metrics['specificity']:.4f}\n")
                f.write(f"  ROC-AUC:      {class_metrics['roc_auc']:.4f}\n")
                f.write(f"  NPV:          {class_metrics['npv']:.4f}\n\n")

            f.write("-"*80 + "\n")
            f.write("MATRIZ DE CONFUSIÓN\n")
            f.write("-"*80 + "\n\n")
            cm = np.array(metrics['confusion_matrix'])

            # Header
            header = "True\\Pred".ljust(25) + "".join([f"{cls[:15]:>15s}" for cls in self.classes])
            f.write(header + "\n")
            f.write("-" * len(header) + "\n")

            # Filas
            for i, class_name in enumerate(self.classes):
                row = f"{class_name[:25]:25s}" + "".join([f"{cm[i,j]:15d}" for j in range(len(self.classes))])
                f.write(row + "\n")

            f.write("\n" + "="*80 + "\n")

        print(f"Métricas guardadas en: {metrics_file}")


class MobileNetEvaluator(ModelEvaluator):
    """Evaluador para MobileNetV2"""

    def __init__(self, model_path: str, data_dir: str, classes: List[str], output_dir: str):
        super().__init__(classes, output_dir)
        self.model_path = model_path
        self.data_dir = data_dir
        self.model = self.load_model()

    def load_model(self):
        """Carga el modelo MobileNetV2"""
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = nn.Linear(model.last_channel, self.n_classes)
        
        # Cargar el estado con manejo del prefijo _orig_mod.
        state_dict = torch.load(self.model_path, map_location=self.device)
        
        # Remover el prefijo '_orig_mod.' si existe
        new_state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
        
        model.load_state_dict(new_state_dict)
        model = model.to(self.device)
        model.eval()
        print(f"MobileNetV2 cargado desde: {self.model_path}")
        return model

    def get_test_data(self):
        """Obtiene datos de test con rutas de imágenes"""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        test_dataset = datasets.ImageFolder(
            os.path.join(self.data_dir, 'test'),
            transform=transform
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0
        )

        return test_loader, test_dataset.imgs

    def evaluate(self) -> Dict:
        """Evalúa el modelo y retorna métricas"""
        test_loader, image_paths_with_labels = self.get_test_data()

        y_true = []
        y_pred = []
        y_probs = []
        image_paths = [img_path for img_path, _ in image_paths_with_labels]

        print("Evaluando MobileNetV2...")
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                preds = outputs.argmax(1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
                y_probs.extend(probs.cpu().numpy())

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_probs = np.array(y_probs)

        metrics = self.compute_metrics(y_true, y_pred, y_probs)

        # Guardar matriz de confusión
        cm = np.array(metrics['confusion_matrix'])
        cm_path = os.path.join(self.output_dir, 'confusion_matrix.png')
        self.plot_confusion_matrix(cm, 'MobileNetV2 - Confusion Matrix', cm_path)

        # Guardar ejemplos de clasificación
        self.save_classification_examples(image_paths, y_true, y_pred, y_probs)

        # Guardar métricas en txt
        self.save_metrics_txt(metrics, 'MobileNetV2')

        return metrics


class UNetEvaluator(ModelEvaluator):
    """Evaluador para UNet (unet_best.pth)"""

    def __init__(self, model_path: str, data_dir: str, classes: List[str], output_dir: str):
        super().__init__(classes, output_dir)
        self.model_path = model_path
        self.data_dir = data_dir
        self.model = self.load_model()

    def load_model(self):
        """Carga el modelo UNet (ResNet34 backbone)"""
        model = models.resnet34(pretrained=False)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, self.n_classes)
        state_dict = torch.load(self.model_path, map_location=self.device)
        state_dict = remove_prefix(state_dict, prefix='_orig_mod.')
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        model.eval()
        print(f"UNet cargado desde: {self.model_path}")
        return model

    def get_test_data(self):
        """Obtiene datos de test con rutas de imágenes"""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        test_dataset = datasets.ImageFolder(
            os.path.join(self.data_dir, 'test'),
            transform=transform
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0
        )

        return test_loader, test_dataset.imgs

    def evaluate(self) -> Dict:
        """Evalúa el modelo y retorna métricas"""
        test_loader, image_paths_with_labels = self.get_test_data()

        y_true = []
        y_pred = []
        y_probs = []
        image_paths = [img_path for img_path, _ in image_paths_with_labels]

        print("Evaluando UNet...")
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                preds = outputs.argmax(1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
                y_probs.extend(probs.cpu().numpy())

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_probs = np.array(y_probs)

        metrics = self.compute_metrics(y_true, y_pred, y_probs)

        # Guardar matriz de confusión
        cm = np.array(metrics['confusion_matrix'])
        cm_path = os.path.join(self.output_dir, 'confusion_matrix.png')
        self.plot_confusion_matrix(cm, 'UNet - Confusion Matrix', cm_path)

        # Guardar ejemplos de clasificación
        self.save_classification_examples(image_paths, y_true, y_pred, y_probs)

        # Guardar métricas en txt
        self.save_metrics_txt(metrics, 'UNet')

        return metrics


class YOLOv8Evaluator(ModelEvaluator):
    """Evaluador para YOLOv8"""

    def __init__(self, model_path: str, data_dir: str, classes: List[str], output_dir: str):
        super().__init__(classes, output_dir)
        self.model_path = model_path
        self.data_dir = data_dir
        self.model = self.load_model()

    def load_model(self):
        """Carga el modelo YOLOv8"""
        model = YOLO(self.model_path)
        print(f"YOLOv8 cargado desde: {self.model_path}")
        return model

    def get_test_images(self):
        """Obtiene lista de imágenes de test"""
        test_dir = os.path.join(self.data_dir, 'test')
        images = []
        labels = []

        for class_idx, class_name in enumerate(self.classes):
            class_dir = os.path.join(test_dir, class_name)
            if not os.path.exists(class_dir):
                continue

            for img_file in os.listdir(class_dir):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    images.append(os.path.join(class_dir, img_file))
                    labels.append(class_idx)

        return images, labels

    def evaluate(self) -> Dict:
        """Evalúa el modelo y retorna métricas"""
        image_paths, y_true = self.get_test_images()

        y_pred = []
        y_probs = []

        print(f"Evaluando YOLOv8 en {len(image_paths)} imágenes...")

        # Predecir en batch para mayor eficiencia
        results = self.model.predict(image_paths, verbose=False, stream=True)

        for result in results:
            probs = result.probs
            pred_idx = probs.top1
            prob_array = probs.data.cpu().numpy()

            y_pred.append(pred_idx)
            y_probs.append(prob_array)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_probs = np.array(y_probs)

        metrics = self.compute_metrics(y_true, y_pred, y_probs)

        # Guardar matriz de confusión
        cm = np.array(metrics['confusion_matrix'])
        cm_path = os.path.join(self.output_dir, 'confusion_matrix.png')
        self.plot_confusion_matrix(cm, 'YOLOv8 - Confusion Matrix', cm_path)

        # Guardar ejemplos de clasificación
        self.save_classification_examples(image_paths, y_true, y_pred, y_probs)

        # Guardar métricas en txt
        self.save_metrics_txt(metrics, 'YOLOv8')

        return metrics


def plot_comparison_charts(all_metrics: Dict, classes: List[str], output_dir: str):
    """Genera gráficas de comparación entre modelos"""

    charts_dir = os.path.join(output_dir, 'comparison_charts')
    os.makedirs(charts_dir, exist_ok=True)

    model_names = list(all_metrics.keys())
    metrics_to_compare = ['precision', 'recall', 'f1_score', 'specificity', 'roc_auc', 'npv']

    # Colores para cada modelo
    colors = {'MobileNetV2': '#FF6B6B', 'UNet': '#4ECDC4', 'YOLOv8': '#95E1D3'}

    # 1. Gráfica de barras agrupadas - Métricas Macro
    print("Generando gráfica de métricas macro...")
    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(len(metrics_to_compare) + 1)  # +1 para accuracy
    width = 0.25

    for i, model_name in enumerate(model_names):
        values = [all_metrics[model_name]['macro_avg'][m] for m in metrics_to_compare]
        values.append(all_metrics[model_name]['accuracy'])

        offset = width * (i - len(model_names)/2 + 0.5)
        bars = ax.bar(x + offset, values, width, label=model_name,
                     color=colors.get(model_name, f'C{i}'))

        # Añadir valores en las barras
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Métricas', fontsize=12, fontweight='bold')
    ax.set_ylabel('Valor', fontsize=12, fontweight='bold')
    ax.set_title('Comparación de Métricas Macro entre Modelos', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper().replace('_', ' ') for m in metrics_to_compare] + ['ACCURACY'],
                       rotation=45, ha='right')
    ax.legend(loc='lower right')
    ax.set_ylim([0, 1.1])
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(os.path.join(charts_dir, 'macro_metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Gráfica de radar/spider para métricas macro
    print("Generando gráfica de radar...")
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='polar')

    # Incluir accuracy en las métricas
    radar_metrics = metrics_to_compare + ['accuracy']
    angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))  # Cerrar el círculo

    for model_name in model_names:
        values = [all_metrics[model_name]['macro_avg'][m] for m in metrics_to_compare]
        values.append(all_metrics[model_name]['accuracy'])
        values = values + [values[0]]  # Cerrar el círculo

        ax.plot(angles, values, 'o-', linewidth=2, label=model_name,
               color=colors.get(model_name, None))
        ax.fill(angles, values, alpha=0.15, color=colors.get(model_name, None))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.upper().replace('_', '\n') for m in radar_metrics],
                       fontsize=10)
    ax.set_ylim([0, 1])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'])
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.set_title('Comparación Radar de Métricas Macro', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(charts_dir, 'radar_metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Gráficas por métrica comparando clases
    print("Generando gráficas por métrica...")
    for metric in metrics_to_compare:
        fig, ax = plt.subplots(figsize=(12, 7))

        x = np.arange(len(classes))
        width = 0.25

        for i, model_name in enumerate(model_names):
            values = [all_metrics[model_name]['per_class'][cls][metric] for cls in classes]
            offset = width * (i - len(model_names)/2 + 0.5)
            bars = ax.bar(x + offset, values, width, label=model_name,
                         color=colors.get(model_name, f'C{i}'))

            # Añadir valores en las barras
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)

        ax.set_xlabel('Clases', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric.upper().replace('_', ' '), fontsize=12, fontweight='bold')
        ax.set_title(f'Comparación de {metric.upper().replace("_", " ")} por Clase',
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([cls.replace('_', '\n') for cls in classes], fontsize=10)
        ax.legend()
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()
        plt.savefig(os.path.join(charts_dir, f'{metric}_by_class.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # 4. Gráficas por clase comparando todas las métricas
    print("Generando gráficas por clase...")
    for class_name in classes:
        fig, ax = plt.subplots(figsize=(12, 7))

        x = np.arange(len(metrics_to_compare))
        width = 0.25

        for i, model_name in enumerate(model_names):
            values = [all_metrics[model_name]['per_class'][class_name][m] for m in metrics_to_compare]
            offset = width * (i - len(model_names)/2 + 0.5)
            bars = ax.bar(x + offset, values, width, label=model_name,
                         color=colors.get(model_name, f'C{i}'))

            # Añadir valores en las barras
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('Métricas', fontsize=12, fontweight='bold')
        ax.set_ylabel('Valor', fontsize=12, fontweight='bold')
        ax.set_title(f'Comparación de Métricas para {class_name.replace("_", " ")}',
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper().replace('_', '\n') for m in metrics_to_compare], fontsize=10)
        ax.legend()
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()
        safe_class_name = class_name.replace('_', '').replace(' ', '_')
        plt.savefig(os.path.join(charts_dir, f'metrics_for_{safe_class_name}.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    # 5. Heatmap de métricas por modelo y clase
    print("Generando heatmaps...")
    for metric in metrics_to_compare:
        fig, ax = plt.subplots(figsize=(10, 6))

        # Crear matriz de datos
        data = np.zeros((len(model_names), len(classes)))
        for i, model_name in enumerate(model_names):
            for j, class_name in enumerate(classes):
                data[i, j] = all_metrics[model_name]['per_class'][class_name][metric]

        im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

        # Configurar ejes
        ax.set_xticks(np.arange(len(classes)))
        ax.set_yticks(np.arange(len(model_names)))
        ax.set_xticklabels([cls.replace('_', '\n') for cls in classes], fontsize=10)
        ax.set_yticklabels(model_names, fontsize=11)

        # Rotar etiquetas
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # Añadir valores en las celdas
        for i in range(len(model_names)):
            for j in range(len(classes)):
                ax.text(j, i, f'{data[i, j]:.3f}',
                       ha="center", va="center", color="black", fontsize=10, fontweight='bold')

        ax.set_title(f'Heatmap: {metric.upper().replace("_", " ")} por Modelo y Clase',
                    fontsize=14, fontweight='bold')

        # Barra de color
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Valor', rotation=270, labelpad=20, fontsize=11)

        plt.tight_layout()
        plt.savefig(os.path.join(charts_dir, f'heatmap_{metric}.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # 6. Gráfica de accuracy por modelo
    print("Generando gráfica de accuracy...")
    fig, ax = plt.subplots(figsize=(10, 7))

    accuracies = [all_metrics[model]['accuracy'] for model in model_names]
    bars = ax.bar(model_names, accuracies, color=[colors.get(m, f'C{i}') for i, m in enumerate(model_names)])

    # Añadir valores
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.4f}',
               ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Comparación de Accuracy entre Modelos', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.1])
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(os.path.join(charts_dir, 'accuracy_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n✓ Todas las gráficas guardadas en: {charts_dir}/")
    print(f"  - macro_metrics_comparison.png")
    print(f"  - radar_metrics_comparison.png")
    print(f"  - accuracy_comparison.png")
    print(f"  - [métrica]_by_class.png (6 archivos)")
    print(f"  - metrics_for_[clase].png (3 archivos)")
    print(f"  - heatmap_[métrica].png (6 archivos)")
    print(f"  Total: 19 gráficas generadas")


def save_comparison_txt(all_metrics: Dict, output_file: str):
    """Guarda comparación de modelos en archivo de texto"""

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("="*90 + "\n")
        f.write("COMPARACIÓN GENERAL DE MODELOS - CLASIFICACIÓN DE CARIES\n")
        f.write("="*90 + "\n\n")

        f.write("MÉTRICAS MACRO PROMEDIO\n")
        f.write("-"*90 + "\n\n")

        # Header
        header = f"{'Metric':<20s}"
        for model_name in all_metrics.keys():
            header += f"{model_name:>20s}"
        f.write(header + "\n")
        f.write("-" * 90 + "\n")

        # Métricas a comparar
        metrics_to_compare = ['precision', 'recall', 'f1_score', 'specificity', 'roc_auc', 'npv']

        for metric in metrics_to_compare:
            row = f"{metric.upper():<20s}"
            for model_name, model_metrics in all_metrics.items():
                value = model_metrics['macro_avg'][metric]
                row += f"{value:>20.4f}"
            f.write(row + "\n")

        # Accuracy
        row = f"{'ACCURACY':<20s}"
        for model_name, model_metrics in all_metrics.items():
            value = model_metrics['accuracy']
            row += f"{value:>20.4f}"
        f.write(row + "\n")

        f.write("\n" + "="*90 + "\n\n")

        # Determinar mejor modelo por métrica
        f.write("MEJOR MODELO POR MÉTRICA\n")
        f.write("-"*90 + "\n\n")

        for metric in metrics_to_compare:
            best_model = max(all_metrics.items(),
                           key=lambda x: x[1]['macro_avg'][metric])
            f.write(f"{metric.upper():<20s}: {best_model[0]} ({best_model[1]['macro_avg'][metric]:.4f})\n")

        best_acc_model = max(all_metrics.items(),
                            key=lambda x: x[1]['accuracy'])
        f.write(f"{'ACCURACY':<20s}: {best_acc_model[0]} ({best_acc_model[1]['accuracy']:.4f})\n")

        f.write("\n" + "="*90 + "\n\n")

        # Detalles por modelo
        for model_name, model_metrics in all_metrics.items():
            f.write(f"DETALLES - {model_name}\n")
            f.write("-"*90 + "\n\n")

            f.write("Métricas por Clase:\n\n")
            for class_name, class_metrics in model_metrics['per_class'].items():
                f.write(f"  {class_name}:\n")
                f.write(f"    Support:      {class_metrics['support']}\n")
                f.write(f"    Precision:    {class_metrics['precision']:.4f}\n")
                f.write(f"    Recall:       {class_metrics['recall']:.4f}\n")
                f.write(f"    F1-Score:     {class_metrics['f1_score']:.4f}\n")
                f.write(f"    Specificity:  {class_metrics['specificity']:.4f}\n")
                f.write(f"    ROC-AUC:      {class_metrics['roc_auc']:.4f}\n")
                f.write(f"    NPV:          {class_metrics['npv']:.4f}\n\n")

            f.write("\n")

        f.write("="*90 + "\n")

    print(f"Comparación general guardada en: {output_file}")


def main():
    """Función principal"""
    print("="*70)
    print("EVALUACIÓN COMPLETA DE MODELOS DE CLASIFICACIÓN DE CARIES")
    print("="*70)

    # Configuración
    classes = ['AdvanceEnamel_Caries', 'EarlyStageEnamel_Caries', 'NoEnamel_Caries']

    # Crear directorio principal de resultados
    main_output_dir = 'evaluation_results'
    os.makedirs(main_output_dir, exist_ok=True)

    # Diccionario para almacenar todas las métricas
    all_metrics = {}

    # 1. Evaluar MobileNetV2
    print("\n[1/3] Evaluando MobileNetV2...")
    try:
        model_output_dir = os.path.join(main_output_dir, 'MobileNetV2')
        mobilenet_eval = MobileNetEvaluator(
            model_path='./mobilenet_results/mobilenet_best.pth',
            data_dir='mobilenet_dataset',
            classes=classes,
            output_dir=model_output_dir
        )
        mobilenet_metrics = mobilenet_eval.evaluate()
        all_metrics['MobileNetV2'] = mobilenet_metrics
        print(f"✓ MobileNetV2 evaluado. Resultados en: {model_output_dir}")
    except Exception as e:
        print(f"✗ Error evaluando MobileNetV2: {e}")
        import traceback
        traceback.print_exc()

    # 2. Evaluar UNet (unet_best.pth)
    print("\n[2/3] Evaluando UNet...")
    try:
        model_output_dir = os.path.join(main_output_dir, 'UNet')
        unet_eval = UNetEvaluator(
            model_path='./unet_results/unet_best.pth',
            data_dir='unet_dataset',
            classes=classes,
            output_dir=model_output_dir
        )
        unet_metrics = unet_eval.evaluate()
        all_metrics['UNet'] = unet_metrics
        print(f"✓ UNet evaluado. Resultados en: {model_output_dir}")
    except Exception as e:
        print(f"✗ Error evaluando UNet: {e}")
        import traceback
        traceback.print_exc()

    # 3. Evaluar YOLOv8
    print("\n[3/3] Evaluando YOLOv8...")
    try:
        model_output_dir = os.path.join(main_output_dir, 'YOLOv8')
        yolo_eval = YOLOv8Evaluator(
            model_path='./yolo_results/best.pt',
            data_dir='unet_dataset',
            classes=classes,
            output_dir=model_output_dir
        )
        yolo_metrics = yolo_eval.evaluate()
        all_metrics['YOLOv8'] = yolo_metrics
        print(f"✓ YOLOv8 evaluado. Resultados en: {model_output_dir}")
    except Exception as e:
        print(f"✗ Error evaluando YOLOv8: {e}")
        import traceback
        traceback.print_exc()

    # Guardar comparación general
    if len(all_metrics) > 0:
        print("\n" + "="*70)
        print("GENERANDO COMPARACIONES Y GRÁFICAS")
        print("="*70)

        comparison_file = os.path.join(main_output_dir, 'comparison_summary.txt')
        save_comparison_txt(all_metrics, comparison_file)

        # Generar gráficas de comparación
        print("\nGenerando gráficas comparativas...")
        plot_comparison_charts(all_metrics, classes, main_output_dir)

        # También guardar JSON con todos los resultados
        json_file = os.path.join(main_output_dir, 'all_metrics.json')
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(all_metrics, f, indent=2, ensure_ascii=False)
        print(f"\nMétricas completas guardadas en JSON: {json_file}")

    print("\n" + "="*70)
    print("EVALUACIÓN COMPLETADA")
    print("="*70)
    print(f"\nEstructura de resultados en: {main_output_dir}/")
    print("\nCada carpeta de modelo contiene:")
    print("  - confusion_matrix.png         (Visualización de la matriz)")
    print("  - metrics.txt                  (Todas las métricas del modelo)")
    print("  - classification_examples.txt  (10 correctas + 10 incorrectas)")
    print("\nArchivos de comparación general:")
    print("  - comparison_summary.txt       (Comparación entre todos los modelos)")
    print("  - all_metrics.json             (Todas las métricas en formato JSON)")
    print("\nCarpeta de gráficas comparativas (comparison_charts/):")
    print("  - macro_metrics_comparison.png (Barras de métricas macro)")
    print("  - radar_metrics_comparison.png (Gráfica radar de métricas)")
    print("  - accuracy_comparison.png      (Comparación de accuracy)")
    print("  - [métrica]_by_class.png       (6 gráficas: métrica por clase)")
    print("  - metrics_for_[clase].png      (3 gráficas: métricas por clase)")
    print("  - heatmap_[métrica].png        (6 heatmaps: métricas por modelo/clase)")
    print()


if __name__ == "__main__":
    main()
