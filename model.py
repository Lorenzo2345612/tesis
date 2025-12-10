import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# ==========================
# 1️⃣ Configuración
# ==========================
device = "cuda" if torch.cuda.is_available() else "cpu"
num_classes = 3
batch_size = 32
epochs = 10
learning_rate = 0.001

# ==========================
# 2️⃣ Transformaciones
# ==========================
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(30),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ==========================
# 3️⃣ Cargar datasets
# ==========================
train_data = datasets.ImageFolder("dataset/train", transform=train_transform)
val_data   = datasets.ImageFolder("dataset/val", transform=val_test_transform)
test_data  = datasets.ImageFolder("dataset/test", transform=val_test_transform)

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_data, batch_size=batch_size)
test_loader  = DataLoader(test_data, batch_size=batch_size)

classes = train_data.classes
print("Clases:", classes)

# ==========================
# 4️⃣ Modelo (EfficientNet-B0)
# ==========================
model = models.efficientnet_b0(pretrained=True)

# Congelar todas las capas base
for param in model.parameters():
    param.requires_grad = False

# Cambiar la última capa para 3 clases
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

model = model.to(device)

# ==========================
# 5️⃣ Loss y Optimizer
# ==========================
# Class counts
class_counts = np.bincount(train_data.targets)
# Class weights
class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
class_weights = class_weights / class_weights.sum() * len(class_counts)


criterion = nn.CrossEntropyLoss(
    weight=class_weights.to(device)
)
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=learning_rate)

# ==========================
# 6️⃣ Entrenamiento y validación
# ==========================
for epoch in range(epochs):
    # ---- Entrenamiento ----
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    train_loss /= len(train_loader.dataset)
    train_acc = correct / total

    # ---- Validación ----
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_loss /= len(val_loader.dataset)
    val_acc = correct / total

    print(f"Epoch [{epoch+1}/{epochs}] "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

# ==========================
# 7️⃣ Evaluación final en test
# ==========================
model.eval()
y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

print("\n=== Reporte de clasificación ===")
print(classification_report(y_true, y_pred, target_names=classes))

print("\n=== Matriz de confusión ===")
print(confusion_matrix(y_true, y_pred))
