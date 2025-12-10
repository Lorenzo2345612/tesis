"""
ResNet34 Classification - Train, Test, and Export
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import sys
import os
import time
import contextlib


def _num_workers_default():
    try:
        cpu_count = os.cpu_count() or 9
        return min(8, max(4, cpu_count - 1))
    except Exception:
        return 8

def get_data_loaders(data_dir, batch_size=32, img_size=224, num_workers=None, device=None):
    transform_train = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    if num_workers is None:
        num_workers = _num_workers_default()

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=transform_train)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=transform_val)

    pin_memory = bool(device is not None and hasattr(device, 'type') and device.type == 'cuda')
    persistent = bool(num_workers and num_workers > 0)

    common_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    if num_workers and num_workers > 0:
        common_kwargs["prefetch_factor"] = 4  # Increased from 2 for faster loading

    train_loader = DataLoader(train_dataset, shuffle=True, **common_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **common_kwargs)

    return train_loader, val_loader, train_dataset.classes

def train():
    """Train ResNet34 classifier"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision('high')

    batch_size = 64
    
    train_loader, val_loader, classes = get_data_loaders(
        'unet_dataset', 
        batch_size=batch_size, 
        num_workers=None, 
        device=device
    )
    print(f"Classes: {classes}")
    print(f"Batch size: {batch_size}, Workers: {train_loader.num_workers}")

    model = models.resnet34(pretrained=True)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, len(classes))
    model = model.to(device)
    
    if device.type == 'cuda':
        model = model.to(memory_format=torch.channels_last)
        # Compile model for faster execution (PyTorch 2.0+)
        if hasattr(torch, 'compile'):
            model = torch.compile(model, mode='max-autotune')

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)

    best_acc = 0
    epochs = 20
    use_amp = (device.type == 'cuda')
    scaler = torch.amp.GradScaler(enabled=use_amp)
    autocast_ctx = torch.cuda.amp.autocast if use_amp else contextlib.nullcontext
    non_blocking = (device.type == 'cuda')

    for epoch in range(epochs):
        t0 = time.perf_counter()
        
        # Train
        model.train()
        train_loss, train_correct = 0, 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=non_blocking)
            if device.type == 'cuda':
                images = images.to(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=non_blocking)

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            train_loss += loss.item()
            train_correct += (outputs.argmax(1) == labels).sum().item()

        # Validate
        model.eval()
        val_loss, val_correct = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=non_blocking)
                if device.type == 'cuda':
                    images = images.to(memory_format=torch.channels_last)
                labels = labels.to(device, non_blocking=non_blocking)
                
                with autocast_ctx():
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                val_loss += loss.item()
                val_correct += (outputs.argmax(1) == labels).sum().item()

        train_acc = train_correct / len(train_loader.dataset)
        val_acc = val_correct / len(val_loader.dataset)

        scheduler.step(val_loss / max(1, len(val_loader)))

        epoch_time = time.perf_counter() - t0

        print(
            f"Epoch {epoch+1}/{epochs} - "
            f"Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}, "
            f"Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.4f} | "
            f"{epoch_time:.1f}s"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'unet_best.pth')
            print(f"  Saved best model (acc: {best_acc:.4f})")

    print(f"\nTraining complete! Best accuracy: {best_acc:.4f}")

def test(image_path, model_path='unet_best.pth'):
    """Test model on image"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    classes = ['AdvanceEnamel_Caries', 'EarlyStageEnamel_Caries', 'NoEnamel_Caries']

    model = models.resnet34(pretrained=True)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, len(classes))
    model = model.to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    from PIL import Image
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)[0]
        pred_idx = output.argmax(1).item()

    print(f"\nPredicted class: {classes[pred_idx]}")
    print(f"Confidence: {probs[pred_idx]:.4f}")
    for i, cls in enumerate(classes):
        print(f"  {cls}: {probs[i]:.4f}")

def export(model_path='unet_best.pth', output='unet_model.onnx'):
    """Export model to ONNX"""
    device = torch.device('cpu')

    model = models.resnet34(pretrained=True)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 3)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, dummy_input, output, input_names=['input'],
                      output_names=['output'], opset_version=11)
    print(f"Model exported to {output}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Train:  python unet_classifier.py train")
        print("  Test:   python unet_classifier.py test <image_path>")
        print("  Export: python unet_classifier.py export")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == 'train':
        train()
    elif cmd == 'test':
        if len(sys.argv) < 3:
            print("Error: Provide image path")
            sys.exit(1)
        test(sys.argv[2])
    elif cmd == 'export':
        export()
    else:
        print(f"Unknown command: {cmd}")