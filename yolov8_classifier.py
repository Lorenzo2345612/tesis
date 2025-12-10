"""
YOLOv8 Classification - Train, Test, and Export
Optimized for RTX A5000 (24GB VRAM, 9 vCPU) on RunPod
"""

from ultralytics import YOLO
import sys
import torch

def train():
    """Train YOLOv8 classifier"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    model = YOLO('yolov8n-cls.pt')
    model.train(
        data='yolov8cls_dataset',
        epochs=10,
        imgsz=224,
        batch=256,
        workers=8,
        cache=True,
        lr0=0.001,
        optimizer='Adam',
        device=device,
        amp=True,
        patience=10,
        save=True,
        verbose=True,
    )
    print(f"Training complete! Model saved to: runs/classify/train/weights/best.pt")

def test(image_path, model_path='runs/classify/train/weights/best.pt'):
    """Test model on image"""
    model = YOLO(model_path)
    results = model.predict(image_path, save=True)

    for result in results:
        probs = result.probs
        print(f"\nPredicted class: {result.names[probs.top1]}")
        print(f"Confidence: {probs.top1conf:.4f}")
        for i, prob in enumerate(probs.data):
            print(f"  {result.names[i]}: {prob:.4f}")

def export(model_path='runs/classify/train/weights/best.pt', format='onnx'):
    """Export model to different formats"""
    model = YOLO(model_path)
    model.export(format=format)
    print(f"Model exported to {format} format")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Train:  python yolov8_classifier.py train")
        print("  Test:   python yolov8_classifier.py test <image_path>")
        print("  Export: python yolov8_classifier.py export [onnx|torchscript|tflite]")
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
        fmt = sys.argv[2] if len(sys.argv) > 2 else 'onnx'
        export(format=fmt)
    else:
        print(f"Unknown command: {cmd}")