"""
YOLOv8 Classification Training Script
Train a YOLOv8 model to classify dental enamel caries images into three categories:
- NoEnamel_Caries
- EarlyStageEnamel_Caries
- AdvanceEnamel_Caries
"""

from ultralytics import YOLO
import torch
import os

def train_yolov8_classifier():
    """
    Train YOLOv8 classification model on the enamel caries dataset.
    """
    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Initialize a YOLOv8 classification model
    # Options: yolov8n-cls.pt (nano), yolov8s-cls.pt (small), yolov8m-cls.pt (medium)
    # yolov8l-cls.pt (large), yolov8x-cls.pt (extra large)
    # Using nano for faster training, change if needed
    model = YOLO('yolov8n-cls.pt')

    # Dataset path
    data_path = 'yolov8cls_dataset'

    # Verify dataset structure
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    print(f"Dataset path: {data_path}")
    print(f"Classes: NoEnamel_Caries, EarlyStageEnamel_Caries, AdvanceEnamel_Caries")

    # Training parameters
    results = model.train(
        data=data_path,           # Path to dataset directory
        epochs=100,               # Number of training epochs
        imgsz=224,                # Image size (224x224 is standard for classification)
        batch=16,                 # Batch size (adjust based on GPU memory)
        patience=20,              # Early stopping patience
        save=True,                # Save checkpoints
        device=device,            # Device to use
        workers=4,                # Number of worker threads
        project='runs/classify',  # Project directory
        name='enamel_caries',     # Experiment name
        exist_ok=True,            # Overwrite existing experiment
        pretrained=True,          # Use pretrained weights
        optimizer='Adam',         # Optimizer (Adam, SGD, AdamW)
        lr0=0.001,               # Initial learning rate
        lrf=0.01,                # Final learning rate factor
        momentum=0.937,           # Momentum
        weight_decay=0.0005,      # Weight decay
        warmup_epochs=3,          # Warmup epochs
        cos_lr=True,              # Cosine learning rate scheduler
        label_smoothing=0.1,      # Label smoothing
        dropout=0.2,              # Dropout rate
        val=True,                 # Validate during training
        plots=True,               # Generate training plots
        verbose=True,             # Verbose output
    )

    # Print training results
    print("\n" + "="*50)
    print("Training completed!")
    print("="*50)
    print(f"Best model saved to: {model.trainer.best}")
    print(f"Last model saved to: {model.trainer.last}")

    # Validate the model
    print("\n" + "="*50)
    print("Running validation...")
    print("="*50)
    metrics = model.val()

    print(f"\nValidation Metrics:")
    print(f"Top-1 Accuracy: {metrics.top1:.4f}")
    print(f"Top-5 Accuracy: {metrics.top5:.4f}")

    return model, results

if __name__ == "__main__":
    print("="*50)
    print("YOLOv8 Enamel Caries Classification Training")
    print("="*50)

    try:
        model, results = train_yolov8_classifier()
        print("\nTraining script completed successfully!")
        print(f"Best model path: runs/classify/enamel_caries/weights/best.pt")

    except Exception as e:
        print(f"\nError during training: {str(e)}")
        raise
