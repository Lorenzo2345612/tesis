import os


# Load folders
folders = [
    "./AdvanceEnamel_Caries/",
    "./EarlyStageEnamel_Caries/",
    "./NoEnamel_Caries/"
]

# Create dataset directory if it doesn't exist
dataset_dir = "./dataset/"
if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)

# Initialize counters for each class
class_counters = {  
    "AdvanceEnamel_Caries": 0,
    "EarlyStageEnamel_Caries": 0,
    "NoEnamel_Caries": 0
}

# Create the dataset structure
dataset_folders = [
    "./dataset/train/advanced",
    "./dataset/train/early",
    "./dataset/train/normal",
    "./dataset/val/advanced",
    "./dataset/val/early",
    "./dataset/val/normal",
    "./dataset/test/advanced",
    "./dataset/test/early",
    "./dataset/test/normal"
]

for folder in dataset_folders:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Process each folder
# Pick 70% for training, 15% for validation, and 15% for testing
class_counters = {
    "advanced": 0,
    "early": 0,
    "normal": 0
}

class_mapping = {
    "AdvanceEnamel_Caries": "advanced",
    "EarlyStageEnamel_Caries": "early",
    "NoEnamel_Caries": "normal"
}

for folder in folders:
    # Get class name from folder
    class_name = os.path.basename(os.path.normpath(folder))
    mapped_class = class_mapping[class_name]
    images = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]
    class_counters[mapped_class] = len(images)


# Split stages
split_ratios = {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
}

for folder in folders:
    class_name = os.path.basename(os.path.normpath(folder))
    mapped_class = class_mapping[class_name]
    images = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]
    
    total_images = len(images)
    train_end = int(total_images * split_ratios["train"])
    val_end = (total_images - train_end) // 2
    test_end = total_images - train_end - val_end

    for idx, image in enumerate(images):
        src_path = os.path.join(folder, image)
        
        if idx < train_end:
            dest_path = os.path.join(dataset_dir, "train", mapped_class, image)
        elif idx < train_end + val_end:
            dest_path = os.path.join(dataset_dir, "val", mapped_class, image)
        else:
            dest_path = os.path.join(dataset_dir, "test", mapped_class, image)
        
        os.rename(src_path, dest_path)

print("Dataset creation complete.")