import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

# Constants
DATASET_AUGMENTED = "dataset_augmented"
DATASET_SPLITTED = "dataset_splitted"
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Set random seed for reproducibility
random.seed(42)

def group_images_by_original(image_files):
    """
    Group images by their original image ID.
    Returns a dict: {image_id: 
        [list of filenames including original and augmentations]
    }
    """
    groups = defaultdict(list)

    for filename in image_files:
        # Extract the image ID (e.g., "AdvanceEnamel_Caries_001" 
        # from "AdvanceEnamel_Caries_001_original.jpg")
        parts = filename.rsplit('_', 1)  # Split from the right, once
        if len(parts) == 2:
            image_id = parts[0]  # Everything before the last underscore
            groups[image_id].append(filename)

    return groups

def split_dataset():
    """
    Split the augmented dataset into train, validation, and test sets.
    Keeps original images and their augmentations together.
    """
    # Get all category folders
    categories = [d for d in os.listdir(DATASET_AUGMENTED)
                  if os.path.isdir(os.path.join(DATASET_AUGMENTED, d))]

    print(f"Found {len(categories)} categories: {categories}")

    # Create output directory structure
    for split in ['train', 'val', 'test']:
        for category in categories:
            os.makedirs(os.path.join(DATASET_SPLITTED, split, category), exist_ok=True)

    # Process each category
    for category in categories:
        print(f"\nProcessing category: {category}")
        category_path = os.path.join(DATASET_AUGMENTED, category)

        # Get all image files
        image_files = [f for f in os.listdir(category_path)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        # Group images by their original ID
        image_groups = group_images_by_original(image_files)

        # Get list of unique image IDs
        image_ids = list(image_groups.keys())
        random.shuffle(image_ids)

        # Calculate split indices
        total = len(image_ids)
        train_end = int(total * TRAIN_RATIO)
        val_end = train_end + int(total * VAL_RATIO)

        # Split the image IDs
        train_ids = image_ids[:train_end]
        val_ids = image_ids[train_end:val_end]
        test_ids = image_ids[val_end:]

        print(f"  Total image groups: {total}")
        print(f"  Train: {len(train_ids)} groups ({len(train_ids)/total*100:.1f}%)")
        print(f"  Val: {len(val_ids)} groups ({len(val_ids)/total*100:.1f}%)")
        print(f"  Test: {len(test_ids)} groups ({len(test_ids)/total*100:.1f}%)")

        # Copy files to their respective splits
        def copy_groups(ids, split_name):
            count = 0
            for img_id in ids:
                for filename in image_groups[img_id]:
                    src = os.path.join(DATASET_AUGMENTED, category, filename)
                    dst = os.path.join(DATASET_SPLITTED, split_name, category, filename)
                    shutil.copy2(src, dst)
                    count += 1
            return count

        train_count = copy_groups(train_ids, 'train')
        val_count = copy_groups(val_ids, 'val')
        test_count = copy_groups(test_ids, 'test')

        print(f"  Copied {train_count} files to train")
        print(f"  Copied {val_count} files to val")
        print(f"  Copied {test_count} files to test")

    print("\n" + "="*50)
    print("Dataset split completed!")
    print(f"Output directory: {DATASET_SPLITTED}")
    print("="*50)

if __name__ == "__main__":
    # Check if source directory exists
    if not os.path.exists(DATASET_AUGMENTED):
        print(f"Error: Source directory '{DATASET_AUGMENTED}' not found!")
        exit(1)

    # Create output directory if it doesn't exist
    if os.path.exists(DATASET_SPLITTED):
        response = input(f"'{DATASET_SPLITTED}' already exists. Delete and recreate? (y/n): ")
        if response.lower() == 'y':
            shutil.rmtree(DATASET_SPLITTED)
        else:
            print("Aborted.")
            exit(0)

    os.makedirs(DATASET_SPLITTED, exist_ok=True)

    # Perform the split
    split_dataset()
