import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np
import os
import shutil
import tempfile
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import seaborn as sns
from sklearn.utils import class_weight
import cv2
import random

# Laptop-friendly configs
IMG_SIZE = 224
BATCH_SIZE = 8          
EPOCHS = 15             

# Hardcoded classes to process
TARGET_CLASSES = ['cataract', 'dr', 'glaucoma', 'normal']

class DatasetMerger:
    def __init__(self):
        self.temp_dir = None
        self.class_names = TARGET_CLASSES.copy()  # Use hardcoded classes
        self.image_count = 0
        
    def merge_datasets(self, source_dirs, output_dir=None):
        """
        Merge multiple datasets into a single organized directory
        Only processes the hardcoded target classes
        """
        if output_dir is None:
            # Create a temporary directory
            self.temp_dir = tempfile.mkdtemp(prefix="merged_dataset_")
            output_dir = self.temp_dir
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Creating merged dataset at: {output_dir}")
        print(f"Only processing these classes: {self.class_names}")
        
        # Create class directories in output
        for class_name in self.class_names:
            class_dir = Path(output_dir) / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy images from all source directories
        for source_dir in source_dirs:
            source_path = Path(source_dir)
            if not source_path.exists():
                print(f"Warning: Source directory not found: {source_dir}")
                continue
                
            print(f"\nProcessing: {source_dir}")
            
            for class_name in self.class_names:
                class_source_dir = source_path / class_name
                if not class_source_dir.exists():
                    # Check if there are subdirectories (like high/medium/low)
                    print(f"  Checking for subdirectories in {class_name}...")
                    
                    # Get all subdirectories
                    subdirs = [d for d in source_path.iterdir() if d.is_dir()]
                    
                    for subdir in subdirs:
                        # Check if any subdirectory name contains the class name
                        if class_name in subdir.name.lower():
                            class_source_dir = subdir
                            print(f"    Found subdirectory: {subdir.name}")
                            break
                
                if not class_source_dir.exists():
                    print(f"  No data found for class: {class_name}")
                    continue
                
                # Get all image files
                image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
                image_files = []
                for ext in image_extensions:
                    image_files.extend(list(class_source_dir.glob(f'*{ext}')))
                    image_files.extend(list(class_source_dir.glob(f'*{ext.upper()}')))
                
                # Also check in subdirectories (like high/medium/low within the class)
                if class_source_dir.is_dir():
                    for subitem in class_source_dir.iterdir():
                        if subitem.is_dir():  # If there's a subdirectory
                            for ext in image_extensions:
                                image_files.extend(list(subitem.glob(f'*{ext}')))
                                image_files.extend(list(subitem.glob(f'*{ext.upper()}')))
                
                # Copy each image to output directory with unique name
                for img_file in image_files:
                    if img_file.is_file():
                        # Generate unique filename to avoid collisions
                        unique_id = f"{source_path.name}_{img_file.stem}_{random.randint(1000, 9999)}"
                        dest_file = Path(output_dir) / class_name / f"{unique_id}{img_file.suffix}"
                        
                        # Copy the file
                        shutil.copy2(img_file, dest_file)
                        self.image_count += 1
                
                if image_files:
                    print(f"  Copied {len(image_files)} images for class: {class_name}")
        
        # Count images per class
        print(f"\n=== Image Count per Class ===")
        for class_name in self.class_names:
            class_dir = Path(output_dir) / class_name
            if class_dir.exists():
                image_count = len(list(class_dir.glob('*.jpg'))) + len(list(class_dir.glob('*.jpeg'))) + \
                              len(list(class_dir.glob('*.png'))) + len(list(class_dir.glob('*.bmp'))) + \
                              len(list(class_dir.glob('*.tiff')))
                print(f"{class_name}: {image_count} images")
            else:
                print(f"{class_name}: 0 images")
        
        print(f"\nDataset merging completed!")
        print(f"Total images: {self.image_count}")
        print(f"Classes: {self.class_names}")
        print(f"Output directory: {output_dir}")
        
        return output_dir
    
    def cleanup(self):
        """Clean up temporary directory if it exists"""
        if self.temp_dir and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
            print(f"Cleaned up temporary directory: {self.temp_dir}")

class RetinaClassifier:
    def __init__(self, img_size=224):
        self.img_size = img_size
        self.num_classes = len(TARGET_CLASSES)  # Set to 4 hardcoded classes
        self.model = None
        self.history = None
        self.class_names = TARGET_CLASSES.copy()  # Use hardcoded classes
        self.class_weights = None
        self.dataset_merger = DatasetMerger()

    def merge_and_load_dataset(self, source_dirs, validation_split=0.2):
        """
        Merge datasets and load them for training
        Only processes the hardcoded target classes
        """
        print("\n=== Merging Datasets ===")
        print(f"Target classes: {self.class_names}")
        
        # Merge datasets to a temporary location
        merged_data_dir = self.dataset_merger.merge_datasets(source_dirs)
        
        print("\n=== Loading Merged Dataset ===")
        
        # Check if we have enough images
        total_images = self.dataset_merger.image_count
        if total_images == 0:
            raise ValueError("No images found for the specified classes!")
        
        print(f"Total images available: {total_images}")
        
        # Load dataset from merged directory
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            merged_data_dir,
            validation_split=validation_split,
            subset="training",
            seed=42,
            label_mode="int",
            image_size=(self.img_size, self.img_size),
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        val_ds = tf.keras.preprocessing.image_dataset_from_directory(
            merged_data_dir,
            validation_split=validation_split,
            subset="validation",
            seed=42,
            label_mode="int",
            image_size=(self.img_size, self.img_size),
            batch_size=BATCH_SIZE
        )

        # Verify classes match our hardcoded list
        loaded_classes = train_ds.class_names
        if set(loaded_classes) != set(self.class_names):
            print(f"Warning: Loaded classes {loaded_classes} don't match target classes {self.class_names}")
            # Use the loaded classes but ensure they're in the right order
            self.class_names = [c for c in self.class_names if c in loaded_classes]
            self.num_classes = len(self.class_names)
        
        print(f"Classes loaded: {self.class_names}")
        print(f"Number of classes: {self.num_classes}")
        
        # Calculate class weights for imbalanced data
        print("Calculating class weights...")
        train_labels = []
        for _, labels in train_ds:
            train_labels.extend(labels.numpy())
        
        if len(train_labels) == 0:
            raise ValueError("No training labels found!")
        
        class_weights = class_weight.compute_class_weight(
            'balanced',
            classes=np.unique(train_labels),
            y=train_labels
        )
        self.class_weights = dict(enumerate(class_weights))
        print(f"Class weights: {self.class_weights}")

        AUTOTUNE = tf.data.AUTOTUNE
        train_ds = train_ds.prefetch(AUTOTUNE)
        val_ds = val_ds.prefetch(AUTOTUNE)

        return train_ds, val_ds

    def create_model(self, use_data_augmentation=True):
        """
        Enhanced model with data augmentation and better architecture
        """
        # Data augmentation layer (only during training)
        data_augmentation = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ])
        
        # Base model
        base_model = keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=(self.img_size, self.img_size, 3),
            pooling='avg'
        )
        
        # Unfreeze last few layers for fine-tuning
        base_model.trainable = True
        for layer in base_model.layers[:-20]:  # Freeze first layers
            layer.trainable = False
        
        # Build model
        inputs = keras.Input(shape=(self.img_size, self.img_size, 3))
        
        if use_data_augmentation:
            x = data_augmentation(inputs)
        else:
            x = inputs
            
        # Efficient preprocessing
        x = keras.applications.efficientnet.preprocess_input(x)
        
        # Base model
        x = base_model(x)
        
        # Enhanced classifier head for 4 classes
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(self.num_classes, activation="softmax")(x)

        self.model = keras.Model(inputs, outputs)
        return self.model

    def compile_model(self):
        # Use standard metrics that are compatible with sparse categorical data
        self.model.compile(
            optimizer=keras.optimizers.Adam(1e-4),  # Lower learning rate for fine-tuning
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

    def train(self, train_ds, val_ds, epochs=EPOCHS):
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss', 
                patience=6, 
                restore_best_weights=True,
                min_delta=0.001
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                'best_model_merged.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            )
        ]

        print(f"\nTraining with class weights: {self.class_weights}")
        print(f"Number of classes: {self.num_classes}")
        
        self.history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            class_weight=self.class_weights
        )

        return self.history

    def evaluate_model(self, val_ds):
        """
        Comprehensive evaluation with precision, recall, F1-score
        """
        print("\n=== Model Evaluation ===")
        
        # Get predictions
        y_true = []
        y_pred = []
        y_pred_proba = []
        
        for images, labels in val_ds:
            predictions = self.model.predict(images, verbose=0)
            pred_classes = np.argmax(predictions, axis=1)
            y_true.extend(labels.numpy())
            y_pred.extend(pred_classes)
            y_pred_proba.extend(predictions)
        
        # Calculate metrics manually
        print("\nDetailed Metrics per Class:")
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=range(self.num_classes)
        )
        
        for i, class_name in enumerate(self.class_names):
            print(f"{class_name}:")
            print(f"  Precision: {precision[i]:.4f}")
            print(f"  Recall:    {recall[i]:.4f}")
            print(f"  F1-Score:  {f1[i]:.4f}")
            print(f"  Support:   {support[i]}")
        
        # Overall weighted metrics
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )
        print(f"\nWeighted Average:")
        print(f"  Precision: {weighted_precision:.4f}")
        print(f"  Recall:    {weighted_recall:.4f}")
        print(f"  F1-Score:  {weighted_f1:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.class_names, 
                    yticklabels=self.class_names)
        plt.title('Confusion Matrix - 4-Class Model (Cataract, DR, Glaucoma, Normal)')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix_4class.png', dpi=300)
        plt.show()
        
        return y_true, y_pred, y_pred_proba

    def plot_training(self):
        if self.history is None:
            print("No training history available!")
            return
            
        metrics = self.history.history
        
        plt.figure(figsize=(12, 4))
        
        # Plot Accuracy
        plt.subplot(1, 2, 1)
        plt.plot(metrics.get('accuracy', []), label="Train Acc")
        plt.plot(metrics.get('val_accuracy', []), label="Val Acc")
        plt.title("Accuracy - 4-Class Model")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot Loss
        plt.subplot(1, 2, 2)
        plt.plot(metrics.get('loss', []), label="Train Loss")
        plt.plot(metrics.get('val_loss', []), label="Val Loss")
        plt.title("Loss - 4-Class Model")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("training_history_4class.png", dpi=300)
        plt.show()

    def save_model(self, path="retina_classifier_4class.h5"):
        """Save the trained model"""
        self.model.save(path)
        print(f"\nModel saved to: {path}")
        
    def cleanup_temp_data(self):
        """Clean up temporary merged data"""
        self.dataset_merger.cleanup()

# MAIN SCRIPT
if __name__ == "__main__":
    # Define your source datasets here
    SOURCE_DATASETS = [
        "captured_images",  # Your new dataset
        "dataset/eye-diseases"
    ]
    
    # Filter out non-existent directories
    existing_datasets = []
    for dataset in SOURCE_DATASETS:
        if os.path.exists(dataset):
            existing_datasets.append(dataset)
            print(f"Found dataset: {dataset}")
        else:
            print(f"Dataset not found (will be skipped): {dataset}")
    
    if not existing_datasets:
        print("Error: No valid datasets found!")
        print("Please ensure at least one dataset directory exists.")
        exit(1)
    
    print(f"\n=== Starting 4-Class Model Training ===")
    print(f"Target classes: {TARGET_CLASSES}")
    
    # Initialize classifier - automatically set to 4 classes
    classifier = RetinaClassifier(img_size=IMG_SIZE)
    
    try:
        # Merge and load data
        train_ds, val_ds = classifier.merge_and_load_dataset(existing_datasets)
        
        # Check if we have all 4 classes
        if classifier.num_classes != 4:
            print(f"Warning: Only found {classifier.num_classes} classes instead of 4")
            print(f"Classes found: {classifier.class_names}")
            response = input("Continue with available classes? (y/n): ")
            if response.lower() != 'y':
                print("Exiting...")
                classifier.cleanup_temp_data()
                exit(0)
        
        # Create and compile model
        print("\n=== Creating 4-Class Model ===")
        classifier.create_model(use_data_augmentation=True)
        classifier.compile_model()
        
        print("\n=== Model Summary ===")
        classifier.model.summary()
        
        # Train model
        print("\n=== Starting Training ===")
        classifier.train(train_ds, val_ds)
        
        # Plot training history
        print("\n=== Plotting Training History ===")
        classifier.plot_training()
        
        # Evaluate model
        print("\n=== Evaluating Model ===")
        classifier.evaluate_model(val_ds)
        
        # Save final model
        classifier.save_model("retina_classifier_4class.h5")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Ask user if they want to clean up temporary data
        response = input("\nClean up temporary merged data? (y/n): ")
        if response.lower() == 'y':
            classifier.cleanup_temp_data()
        else:
            print("Temporary data preserved. You can clean it up manually later.")
        
        print("\nTraining completed!")
        print(f"Model trained on {classifier.num_classes} classes: {classifier.class_names}")