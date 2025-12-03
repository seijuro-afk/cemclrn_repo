import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import seaborn as sns
from sklearn.utils import class_weight
import cv2

# Laptop-friendly configs
IMG_SIZE = 224
BATCH_SIZE = 8          
EPOCHS = 15             

class RetinaClassifier:
    def __init__(self, img_size=224, num_classes=4):  # Changed to 4 classes
        self.img_size = img_size
        self.num_classes = num_classes  # 4 classes: cataract, dr, glaucoma, normal
        self.model = None
        self.history = None
        self.class_names = None
        self.class_weights = None

    def load_dataset(self, data_path):
        """
        Laptop-friendly dataset loader with class balancing
        """
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            data_path,
            validation_split=0.2,
            subset="training",
            seed=42,
            label_mode="int",
            image_size=(self.img_size, self.img_size),
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        val_ds = tf.keras.preprocessing.image_dataset_from_directory(
            data_path,
            validation_split=0.2,
            subset="validation",
            seed=42,
            label_mode="int",
            image_size=(self.img_size, self.img_size),
            batch_size=BATCH_SIZE
        )

        self.class_names = train_ds.class_names
        print(f"Classes: {self.class_names}")
        
        # Calculate class weights for imbalanced data
        print("Calculating class weights...")
        train_labels = []
        for _, labels in train_ds:
            train_labels.extend(labels.numpy())
        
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
            layers.RandomFlip("horizontal"),  # Horizontal flipping
            layers.RandomRotation(0.1),       # Random rotation
            layers.RandomZoom(0.1),           # Random zoom
        ])
        
        # Base model
        base_model = keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=(self.img_size, self.img_size, 3),
            pooling='avg'  # Use global average pooling from base model
        )
        
        # Unfreeze last few layers for fine-tuning
        base_model.trainable = True
        for layer in base_model.layers[:-20]:  # Freeze first layers
            layer.trainable = False
        
        # Build model
        inputs = keras.Input(shape=(self.img_size, self.img_size, 3))
        
        if use_data_augmentation:
            x = data_augmentation(inputs)  # Data augmentation applied here
        else:
            x = inputs
            
        # Efficient preprocessing
        x = keras.applications.efficientnet.preprocess_input(x)
        
        # Base model
        x = base_model(x)
        
        # Enhanced classifier head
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
            metrics=["accuracy"]  # Start with just accuracy to avoid compatibility issues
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
                'best_model.h5',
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
            class_weight=self.class_weights  # Handle class imbalance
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
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300)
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
        plt.title("Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot Loss
        plt.subplot(1, 2, 2)
        plt.plot(metrics.get('loss', []), label="Train Loss")
        plt.plot(metrics.get('val_loss', []), label="Val Loss")
        plt.title("Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("training_history.png", dpi=300)
        plt.show()

    def generate_saliency_map(self, image, class_idx=None):
        """
        Generate a saliency map for visualization
        """
        image = tf.expand_dims(image, axis=0)
        
        with tf.GradientTape() as tape:
            tape.watch(image)
            predictions = self.model(image)
            if class_idx is None:
                class_idx = tf.argmax(predictions[0])
            loss = predictions[:, class_idx]
        
        # Get gradients
        gradients = tape.gradient(loss, image)
        
        # Take maximum across channels
        saliency = tf.reduce_max(tf.abs(gradients), axis=-1)
        
        # Normalize
        saliency = (saliency - tf.reduce_min(saliency)) / (tf.reduce_max(saliency) - tf.reduce_min(saliency) + 1e-8)
        
        return saliency[0].numpy()

    def visualize_predictions(self, val_ds, num_samples=4):
        """
        Visualize predictions with saliency maps
        """
        print("\n=== Visualizing Predictions ===")
        
        # Get a batch of images
        for images, labels in val_ds.take(1):
            predictions = self.model.predict(images, verbose=0)
            pred_classes = np.argmax(predictions, axis=1)
            
            plt.figure(figsize=(15, 3 * num_samples))
            for i in range(min(num_samples, len(images))):
                # Original image
                plt.subplot(num_samples, 3, 3*i + 1)
                image_np = (images[i].numpy() * 255).astype('uint8')
                plt.imshow(image_np)
                true_label = self.class_names[labels[i]]
                pred_label = self.class_names[pred_classes[i]]
                confidence = predictions[i][pred_classes[i]]
                plt.title(f"True: {true_label}\nPred: {pred_label} ({confidence:.2f})")
                plt.axis('off')
                
                # Generate saliency map
                plt.subplot(num_samples, 3, 3*i + 2)
                try:
                    saliency = self.generate_saliency_map(images[i])
                    
                    # Resize to match original image
                    saliency_resized = cv2.resize(saliency, (self.img_size, self.img_size))
                    
                    plt.imshow(saliency_resized, cmap='hot')
                    plt.title(f"Saliency Map")
                    plt.axis('off')
                    plt.colorbar(fraction=0.046, pad=0.04)
                except Exception as e:
                    print(f"Could not generate saliency map for sample {i}: {e}")
                    plt.axis('off')
                
                # Overlay
                plt.subplot(num_samples, 3, 3*i + 3)
                plt.imshow(image_np)
                if 'saliency_resized' in locals():
                    plt.imshow(saliency_resized, cmap='hot', alpha=0.5)
                plt.title(f"Overlay")
                plt.axis('off')
            
            plt.tight_layout()
            plt.savefig('predictions_visualization.png', dpi=300)
            plt.show()
            break

    def save_model(self, path="retina_classifier_enhanced.h5"):
        """Save the trained model"""
        self.model.save(path)
        print(f"\nModel saved to: {path}")

# MAIN SCRIPT
if __name__ == "__main__":
    DATA_PATH = "dataset/eye-diseases"
    
    print("=== Initializing Retina Classifier ===")
    print("Using automatic data augmentation during training")
    print("Data augmentation includes: RandomFlip, RandomRotation, RandomZoom")
    
    # Check if dataset exists
    if not os.path.exists(DATA_PATH):
        print(f"Error: Dataset directory '{DATA_PATH}' not found!")
        print(f"Please make sure the '{DATA_PATH}' folder exists with these subdirectories:")
        print("  captured_images/cataract/")
        print("  captured_images/dr/")
        print("  captured_images/glaucoma/")
        print("  captured_images/normal/")
        exit(1)
    
    # Check if we have the 4 required classes
    required_classes = ['cataract', 'dr', 'glaucoma', 'normal']
    missing_classes = []
    
    for class_name in required_classes:
        class_path = os.path.join(DATA_PATH, class_name)
        if not os.path.exists(class_path):
            missing_classes.append(class_name)
    
    if missing_classes:
        print(f"Warning: Missing class directories: {missing_classes}")
        print("Please check your dataset structure.")
    
    # Initialize classifier for 4 classes
    classifier = RetinaClassifier(img_size=IMG_SIZE, num_classes=4)
    
    # Load and prepare data
    print("\n=== Loading Dataset ===")
    train_ds, val_ds = classifier.load_dataset(DATA_PATH)
    
    # Verify we have exactly 4 classes
    if len(classifier.class_names) != 4:
        print(f"Warning: Expected 4 classes but found {len(classifier.class_names)}")
        print(f"Classes found: {classifier.class_names}")
        response = input("Continue with available classes? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            exit(0)
    
    # Create and compile model WITH data augmentation
    print("\n=== Creating Model with Data Augmentation ===")
    classifier.create_model(use_data_augmentation=True)  # Data augmentation ENABLED
    classifier.compile_model()
    
    print("\n=== Model Summary ===")
    classifier.model.summary()
    
    # Train model
    print("\n=== Starting Training ===")
    print("Note: During training, data augmentation will be applied to create variations of images")
    print("This effectively increases the dataset size without storing additional images")
    classifier.train(train_ds, val_ds)
    
    # Plot training history
    print("\n=== Plotting Training History ===")
    classifier.plot_training()
    
    # Evaluate model
    print("\n=== Evaluating Model ===")
    classifier.evaluate_model(val_ds)
    
    # Visualize predictions
    print("\n=== Generating Visualizations ===")
    classifier.visualize_predictions(val_ds, num_samples=4)
    
    # Save final model
    classifier.save_model("retina_classifier_captured_images.h5")