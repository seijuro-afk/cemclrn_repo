# Retina Disease Classification System

A comprehensive system for classifying retinal diseases using deep learning, with multi-tier architecture for edge and cloud deployment.

## School Project Information

- **Project Type:** Academic Project 
- **Subject:** CEMCLRN 
- **Institution:** De La Salle University - Manila

### Group Members

- Cabrera, James Tan
- Cheung, Tsz Man
- LLovit, Benn Erico
- Regindin, Sean Adrien

### Project Objectives
1. Develop an accurate deep learning model for retinal disease classification
2. Implement a scalable multi-tier architecture for real-world deployment
3. Create user-friendly interfaces for medical professionals
4. Ensure system reliability and performance under various conditions

## Repository Structure

```
├── tier1_edge/       # Edge device implementation
├── tier2_cloud/      # Cloud-based processing and API
├── results/          # Training results and model evaluations
├── logs/             # System logs and training logs
└── README.md         # This file
```

## Project Overview

This system implements a multi-tier architecture for retinal disease classification:

### Tier 1: Edge Processing
- Lightweight model for on-device inference
- Real-time image processing
- Initial screening and preprocessing
- Low-latency responses

### Tier 2: Cloud Processing
- High-accuracy deep learning models
- Advanced image analysis
- Batch processing capabilities
- Model management and updates

## Supported Diseases

The system classifies the following retinal conditions:
- **Cataract** - Clouding of the eye's natural lens
- **Diabetic Retinopathy (DR)** - Diabetes-related retinal damage
- **Glaucoma** - Optic nerve damage often due to high eye pressure
- **Normal** - Healthy retina without abnormalities

## Features

- **Multi-tier Architecture**: Edge devices for initial screening, cloud for detailed analysis
- **Real-time Processing**: Low-latency inference on edge devices
- **Scalable**: Cloud infrastructure for handling multiple devices
- **Data Augmentation**: Enhanced training with automatic image augmentation
- **Model Interpretability**: Saliency maps and visualization tools

## Technical Stack

### Deep Learning
- **TensorFlow / Keras** - Model development and training
- **EfficientNetB0** - Base architecture for feature extraction
- **Custom CNN Layers** - Disease-specific classifier head

### Data Processing
- **OpenCV** - Image preprocessing and manipulation
- **NumPy** - Numerical operations
- **scikit-learn** - Metrics and evaluation

## Model Performance

Models are evaluated using:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix analysis
- ROC curves (where applicable)
- Inference speed measurements

## Getting Started

### Prerequisites
- Python 3.8+
- TensorFlow 2.x
- OpenCV
- Required Python packages (see requirements.txt)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/celluro-afk/cemclrn_repo.git
cd cemclrn_repo
```
2. Download the dataset in:
```
https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification/data
```
3. Run the init script:
```
python init_train.py
```

### Model Details
The classification model uses:
- Base Architecture: EfficientNetB0 (ImageNet pretrained)
- Fine-tuning: Last 20 layers unfrozen for domain adaptation
- Classifier Head: Custom Dense layers with Dropout and BatchNorm
- Data Augmentation: Random flip, rotation, and zoom during training
- Class Balancing: Automatic class weight calculation for imbalanced data

### Disclaimer: 
This system is designed for academic and research purposes only. It is NOT approved for clinical use. Always consult with qualified medical professionals for actual diagnosis and treatment decisions.
