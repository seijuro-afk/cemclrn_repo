#!/usr/bin/env python3
"""
EDGE TIER: Retina Disease Classifier
Using Iriun Webcam + TensorFlow model
Tier 1: Mobile/Edge Device (Your Computer with Iriun)
"""
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import time
import json
import os
from datetime import datetime
import logging
from typing import Dict, List, Tuple
import threading
import queue
import yaml
import shutil

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class EdgeRetinaClassifier:
    """
    Edge Tier: Real-time retina disease classification using Iriun Webcam
    """
    
    def __init__(self, config_path: str = "/tier1_edge/config.yaml"):
        """
        Initialize the edge classifier
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = self.load_config(config_path)
        
        # Model parameters
        self.img_size = self.config['model']['img_size']
        self.model_path = self.config['model']['path']
        self.class_names = self.config['model']['classes']
        
        # Camera settings
        self.camera_index = self.config['camera']['index']
        self.available_cameras = [0, 1, 2]  # Camera indices to cycle through
        self.camera_resolution = tuple(self.config['camera']['resolution'])
        
        # Performance settings
        self.inference_interval = self.config['performance']['inference_interval']
        self.save_interval = self.config['performance']['save_interval']
        
        # Model and state
        self.model = None
        self.cap = None
        self.running = False
        
        # Data tracking
        self.predictions_history = []
        self.images_saved = 0
        self.total_inferences = 0
        
        # Threading
        self.frame_queue = queue.Queue(maxsize=1)
        self.prediction_queue = queue.Queue()
        
        # Camera switching
        self.camera_switch_requested = False
        self.new_camera_index = None
        
        # Manual inference control
        self.inference_requested = False
        self.last_inference_frame = None
        
        # Initialize
        self.load_model()
        self.init_camera()
        
        # Initialize storage directories
        self.init_storage_directories()
        
        logger.info("Edge Retina Classifier initialized")
        
    def load_config(self, config_path: str) -> Dict:
        """
        Load configuration from YAML file
        
        Returns:
            Configuration dictionary
        """
        default_config = {
            'model': {
                'path': 'models/retina_classifier_enhanced.h5',
                'img_size': 224,
                'classes': ['Normal', 'Dr', 'Glaucoma', 'Cataract']  # Underscores for folder names
            },
            'camera': {
                'index': 1,  # Iriun usually appears as camera 1
                'resolution': [640, 480]
            },
            'performance': {
                'inference_interval': 2.0,  # seconds between inferences (not used in manual mode)
                'save_interval': 10,  # save every N inferences
                'max_history': 1000
            },
            'storage': {
                'base_dir': 'captured_images',
                'results_file': 'results.json',
                'log_file': 'edge_system.log',
                'archive_dir': 'archived_results'
            },
            'cloud': {
                'enabled': False,
                'api_url': 'http://localhost:5000/api',
                'sync_interval': 60
            }
        }
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                logger.info(f"Loaded configuration from {config_path}")
                return config
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found, using defaults")
            return default_config
    
    def init_storage_directories(self):
        """
        Initialize storage directories for each class
        """
        try:
            base_dir = self.config['storage']['base_dir']
            
            # Create main base directory
            os.makedirs(base_dir, exist_ok=True)
            
            # Create subdirectories for each class
            for class_name in self.class_names:
                # Sanitize class name for folder name
                folder_name = class_name.lower().replace(' ', '_')
                class_dir = os.path.join(base_dir, folder_name)
                os.makedirs(class_dir, exist_ok=True)
                
                # Create subdirectories for confidence levels if needed
                for confidence_level in ['high', 'medium', 'low']:
                    confidence_dir = os.path.join(class_dir, confidence_level)
                    os.makedirs(confidence_dir, exist_ok=True)
            
            # Create archive directory
            archive_dir = self.config['storage']['archive_dir']
            os.makedirs(archive_dir, exist_ok=True)
            
            # Create 'uncertain' directory for low-confidence predictions
            uncertain_dir = os.path.join(base_dir, 'uncertain')
            os.makedirs(uncertain_dir, exist_ok=True)
            
            # Create 'error' directory for failed predictions
            error_dir = os.path.join(base_dir, 'error')
            os.makedirs(error_dir, exist_ok=True)
            
            logger.info(f"Storage directories initialized in: {base_dir}")
            
            # Create README file
            readme_path = os.path.join(base_dir, "README.txt")
            if not os.path.exists(readme_path):
                with open(readme_path, 'w') as f:
                    f.write("""RETINA IMAGE STORAGE STRUCTURE

This directory contains retina images organized by predicted disease class.

Structure:
├── Normal/
│   ├── high/      (confidence >= 0.85)
│   ├── medium/    (0.60 <= confidence < 0.85)
│   └── low/       (confidence < 0.60)
├── Diabetic_Retinopathy/
├── Glaucoma/
├── Cataract/
├── uncertain/     (confidence < 0.50)
└── error/        (failed predictions)

Naming convention:
cam{camera_index}_{class}_{confidence}_{timestamp}_{unique_id}.jpg

Example:
cam1_normal_0.92_20241210_143025_001.jpg
cam2_diabetic_retinopathy_0.78_20241210_143030_002.jpg
""")
            
        except Exception as e:
            logger.error(f"Failed to initialize storage directories: {e}")
    
    def load_model(self):
        """
        Load the trained retina disease model
        """
        try:
            logger.info(f"Loading model from {self.model_path}")
            
            # Check if model exists
            if not os.path.exists(self.model_path):
                logger.error(f"Model file not found: {self.model_path}")
                raise FileNotFoundError(f"Model not found: {self_path}")
            
            # Load the model
            self.model = keras.models.load_model(self.model_path)
            
            # Test model with dummy input
            dummy_input = np.random.randn(1, self.img_size, self.img_size, 3).astype(np.float32)
            _ = self.model.predict(dummy_input, verbose=0)
            
            logger.info("✅ Model loaded successfully")
            logger.info(f"Model input shape: {self.model.input_shape}")
            logger.info(f"Model output shape: {self.model.output_shape}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def init_camera(self, camera_index: int = None):
        """
        Initialize webcam with specified index
        
        Args:
            camera_index: Camera index to use (defaults to self.camera_index)
        """
        if camera_index is None:
            camera_index = self.camera_index
            
        logger.info(f"Initializing camera (index: {camera_index})")
        
        # Release existing camera if open
        if self.cap is not None:
            self.cap.release()
        
        # Try to open camera
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # DSHOW for Windows
        
        if not self.cap.isOpened():
            logger.warning(f"Camera {camera_index} failed, trying other indices...")
            
            # Try other camera indices
            for i in range(5):
                if i == camera_index:
                    continue
                    
                self.cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                if self.cap.isOpened():
                    camera_index = i
                    logger.info(f"Found camera at index {i}")
                    break
            
            if not self.cap.isOpened():
                logger.error("Could not open any camera")
                logger.info("Make sure Iriun Webcam is running and connected")
                return False
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_resolution[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_resolution[1])
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Verify settings
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.camera_index = camera_index
        logger.info(f"Camera {camera_index} initialized: {actual_width}x{actual_height}")
        
        # Test frame capture
        ret, test_frame = self.cap.read()
        if ret:
            logger.info(f"Test frame captured: {test_frame.shape}")
            return True
        else:
            logger.error("Failed to capture test frame")
            return False
    
    def switch_camera(self, new_index: int = None):
        """
        Switch to a different camera
        
        Args:
            new_index: New camera index. If None, cycle to next camera
        """
        if new_index is None:
            # Cycle to next camera
            current_idx = self.available_cameras.index(self.camera_index) if self.camera_index in self.available_cameras else 0
            next_idx = (current_idx + 1) % len(self.available_cameras)
            new_index = self.available_cameras[next_idx]
        
        logger.info(f"Requesting camera switch to index {new_index}")
        
        # Set flag for camera switching
        self.camera_switch_requested = True
        self.new_camera_index = new_index
        
        # Clear frame queue
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
    
    def request_inference(self):
        """
        Request a manual inference on the next available frame
        """
        self.inference_requested = True
        logger.info("Manual inference requested")
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for EfficientNet model
        
        Args:
            image: Input image from camera
            
        Returns:
            Preprocessed image array
        """
        # Resize to model input size
        image_resized = cv2.resize(image, (self.img_size, self.img_size))
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
        
        # Convert to float32
        image_array = image_rgb.astype(np.float32)
        
        # EfficientNet preprocessing
        image_array = keras.applications.efficientnet.preprocess_input(image_array)
        
        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    
    def predict(self, image: np.ndarray) -> Dict:
        """
        Make prediction on an image
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with prediction results
        """
        try:
            # Start timing
            start_time = time.time()
            
            # Preprocess image
            processed_image = self.preprocess_image(image)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Calculate inference time
            inference_time = time.time() - start_time
            
            # Get class with highest probability
            class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][class_idx])
            class_name = self.class_names[class_idx]
            
            # Get all probabilities
            all_probs = {
                self.class_names[i]: float(pred)
                for i, pred in enumerate(predictions[0])
            }
            
            self.total_inferences += 1
            
            result = {
                'timestamp': datetime.now().isoformat(),
                'prediction': class_name,
                'confidence': confidence,
                'all_probabilities': all_probs,
                'inference_time': inference_time,
                'frame_shape': image.shape,
                'inference_id': self.total_inferences,
                'camera_index': self.camera_index,
                'mode': 'manual'
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {
                'timestamp': datetime.now().isoformat(),
                'prediction': 'Error',
                'confidence': 0.0,
                'error': str(e),
                'camera_index': self.camera_index,
                'mode': 'manual'
            }
    
    def get_confidence_level(self, confidence: float) -> str:
        """
        Determine confidence level based on threshold
        
        Args:
            confidence: Prediction confidence score
            
        Returns:
            Confidence level string: 'high', 'medium', or 'low'
        """
        if confidence >= 0.85:
            return 'high'
        elif confidence >= 0.60:
            return 'medium'
        else:
            return 'low'
    
    def save_result(self, image: np.ndarray, result: Dict):
        """
        Save image to appropriate class folder
        
        Args:
            image: Original image
            result: Prediction results
        """
        try:
            base_dir = self.config['storage']['base_dir']
            confidence = result.get('confidence', 0.0)
            
            # Determine target directory
            if result['prediction'] == 'Error':
                # Save to error directory
                target_dir = os.path.join(base_dir, 'error')
                confidence_level = 'error'
            elif confidence < 0.50:  # Low confidence threshold
                # Save to uncertain directory
                target_dir = os.path.join(base_dir, 'uncertain')
                confidence_level = 'uncertain'
            else:
                # Save to class-specific directory
                class_name = result['prediction'].lower().replace(' ', '_')
                confidence_level = self.get_confidence_level(confidence)
                target_dir = os.path.join(base_dir, class_name, confidence_level)
            
            # Ensure directory exists
            os.makedirs(target_dir, exist_ok=True)
            
            # Generate unique filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            class_slug = result['prediction'].lower().replace(' ', '_')
            camera_idx = result.get('camera_index', self.camera_index)
            
            # Find next available unique number for this timestamp
            counter = 1
            while True:
                filename = f"cam{camera_idx}_{class_slug}_{confidence:.3f}_{timestamp}_{counter:03d}.jpg"
                filepath = os.path.join(target_dir, filename)
                if not os.path.exists(filepath):
                    break
                counter += 1
            
            # Save image
            cv2.imwrite(filepath, image)
            self.images_saved += 1
            
            # Add storage info to result
            result['image_path'] = filepath
            result['storage_dir'] = target_dir
            result['confidence_level'] = confidence_level
            result['unique_id'] = f"{timestamp}_{counter:03d}"
            
            # Add to history
            self.predictions_history.append(result)
            
            # Keep only last N results
            max_history = self.config['performance']['max_history']
            if len(self.predictions_history) > max_history:
                self.predictions_history = self.predictions_history[-max_history:]
            
            # Save to JSON file periodically
            if self.images_saved % self.save_interval == 0:
                self.save_to_json()
            
            # Log successful save with directory info
            logger.info(f"Saved to: {filepath}")
            
            # Display storage info in console
            self.display_storage_info(result)
            
        except Exception as e:
            logger.error(f"Error saving result: {e}")
    
    def display_storage_info(self, result: Dict):
        """
        Display storage information in console
        """
        print("\n" + "="*60)
        print("IMAGE SAVED SUCCESSFULLY")
        print("="*60)
        print(f"Storage Location: {result['storage_dir']}")
        print(f"Filename: {os.path.basename(result['image_path'])}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.3f} ({result['confidence_level']})")
        print(f"Timestamp: {result['timestamp']}")
        print(f"Total Saved: {self.images_saved} images")
        print("="*60)
    
    def save_to_json(self):
        """Save all results to JSON file"""
        try:
            results_file = self.config['storage']['results_file']
            
            # Prepare data for JSON
            json_data = {
                'system_info': {
                    'model_path': self.model_path,
                    'total_inferences': self.total_inferences,
                    'images_saved': self.images_saved,
                    'last_updated': datetime.now().isoformat(),
                    'current_camera': self.camera_index,
                    'inference_mode': 'manual',
                    'storage_base_dir': self.config['storage']['base_dir']
                },
                'recent_predictions': self.predictions_history[-100:]  # Last 100
            }
            
            with open(results_file, 'w') as f:
                json.dump(json_data, f, indent=2, default=str)
            
            logger.info(f"Results saved to {results_file}")
            
        except Exception as e:
            logger.error(f"Error saving to JSON: {e}")
    
    def archive_results(self):
        """
        Archive old results to separate folder
        """
        try:
            archive_dir = self.config['storage']['archive_dir']
            os.makedirs(archive_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_name = f"archive_{timestamp}"
            archive_path = os.path.join(archive_dir, archive_name)
            
            # Copy results.json
            results_file = self.config['storage']['results_file']
            if os.path.exists(results_file):
                shutil.copy2(results_file, f"{archive_path}_results.json")
            
            # Create summary file
            summary_file = f"{archive_path}_summary.txt"
            with open(summary_file, 'w') as f:
                f.write(f"Archive created: {timestamp}\n")
                f.write(f"Total images: {self.images_saved}\n")
                f.write(f"Total inferences: {self.total_inferences}\n")
                
                # Count by class
                class_counts = {}
                for result in self.predictions_history:
                    cls = result.get('prediction', 'Unknown')
                    class_counts[cls] = class_counts.get(cls, 0) + 1
                
                f.write("\nBy Class:\n")
                for cls, count in class_counts.items():
                    f.write(f"  {cls}: {count}\n")
            
            logger.info(f"Results archived to: {archive_path}")
            
        except Exception as e:
            logger.error(f"Error archiving results: {e}")
    
    def camera_capture_thread(self):
        """Thread for continuous camera capture"""
        logger.info("Starting camera capture thread")
        
        while self.running:
            try:
                # Check if camera switch is requested
                if self.camera_switch_requested and self.new_camera_index is not None:
                    logger.info(f"Switching camera to index {self.new_camera_index}")
                    success = self.init_camera(self.new_camera_index)
                    if success:
                        self.camera_switch_requested = False
                        self.new_camera_index = None
                        logger.info(f"Successfully switched to camera {self.camera_index}")
                    else:
                        logger.error(f"Failed to switch to camera {self.new_camera_index}")
                        self.camera_switch_requested = False
                        self.new_camera_index = None
                
                ret, frame = self.cap.read()
                
                if not ret:
                    logger.warning(f"Failed to read frame from camera {self.camera_index}")
                    time.sleep(0.1)
                    continue
                
                # Store the latest frame for manual inference
                self.last_inference_frame = frame.copy()
                
                # Put frame in queue (replace if full)
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                
                self.frame_queue.put_nowait(frame)
                
            except Exception as e:
                logger.error(f"Camera capture error: {e}")
                time.sleep(0.1)
        
        logger.info("Camera capture thread stopped")
    
    def inference_thread(self):
        """Thread for handling manual inference requests"""
        logger.info("Starting inference thread (manual mode)")
        
        while self.running:
            try:
                # Check if inference is requested
                if self.inference_requested and self.last_inference_frame is not None:
                    logger.info("Processing manual inference request...")
                    
                    # Get the latest frame
                    frame = self.last_inference_frame.copy()
                    
                    # Make prediction
                    result = self.predict(frame)
                    
                    # Save result (automatically saves to class folder)
                    self.save_result(frame, result)
                    
                    # Put result in queue for UI
                    self.prediction_queue.put(result)
                    
                    # Log the prediction
                    logger.info(
                        f"Manual Inference {self.total_inferences} (Cam {self.camera_index}): "
                        f"{result['prediction']} ({result['confidence']:.2%}) "
                        f"in {result['inference_time']:.3f}s"
                    )
                    
                    # Reset inference request flag
                    self.inference_requested = False
                
                time.sleep(0.05)  # Small delay to prevent busy waiting
                
            except Exception as e:
                logger.error(f"Inference thread error: {e}")
                self.inference_requested = False
        
        logger.info("Inference thread stopped")
    
    def display_ui(self):
        """
        Display real-time UI with camera feed and predictions
        """
        logger.info("Starting UI display")
        
        last_result = None
        last_frame = None
        
        while self.running:
            try:
                # Get latest frame if available
                if not self.frame_queue.empty():
                    last_frame = self.frame_queue.get_nowait()
                
                # Get latest prediction if available
                if not self.prediction_queue.empty():
                    last_result = self.prediction_queue.get_nowait()
                
                # Display frame if available
                if last_frame is not None:
                    display_frame = last_frame.copy()
                    height, width = display_frame.shape[:2]
                    
                    # Draw overlay
                    self.draw_overlay(display_frame, last_result)
                    
                    # Show frame
                    cv2.imshow('Edge Retina Disease Classifier - Iriun Webcam', display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:  # Q or ESC
                    logger.info("Quit requested from UI")
                    self.running = False
                    break
                
                elif key == ord('p') or key == ord(' '):  # P or Spacebar for prediction
                    # Request manual inference
                    self.request_inference()
                    logger.debug("Inference requested via keypress")
                
                elif key == ord('s') and last_frame is not None:
                    # Manual save
                    if last_result:
                        self.save_result(last_frame, last_result)
                        logger.info("Manually saved image")
                
                elif key == ord('i'):
                    # Show info
                    self.show_system_info()
                
                elif key == ord('r'):
                    # Reset/clear
                    last_result = None
                
                elif key == ord('c'):
                    # Cycle to next camera
                    self.switch_camera()
                
                elif key == ord('0'):
                    # Switch to camera 0
                    self.switch_camera(0)
                
                elif key == ord('1'):
                    # Switch to camera 1
                    self.switch_camera(1)
                
                elif key == ord('2'):
                    # Switch to camera 2
                    self.switch_camera(2)
                
                elif key == ord('n'):
                    # List available cameras
                    self.list_available_cameras()
                
                elif key == ord('a'):
                    # Archive results
                    self.archive_results()
                    logger.info("Results archived")
                
                elif key == ord('d'):
                    # Show storage directory structure
                    self.show_storage_structure()
                
            except Exception as e:
                logger.error(f"UI display error: {e}")
                time.sleep(0.1)
        
        cv2.destroyAllWindows()
        logger.info("UI display stopped")
    
    def list_available_cameras(self):
        """Test and list all available cameras"""
        print("\n" + "="*40)
        print("Testing available cameras...")
        
        for i in range(5):  # Test first 5 indices
            cap_test = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap_test.isOpened():
                ret, frame = cap_test.read()
                if ret:
                    print(f"Camera {i}: Available ({frame.shape[1]}x{frame.shape[0]})")
                else:
                    print(f"Camera {i}: Available but cannot read frames")
                cap_test.release()
            else:
                print(f"Camera {i}: Not available")
        
        print(f"Current camera: {self.camera_index}")
        print("="*40)
    
    def draw_overlay(self, frame: np.ndarray, result: Dict = None):
        """
        Draw prediction overlay on frame
        
        Args:
            frame: Image frame
            result: Prediction results
        """
        height, width = frame.shape[:2]
        
        # Draw semi-transparent overlay at top
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (width - 10, 150), (0, 0, 0), -1)  # Increased height
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw border
        border_color = (0, 255, 0)  # Default green
        
        if result:
            # Set color based on prediction
            if result['prediction'] != 'Normal' and result['prediction'] != 'Error':
                border_color = (0, 0, 255)  # Red for abnormalities
            elif result['prediction'] == 'Error':
                border_color = (0, 165, 255)  # Orange for errors
        
        cv2.rectangle(frame, (10, 10), (width - 10, 150), border_color, 2)
        
        # Draw camera info
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, f"Camera: {self.camera_index}", (20, 40), 
                   font, 0.7, (0, 255, 255), 2)
        
        # Draw mode info
        mode_text = "Mode: MANUAL (Press P/Space)"
        cv2.putText(frame, mode_text, (20, 70), 
                   font, 0.7, (255, 255, 0), 2)
        
        # Draw prediction text if available
        if result:
            prediction_text = f"Diagnosis: {result['prediction']}"
            confidence_text = f"Confidence: {result['confidence']:.2%}"
            inference_text = f"Inference #{result.get('inference_id', 0)}"
            time_text = f"Time: {result.get('inference_time', 0):.3f}s"
            
            text_color = border_color
            
            cv2.putText(frame, prediction_text, (20, 100), 
                       font, 0.7, text_color, 2)
            cv2.putText(frame, confidence_text, (20, 130), 
                       font, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, inference_text, (width - 150, 100), 
                       font, 0.6, (200, 200, 200), 1)
            cv2.putText(frame, time_text, (width - 150, 130), 
                       font, 0.6, (200, 200, 200), 1)
            
            # Add storage info
            if 'storage_dir' in result:
                storage_info = f"Saved to: {os.path.basename(os.path.dirname(result['storage_dir']))}"
                cv2.putText(frame, storage_info, (width - 300, height - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        else:
            # Show waiting message
            waiting_text = "Press P or SPACE to analyze"
            cv2.putText(frame, waiting_text, (20, 100), 
                       font, 0.7, (200, 200, 255), 2)
            
            # Show inference count
            count_text = f"Total analyses: {self.total_inferences}"
            cv2.putText(frame, count_text, (20, 130), 
                       font, 0.6, (200, 200, 200), 1)
        
        # Draw alignment crosshair
        center_x, center_y = width // 2, height // 2
        crosshair_color = (0, 255, 255)
        
        # Make crosshair blink when inference is requested
        if self.inference_requested:
            crosshair_color = (0, 0, 255) if int(time.time() * 2) % 2 == 0 else (255, 255, 255)
        
        cv2.circle(frame, (center_x, center_y), 80, crosshair_color, 2)
        cv2.line(frame, (center_x - 60, center_y), 
                (center_x + 60, center_y), crosshair_color, 2)
        cv2.line(frame, (center_x, center_y - 60), 
                (center_x, center_y + 60), crosshair_color, 2)
        
        # Draw instructions
        instructions = "Q:Quit | P/Space:Predict | S:Save | I:Info | R:Reset | C:Camera | 0-2:Switch | A:Archive"
        cv2.putText(frame, instructions, (width//2 - 250, height - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw status indicator
        status_color = (0, 255, 0) if not self.inference_requested else (0, 0, 255)
        status_text = "READY" if not self.inference_requested else "PROCESSING..."
        cv2.putText(frame, status_text, (10, height - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
    
    def get_fps(self) -> float:
        """Calculate current FPS"""
        # Simplified FPS calculation
        return 30.0  # Placeholder
    
    def show_storage_structure(self):
        """Display current storage structure"""
        print("\n" + "="*60)
        print("CURRENT STORAGE STRUCTURE")
        print("="*60)
        
        base_dir = self.config['storage']['base_dir']
        
        def print_dir_tree(startpath, prefix=""):
            contents = []
            try:
                contents = sorted(os.listdir(startpath))
            except:
                return
            
            for i, item in enumerate(contents):
                path = os.path.join(startpath, item)
                is_last = i == len(contents) - 1
                
                if os.path.isdir(path):
                    print(f"{prefix}{'└── ' if is_last else '├── '}{item}/")
                    extension = "    " if is_last else "│   "
                    print_dir_tree(path, prefix + extension)
                else:
                    print(f"{prefix}{'└── ' if is_last else '├── '}{item}")
        
        print_dir_tree(base_dir)
        print("="*60)
    
    def show_system_info(self):
        """Display system information"""
        # Count images by class
        class_counts = {}
        base_dir = self.config['storage']['base_dir']
        
        for class_name in self.class_names + ['uncertain', 'error']:
            folder_name = class_name.lower().replace(' ', '_')
            class_dir = os.path.join(base_dir, folder_name)
            
            if os.path.exists(class_dir):
                # Count all images in class directory and subdirectories
                count = 0
                for root, dirs, files in os.walk(class_dir):
                    count += len([f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                
                class_counts[class_name] = count
        
        info_text = f"""
        === EDGE RETINA CLASSIFIER SYSTEM ===
        
        Model: {os.path.basename(self.model_path)}
        Classes: {', '.join(self.class_names)}
        
        Camera: Iriun Webcam (Index {self.camera_index})
        Available Cameras: {self.available_cameras}
        Resolution: {self.camera_resolution[0]}x{self.camera_resolution[1]}
        
        INFERENCE MODE: MANUAL
        - Press P or SPACE to analyze current frame
        - No automatic predictions
        
        Statistics:
        - Total Inferences: {self.total_inferences}
        - Images Saved: {self.images_saved}
        - History Size: {len(self.predictions_history)}
        
        Storage Summary:
        Base Directory: {base_dir}
        """
        
        # Add class counts
        for class_name, count in class_counts.items():
            info_text += f"\n        {class_name}: {count} images"
        
        info_text += f"""
        
        Last Prediction: {self.predictions_history[-1]['prediction'] if self.predictions_history else 'None'}
        
        Controls:
        - P or Space: Make prediction on current frame
        - S: Save current frame with prediction
        - I: Show this info
        - R: Reset current prediction display
        - C: Cycle to next camera
        - 0, 1, 2: Switch to specific camera
        - N: List all available cameras
        - A: Archive results
        - D: Show storage structure
        - Q: Quit application
        
        Press any key to continue...
        """
        
        # Create info window
        info_window = np.zeros((600, 700, 3), dtype=np.uint8)
        
        # Draw text line by line
        y_pos = 30
        for line in info_text.strip().split('\n'):
            cv2.putText(info_window, line.strip(), (20, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_pos += 25
        
        cv2.imshow('System Information', info_window)
        cv2.waitKey(0)
        cv2.destroyWindow('System Information')
    
    def run(self):
        """
        Main run loop for the edge classifier
        """
        logger.info("Starting Edge Retina Classifier System (Manual Mode)")
        logger.info("=" * 50)
        
        # Check if camera is available
        if not self.cap or not self.cap.isOpened():
            logger.error("Camera not available. Exiting.")
            return
        
        self.running = True
        
        # Start threads
        capture_thread = threading.Thread(target=self.camera_capture_thread, daemon=True)
        inference_thread = threading.Thread(target=self.inference_thread, daemon=True)
        
        capture_thread.start()
        inference_thread.start()
        
        logger.info("System started in MANUAL mode. Press 'P' or SPACE to make predictions.")
        logger.info(f"Images will be saved to: {self.config['storage']['base_dir']}")
        logger.info("=" * 50)
        
        # Run UI in main thread
        try:
            self.display_ui()
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources"""
        logger.info("Cleaning up resources...")
        
        self.running = False
        
        # Release camera
        if self.cap:
            self.cap.release()
        
        # Save final results
        self.save_to_json()
        
        # Archive results
        self.archive_results()
        
        # Close OpenCV windows
        cv2.destroyAllWindows()
        
        # Display final summary
        self.display_final_summary()
        
        logger.info("Cleanup complete. System stopped.")
    
    def display_final_summary(self):
        """Display final summary before exit"""
        print("\n" + "="*60)
        print("FINAL SESSION SUMMARY")
        print("="*60)
        print(f"Total inferences made: {self.total_inferences}")
        print(f"Total images saved: {self.images_saved}")
        print(f"Storage location: {self.config['storage']['base_dir']}")
        print("\nImages organized by class in:")
        
        base_dir = self.config['storage']['base_dir']
        for class_name in self.class_names + ['uncertain', 'error']:
            folder_name = class_name.lower().replace(' ', '_')
            class_dir = os.path.join(base_dir, folder_name)
            
            if os.path.exists(class_dir):
                count = 0
                for root, dirs, files in os.walk(class_dir):
                    count += len([f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                
                if count > 0:
                    print(f"  • {folder_name}/ : {count} images")
        
        print(f"\nResults archived to: {self.config['storage']['archive_dir']}")
        print("="*60)

def main():
    """Main entry point"""
    print("\n" + "="*60)
    print("EDGE RETINA DISEASE CLASSIFIER SYSTEM")
    print("TIER 1: Mobile/Edge Device with Iriun Webcam")
    print("="*60)
    print("\nIMPORTANT: Images are automatically organized by class!")
    print("Storage structure:")
    print("  captured_images/")
    print("  ├── normal/")
    print("  │   ├── high/     (confidence >= 0.85)")
    print("  │   ├── medium/   (0.60 <= confidence < 0.85)")
    print("  │   └── low/      (confidence < 0.60)")
    print("  ├── diabetic_retinopathy/")
    print("  ├── glaucoma/")
    print("  ├── cataract/")
    print("  ├── uncertain/    (confidence < 0.50)")
    print("  └── error/        (failed predictions)")
    print("")
    print("Requirements:")
    print("1. Iriun Webcam running on phone and computer")
    print("2. Trained model in models/retina_classifier_enhanced.h5")
    print("3. Python packages installed (see requirements.txt)")
    print("\nControls (MANUAL MODE):")
    print("  P or SPACE - Make prediction on current frame")
    print("  S - Save current frame with prediction")
    print("  I - Show system information")
    print("  R - Reset current prediction display")
    print("  C - Cycle to next camera (0,1,2)")
    print("  0,1,2 - Switch to specific camera")
    print("  N - List all available cameras")
    print("  A - Archive results")
    print("  D - Show storage structure")
    print("  Q - Quit application")
    print("\nNote: Predictions only happen when you press P or SPACE")
    print("      Images are automatically saved to class folders")
    print("="*60)
    
    try:
        # Create and run classifier
        classifier = EdgeRetinaClassifier()
        classifier.run()
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nPlease make sure:")
        print("1. Model file exists at: models/retina_classifier_enhanced.h5")
        print("2. Iriun Webcam is installed and running")
        print("3. Camera is connected")
        
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        print("\n" + "="*60)
        print("System terminated")
        print("="*60)

if __name__ == "__main__":
    main()