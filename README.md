# Disaster Detection Model

This repository contains the machine learning model for disaster detection, developed as part of the AeroTHON competition conducted by SAE India. This is a standalone ML model repository separated from the main drone project for easier understanding and testing.

## About AeroTHON

This model was created for the AeroTHON Drone Project 2025, a competition organized by SAE India. The complete drone software system can be found in the main repository:

https://github.com/rangabharathkumar/AeroTHON_Drone_project_2k25

The main repository contains all the drone control software, hardware integration, and mission planning systems. This repository focuses specifically on the disaster detection machine learning model.

## Project Overview

The disaster detection model is designed to identify various disaster scenarios from aerial imagery captured by drones. The model uses deep learning techniques to classify different types of disasters including fire, flood, earthquake damage, and other emergency situations.

## Model Architecture

The project includes two model architectures:

1. **Enhanced EmergencyNet** - A custom CNN architecture with residual blocks and attention mechanisms
   - Uses residual connections for better gradient flow
   - Implements Squeeze-and-Excitation attention blocks
   - Optimized for disaster classification tasks

2. **ACFF-based Model** - Atrous Convolution Feature Fusion model
   - Lightweight architecture using depthwise convolutions
   - Multi-scale feature extraction with different dilation rates
   - Efficient for deployment on edge devices

## Dataset

The model is trained on the AIDER dataset with custom augmentation techniques including:
- Random shadows
- Perspective transformations
- Grid distortions
- Color jittering
- Gaussian noise
- Rotation and scaling
- Blur and grayscale conversions

## Repository Contents

- `disaster_model.py` - Enhanced EmergencyNet model architecture with residual blocks and attention mechanisms
- `model.py` - ACFF-based lightweight disaster detection model
- `train_enhanced.py` - Training script with data augmentation and callbacks
- `augment.py` - Custom augmentation pipeline using Albumentations library
- `disaster_model.pt` - Trained model weights (PyTorch format)
- `results/` - Training results and evaluation metrics
  - `accuracy_plot.png` - Training and validation accuracy curves
  - `disaster_acff_model.h5` - Trained Keras model
  - `output_with_predictions.mp4` - Sample predictions video
- `images/` - Test images for model evaluation

## Training Details

- **Input Size**: 224x224 pixels
- **Batch Size**: 32
- **Epochs**: 100 (with early stopping)
- **Optimizer**: Adam with learning rate scheduling
- **Loss Function**: Categorical cross-entropy
- **Number of Classes**: 5 disaster categories

## Model Features

- Residual connections for improved training stability
- Batch normalization for faster convergence
- Dropout layers for regularization
- L2 weight regularization to prevent overfitting
- Learning rate reduction on plateau
- Early stopping to prevent overtraining
- TensorBoard logging for training visualization

## Requirements

```
tensorflow>=2.8.0
albumentations
numpy
opencv-python
```

## Usage

### Training the Model

To train the model from scratch:

```python
python train_enhanced.py
```

Make sure to update the `DATA_DIR` variable in the script to point to your dataset location.

### Loading Pre-trained Model

```python
import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model('results/disaster_acff_model.h5')

# Make predictions
predictions = model.predict(your_image_data)
```

## Testing

Test images are provided in the `images/` directory. You can use these to evaluate the model's performance on various disaster scenarios.

## Integration with Drone System

This model is designed to be integrated with the main drone system for real-time disaster detection during autonomous flights. The model outputs are used by the drone's mission control system to identify disaster areas and coordinate response actions.

For complete system integration and deployment instructions, refer to the main drone project repository.

## Performance

The model has been trained with enhanced data augmentation techniques to improve generalization. Training results including accuracy plots and sample predictions are available in the `results/` directory.

## Related Repositories

This is one of three ML models used in the AeroTHON drone project:

1. **Disaster Detection Model** (this repository)
   - https://github.com/rangabharathkumar/Disaster_detection_model.git

2. **Helipad/Target Detection Model**
   - https://github.com/rangabharathkumar/Object_Detection_model.git

3. **Payload Drop Point Detection Model**
   - https://github.com/rangabharathkumar/Payload_Drop_Point_Detection_Model.git

## Notes

- This repository contains only the ML model, training code, and test results
- For complete drone system functionality, hardware integration is required
- The model is optimized for deployment on Raspberry Pi and similar edge devices
- All training was performed using the AIDER dataset with custom augmentation

## Author

Ranga Bharath Kumar

## Competition

AeroTHON 2025 - SAE India

## License

This project was developed for the AeroTHON competition organized by SAE India.
