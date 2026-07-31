# EmotionTraining
demo video:
https://drive.google.com/file/d/1yTXwDlL7xVRZ__IMqYU-eIglY7fiQwlP/view?usp=sharing\

A real-time facial emotion recognition system built with **PyTorch**, **OpenCV**, and **Flask**. The project includes both a training pipeline for creating an emotion classification model and a web server that performs live emotion detection from a webcam.

## Features

- Real-time facial emotion detection
- Live webcam streaming through a Flask web interface
- Face detection using OpenCV Haar Cascades
- Deep learning with PyTorch
- GPU acceleration with CUDA (when available)
- Mixed precision (AMP) training support
- Data augmentation for improved model generalization
- Automatic model checkpoint saving
- Live FPS display during inference

---

## Supported Emotions

The model predicts seven facial emotion classes:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

> The exact class names are loaded directly from the trained model checkpoint.

---

## Project Structure

```
EmotionTraining/
│
├── models/
│   └── emotion_resnet18_v4.pth
│
├── train/
│   ├── angry/
│   ├── happy/
│   ├── neutral/
│   └── ...
│
├── test/
│   ├── angry/
│   ├── happy/
│   ├── neutral/
│   └── ...
│
├── emotion_server.py
├── train_model.py
├── haarcascade_frontalface_default.xml
└── README.md
```

---

## Requirements

- Python 3.10+
- PyTorch
- TorchVision
- OpenCV
- Flask

Install dependencies:

```bash
pip install torch torchvision flask opencv-python
```

If using an NVIDIA GPU, install the CUDA version of PyTorch from:

https://pytorch.org

---

## Training

Place your dataset into the following structure:

```
train/
    angry/
    disgust/
    fear/
    happy/
    neutral/
    sad/
    surprise/

test/
    angry/
    disgust/
    fear/
    happy/
    neutral/
    sad/
    surprise/
```

Start training:

```bash
python train_model.py
```

Training features include:

- EfficientNet-B0 backbone
- Transfer learning
- Automatic backbone unfreezing
- Mixed precision (AMP)
- AdamW optimizer
- Label smoothing
- Class-weighted loss
- Learning rate scheduling
- Extensive image augmentation
- Automatic checkpoint saving

The best-performing model is saved as:

```
models/emotion_resnet18_v4.pth
```

---

## Live Emotion Detection

Run the Flask server:

```bash
python emotion_server.py
```

Open your browser:

```
http://localhost:5000
```

The application will:

- Start the webcam
- Detect faces
- Classify facial emotions
- Display confidence scores
- Stream video in real time

---

## Model Pipeline

```
Webcam
    │
    ▼
Face Detection
(OpenCV Haar Cascade)
    │
    ▼
Face Crop
    │
    ▼
Image Preprocessing
    │
    ▼
PyTorch Neural Network
    │
    ▼
Emotion Prediction
    │
    ▼
Confidence Score
    │
    ▼
Live Flask Video Stream
```

---

## Data Augmentation

Training includes several augmentation techniques to improve robustness:

- Horizontal flipping
- Random rotation
- Random affine transformations
- Perspective distortion
- Brightness adjustment
- Contrast adjustment
- Gaussian blur
- Random erasing

---

## Performance Optimizations

The live server includes several optimizations:

- CUDA acceleration
- Half-resolution face detection
- Face tracking between frames
- JPEG compression
- MJPEG streaming
- Inference every other frame for improved FPS

---

## Technologies Used

- Python
- PyTorch
- TorchVision
- OpenCV
- Flask
- CUDA
- EfficientNet
- ResNet

---

## Future Improvements

Potential enhancements include:

- Replace Haar Cascade with RetinaFace or YOLO face detection
- Multi-face emotion tracking
- TensorRT optimization for Jetson devices
- ONNX model export
- REST API for emotion prediction
- Emotion history graphs
- Recording and analytics
- Mobile deployment

---

## License

This project is provided for educational and research purposes.

---

## Author

Developed by **James**.
