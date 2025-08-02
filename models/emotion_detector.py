
# =============================================================================
# models/emotion_detector.py - Emotion detection module
# =============================================================================

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import sys

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.config import Config

class EmotionDetector:
    def __init__(self):
        # Emotion labels for FER2013 dataset
        self.emotion_labels = {
            0: 'Angry',
            1: 'Disgust',
            2: 'Fear',
            3: 'Happy',
            4: 'Sad',
            5: 'Surprise',
            6: 'Neutral'
        }
        
        # Initialize face cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Load emotion detection model
        self.model = self.load_emotion_model()
        
        print("Emotion detector initialized successfully")

    def load_emotion_model(self):
        """Load pretrained emotion detection model"""
        model_path = Config.MODEL_PATH
        
        if not os.path.exists(model_path):
            print(f"Model not found at {model_path}")
            print("Creating a simple CNN model for demonstration...")
            return self.create_demo_model()
        
        try:
            model = load_model(model_path)
            print(f"Loaded model from {model_path}")
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Creating demo model instead...")
            return self.create_demo_model()

    def create_demo_model(self):
        """Create a simple CNN model for demonstration"""
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
        
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(7, activation='softmax')  # 7 emotion classes
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Initialize with random weights (for demo purposes)
        print("Using demo model with random weights")
        print("For real emotion detection, please provide a trained FER2013 model")
        
        return model

    def preprocess_face(self, face_img):
        """Preprocess face image for emotion detection"""
        # Resize to 48x48 (FER2013 standard)
        face_img = cv2.resize(face_img, (48, 48))
        
        # Convert to grayscale if needed
        if len(face_img.shape) == 3:
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        
        # Normalize pixel values
        face_img = face_img / 255.0
        
        # Reshape for model input
        face_img = face_img.reshape(1, 48, 48, 1)
        
        return face_img

    def detect_faces(self, frame):
        """Detect faces in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return faces, gray

    def predict_emotion(self, face_img):
        """Predict emotion from face image"""
        # Preprocess face
        processed_face = self.preprocess_face(face_img)
        
        # Make prediction
        predictions = self.model.predict(processed_face, verbose=0)
        
        # Get emotion with highest confidence
        emotion_index = np.argmax(predictions[0])
        confidence = np.max(predictions[0]) * 100
        
        emotion = self.emotion_labels[emotion_index]
        
        return emotion, confidence

    def detect_emotions(self, frame):
        """Detect emotions in all faces in frame"""
        faces, gray = self.detect_faces(frame)
        emotions = []
        
        for (x, y, w, h) in faces:
            # Extract face region
            face_img = gray[y:y+h, x:x+w]
            
            # Predict emotion
            emotion, confidence = self.predict_emotion(face_img)
            
            emotions.append(((x, y, w, h), emotion, confidence))
        
        return emotions