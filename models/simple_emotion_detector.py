import cv2
import numpy as np
import random

class SimpleEmotionDetector:
    def __init__(self):
        self.emotion_labels = {
            0: 'Angry', 1: 'Disgust', 2: 'Fear', 3: 'Happy',
            4: 'Sad', 5: 'Surprise', 6: 'Neutral'
        }
        
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        print("Simple emotion detector initialized")
        print("WARNING: Uses random predictions for testing")

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return faces, gray

    def predict_emotion(self, face_img):
        emotion_index = random.randint(0, 6)
        confidence = random.uniform(60.0, 95.0)
        emotion = self.emotion_labels[emotion_index]
        return emotion, confidence

    def detect_emotions(self, frame):
        faces, gray = self.detect_faces(frame)
        emotions = []
        
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            emotion, confidence = self.predict_emotion(face_img)
            emotions.append(((x, y, w, h), emotion, confidence))
        
        return emotions
