# fixed_windows_setup.py - Windows-compatible setup with dependency resolution

import os
import sys
import subprocess

def fix_numpy_conflicts():
    """Fix NumPy version conflicts"""
    print("Fixing NumPy version conflicts...")
    
    try:
        # Install compatible NumPy version for TensorFlow
        print("Installing NumPy 1.26.4 (compatible with TensorFlow)...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "numpy==1.26.4", "--force-reinstall", "--no-deps"
        ])
        print("✓ NumPy 1.26.4 installed")
        
        # Reinstall TensorFlow to ensure compatibility
        print("Reinstalling TensorFlow...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "tensorflow==2.16.2", "--no-cache-dir"
        ])
        print("✓ TensorFlow 2.16.2 installed")
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error fixing NumPy conflicts: {e}")
        return False

def create_simple_files():
    """Create simple test files without Unicode issues"""
    
    # Create simple emotion detector
    simple_detector = """# models/simple_emotion_detector.py - Testing version without TensorFlow

import cv2
import numpy as np
import random
import os
import sys

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

class SimpleEmotionDetector:
    def __init__(self):
        self.emotion_labels = {
            0: 'Angry', 1: 'Disgust', 2: 'Fear', 3: 'Happy',
            4: 'Sad', 5: 'Surprise', 6: 'Neutral'
        }
        
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        print("Simple emotion detector initialized (Testing mode)")
        print("WARNING: This uses random predictions for testing only")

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
"""

    # Create simple main file
    simple_main = """# main_simple.py - Testing version

import cv2
import numpy as np
import os
import sys
from datetime import datetime
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from models.simple_emotion_detector import SimpleEmotionDetector
    from utils.config import Config
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure all files are in the correct directories")
    sys.exit(1)

# Simple database handler for testing
class SimpleDBHandler:
    def __init__(self):
        self.log_file = "emotion_logs.txt"
        print("Using simple file-based logging")
    
    def log_emotion(self, emotion, confidence, user_id=None):
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_entry = f"{timestamp},{emotion},{confidence:.2f},{user_id or 'None'}\\n"
            with open(self.log_file, "a", encoding='utf-8') as f:
                f.write(log_entry)
            return True
        except Exception as e:
            print(f"Logging error: {e}")
            return False
    
    def reset_database(self):
        try:
            if os.path.exists(self.log_file):
                os.remove(self.log_file)
            print("Log file reset")
            return True
        except:
            return False

class EmotionDetectionApp:
    def __init__(self, user_id=None, save_snapshots=True):
        self.user_id = user_id
        self.save_snapshots = save_snapshots
        
        self.emotion_detector = SimpleEmotionDetector()
        self.db_handler = SimpleDBHandler()
        
        if self.save_snapshots:
            os.makedirs("snapshots", exist_ok=True)
        
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise ValueError("Could not open webcam")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("="*50)
        print("EMOTION DETECTION SYSTEM - TESTING MODE")
        print("WARNING: Using random predictions for testing")
        print("="*50)
        print("Controls: 'q' quit, 's' save snapshot, 'r' reset logs")
        print("="*50)

    def save_snapshot(self, frame, face_coords, emotion, confidence):
        if not self.save_snapshots:
            return
        
        x, y, w, h = face_coords
        face_img = frame[y:y+h, x:x+w]
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"snapshots/{emotion}_{confidence:.1f}_{timestamp}.jpg"
        
        cv2.imwrite(filename, face_img)
        print(f"Snapshot saved: {filename}")

    def draw_emotion_info(self, frame, face_coords, emotion, confidence):
        x, y, w, h = face_coords
        
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        emotion_text = f"{emotion}: {confidence:.1f}% (TEST)"
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        cv2.rectangle(frame, (x, y - 30), (x + 200, y), (0, 255, 0), -1)
        cv2.putText(frame, emotion_text, (x, y - 10), font, 0.6, (0, 0, 0), 2)
        
        if self.user_id:
            cv2.putText(frame, f"User: {self.user_id}", (10, 30), font, 0.6, (255, 255, 255), 2)
        
        cv2.putText(frame, "TEST MODE - Random Predictions", (10, frame.shape[0] - 20), 
                   font, 0.5, (0, 0, 255), 1)

    def run(self):
        frame_count = 0
        emotions = []
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame_count += 1
                frame = cv2.flip(frame, 1)
                
                if frame_count % 10 == 0:
                    emotions = self.emotion_detector.detect_emotions(frame)
                
                for face_coords, emotion, confidence in emotions:
                    self.draw_emotion_info(frame, face_coords, emotion, confidence)
                    
                    if frame_count % 30 == 0:
                        self.db_handler.log_emotion(emotion, confidence, self.user_id)
                
                cv2.imshow('Emotion Detection - TEST MODE', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s') and emotions:
                    face_coords, emotion, confidence = emotions[0]
                    self.save_snapshot(frame, face_coords, emotion, confidence)
                elif key == ord('r'):
                    self.db_handler.reset_database()
                
        except KeyboardInterrupt:
            print("\\nShutting down...")
        finally:
            self.cleanup()

    def cleanup(self):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Cleanup completed")

def main():
    parser = argparse.ArgumentParser(description='Emotion Detection - Test Mode')
    parser.add_argument('--user-id', type=str, help='User ID for logging')
    parser.add_argument('--no-snapshots', action='store_true', help='Disable snapshots')
    
    args = parser.parse_args()
    
    try:
        app = EmotionDetectionApp(
            user_id=args.user_id,
            save_snapshots=not args.no_snapshots
        )
        app.run()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
"""

    # Create simple config
    simple_config = """# utils/config.py - Simple configuration

import os

class Config:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(PROJECT_ROOT, 'pretrained_models', 'fer2013_model.h5')
    SNAPSHOTS_DIR = os.path.join(PROJECT_ROOT, 'snapshots')
    
    # Database settings (not used in simple version)
    DB_HOST = 'localhost'
    DB_NAME = 'emotion_detection'
    DB_USER = 'root'
    DB_PASSWORD = ''
    DB_PORT = 3306
"""

    # Write files with proper encoding
    files_to_create = [
        ('models/simple_emotion_detector.py', simple_detector),
        ('main_simple.py', simple_main),
        ('utils/config.py', simple_config)
    ]
    
    for filepath, content in files_to_create:
        # Create directory if needed
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Write file with UTF-8 encoding
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✓ Created {filepath}")
        except Exception as e:
            print(f"✗ Error creating {filepath}: {e}")

    # Create __init__.py files
    for directory in ['models', 'database', 'utils']:
        os.makedirs(directory, exist_ok=True)
        init_file = os.path.join(directory, '__init__.py')
        with open(init_file, 'w', encoding='utf-8') as f:
            f.write("# Package initialization\\n")

def test_camera():
    """Test camera functionality"""
    print("Testing camera...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print("✓ Camera test successful")
                cap.release()
                return True
        cap.release()
    except Exception as e:
        print(f"✗ Camera test failed: {e}")
    return False

def main():
    print("="*60)
    print("FIXED WINDOWS SETUP FOR EMOTION DETECTION")
    print("="*60)
    
    print("Choose your approach:")
    print("1. Fix NumPy/TensorFlow conflicts (for real AI)")
    print("2. Create testing version only (random predictions)")
    print("3. Both")
    
    choice = input("Enter choice (1/2/3): ").strip()
    
    if choice in ['1', '3']:
        print("\\nFixing NumPy/TensorFlow conflicts...")
        success = fix_numpy_conflicts()
        if success:
            print("✓ Dependencies fixed - you can now use the full version")
        else:
            print("✗ Could not fix dependencies - use testing version")
    
    if choice in ['2', '3']:
        print("\\nCreating testing version...")
        create_simple_files()
        print("✓ Testing version created")
    
    # Test camera
    test_camera()
    
    print("\\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    
    if choice in ['1', '3']:
        print("If dependency fix worked, try:")
        print("  python main.py --help")
        print("")
    
    if choice in ['2', '3']:
        print("Test the system with:")
        print("  python main_simple.py")
        print("  python main_simple.py --user-id test_user")
        print("")
    
    print("The testing version will:")
    print("- Show camera feed")
    print("- Detect faces") 
    print("- Show random emotion predictions")
    print("- Save snapshots")
    print("- Log to text file")
    print("="*60)

if __name__ == "__main__":
    main()