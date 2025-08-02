# direct_setup.py - Create files directly without path issues

import os

def create_directories():
    """Create all necessary directories"""
    dirs = ['models', 'database', 'utils', 'snapshots', 'pretrained_models']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"✓ Created directory: {d}")

def create_init_files():
    """Create __init__.py files"""
    for d in ['models', 'database', 'utils']:
        with open(f"{d}/__init__.py", 'w') as f:
            f.write("# Package initialization\n")
        print(f"✓ Created {d}/__init__.py")

def create_simple_detector():
    """Create the simple emotion detector"""
    code = '''import cv2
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
'''
    
    with open('models/simple_emotion_detector.py', 'w') as f:
        f.write(code)
    print("✓ Created models/simple_emotion_detector.py")

def create_config():
    """Create config file"""
    code = '''import os

class Config:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    SNAPSHOTS_DIR = "snapshots"
    
    # Database settings
    DB_HOST = 'localhost'
    DB_NAME = 'emotion_detection'
    DB_USER = 'root'
    DB_PASSWORD = ''
    DB_PORT = 3306
'''
    
    with open('utils/config.py', 'w') as f:
        f.write(code)
    print("✓ Created utils/config.py")

def create_main_test():
    """Create main test file"""
    code = '''import cv2
import sys
import os
from datetime import datetime
import argparse

# Import our modules
sys.path.append('.')
from models.simple_emotion_detector import SimpleEmotionDetector

class SimpleLogger:
    def __init__(self):
        self.log_file = "emotion_logs.txt"
        print("Using simple file logging")
    
    def log_emotion(self, emotion, confidence, user_id=None):
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            line = f"{timestamp},{emotion},{confidence:.1f},{user_id or 'None'}\\n"
            with open(self.log_file, "a") as f:
                f.write(line)
            return True
        except Exception as e:
            print(f"Log error: {e}")
            return False
    
    def reset_database(self):
        if os.path.exists(self.log_file):
            os.remove(self.log_file)
            print("Logs cleared")

class EmotionApp:
    def __init__(self, user_id=None, save_snapshots=True):
        self.user_id = user_id
        self.save_snapshots = save_snapshots
        self.detector = SimpleEmotionDetector()
        self.logger = SimpleLogger()
        
        os.makedirs("snapshots", exist_ok=True)
        
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise ValueError("Cannot open camera")
        
        print("="*50)
        print("EMOTION DETECTION - TEST MODE")
        print("Controls: q=quit, s=snapshot, r=reset logs")
        print("="*50)

    def save_snapshot(self, frame, coords, emotion, confidence):
        if not self.save_snapshots:
            return
        
        x, y, w, h = coords
        face = frame[y:y+h, x:x+w]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"snapshots/{emotion}_{confidence:.0f}_{timestamp}.jpg"
        cv2.imwrite(filename, face)
        print(f"Saved: {filename}")

    def draw_info(self, frame, coords, emotion, confidence):
        x, y, w, h = coords
        
        # Draw face box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Draw emotion text
        text = f"{emotion}: {confidence:.0f}% (TEST)"
        cv2.rectangle(frame, (x, y - 30), (x + 220, y), (0, 255, 0), -1)
        cv2.putText(frame, text, (x + 5, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Draw user info
        if self.user_id:
            cv2.putText(frame, f"User: {self.user_id}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw warning
        cv2.putText(frame, "TEST MODE - Random Predictions", (10, frame.shape[0] - 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    def run(self):
        frame_count = 0
        emotions = []
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame_count += 1
                frame = cv2.flip(frame, 1)  # Mirror effect
                
                # Detect emotions every 10 frames
                if frame_count % 10 == 0:
                    emotions = self.detector.detect_emotions(frame)
                
                # Draw all detected emotions
                for coords, emotion, confidence in emotions:
                    self.draw_info(frame, coords, emotion, confidence)
                    
                    # Log occasionally
                    if frame_count % 60 == 0:  # Every 60 frames
                        self.logger.log_emotion(emotion, confidence, self.user_id)
                
                cv2.imshow('Emotion Detection - Testing', frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s') and emotions:
                    coords, emotion, confidence = emotions[0]
                    self.save_snapshot(frame, coords, emotion, confidence)
                elif key == ord('r'):
                    self.logger.reset_database()
                
        except KeyboardInterrupt:
            print("\\nStopping...")
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            print("Cleanup done")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--user-id', help='User ID for logging')
    parser.add_argument('--no-snapshots', action='store_true', help='Disable snapshots')
    args = parser.parse_args()
    
    try:
        app = EmotionApp(
            user_id=args.user_id,
            save_snapshots=not args.no_snapshots
        )
        app.run()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
'''
    
    with open('test_emotion.py', 'w') as f:
        f.write(code)
    print("✓ Created test_emotion.py")

def test_imports():
    """Test if we can import everything"""
    print("Testing imports...")
    try:
        import cv2
        print("✓ OpenCV imported")
    except ImportError:
        print("✗ OpenCV not found - install with: pip install opencv-python")
        return False
    
    try:
        import numpy
        print("✓ NumPy imported")
    except ImportError:
        print("✗ NumPy not found - install with: pip install numpy")
        return False
    
    return True

def test_camera():
    """Test camera"""
    print("Testing camera...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print("✓ Camera working")
                cap.release()
                return True
        cap.release()
    except:
        pass
    
    print("✗ Camera not working")
    return False

def main():
    print("="*50)
    print("DIRECT SETUP - EMOTION DETECTION")
    print("="*50)
    
    print("Step 1: Creating directories...")
    create_directories()
    
    print("\\nStep 2: Creating Python files...")
    create_init_files()
    create_simple_detector()
    create_config()
    create_main_test()
    
    print("\\nStep 3: Testing system...")
    imports_ok = test_imports()
    camera_ok = test_camera()
    
    print("\\n" + "="*50)
    print("SETUP COMPLETE!")
    print("="*50)
    
    if imports_ok and camera_ok:
        print("✓ Everything looks good!")
        print("\\nRun the test:")
        print("  python test_emotion.py")
        print("\\nWith options:")
        print("  python test_emotion.py --user-id myname")
        print("  python test_emotion.py --no-snapshots")
    else:
        if not imports_ok:
            print("⚠ Install missing packages:")
            print("  pip install opencv-python numpy")
        if not camera_ok:
            print("⚠ Check camera connection")
        print("\\nThen run: python test_emotion.py")
    
    print("="*50)

if __name__ == "__main__":
    main()