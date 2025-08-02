import cv2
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
            line = f"{timestamp},{emotion},{confidence:.1f},{user_id or 'None'}\n"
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
            print("\nStopping...")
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
