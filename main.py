
# =============================================================================
# main.py - Main entry point
# =============================================================================

import cv2
import numpy as np
import os
import sys
from datetime import datetime
import argparse

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.emotion_detector import EmotionDetector
from database.db_handler import DatabaseHandler
from utils.config import Config

class EmotionDetectionApp:
    def __init__(self, user_id=None, save_snapshots=True):
        self.user_id = user_id
        self.save_snapshots = save_snapshots
        
        # Initialize components
        self.emotion_detector = EmotionDetector()
        self.db_handler = DatabaseHandler()
        
        # Create snapshots directory
        if self.save_snapshots:
            os.makedirs(Config.SNAPSHOTS_DIR, exist_ok=True)
        
        # Initialize webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise ValueError("Could not open webcam")
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Emotion Detection System initialized successfully!")
        print("Press 'q' to quit, 's' to save snapshot, 'r' to reset database")

    def save_snapshot(self, frame, face_coords, emotion, confidence):
        """Save face snapshot with emotion label"""
        if not self.save_snapshots:
            return
        
        x, y, w, h = face_coords
        face_img = frame[y:y+h, x:x+w]
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{emotion}_{confidence:.2f}_{timestamp}.jpg"
        filepath = os.path.join(Config.SNAPSHOTS_DIR, filename)
        
        cv2.imwrite(filepath, face_img)
        print(f"Snapshot saved: {filename}")

    def draw_emotion_info(self, frame, face_coords, emotion, confidence):
        """Draw emotion information on frame"""
        x, y, w, h = face_coords
        
        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Prepare text
        emotion_text = f"{emotion}: {confidence:.2f}%"
        
        # Calculate text size and position
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        
        (text_w, text_h), baseline = cv2.getTextSize(emotion_text, font, font_scale, thickness)
        
        # Draw background rectangle for text
        cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w, y), (0, 255, 0), -1)
        
        # Draw text
        cv2.putText(frame, emotion_text, (x, y - 5), font, font_scale, (0, 0, 0), thickness)
        
        # Draw user ID if provided
        if self.user_id:
            user_text = f"User: {self.user_id}"
            cv2.putText(frame, user_text, (10, 30), font, 0.6, (255, 255, 255), 2)

    def run(self):
        """Main application loop"""
        frame_count = 0
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to capture frame")
                    break
                
                frame_count += 1
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect emotions (process every 3rd frame for performance)
                if frame_count % 3 == 0:
                    emotions = self.emotion_detector.detect_emotions(frame)
                    
                    # Process each detected face
                    for face_coords, emotion, confidence in emotions:
                        # Draw emotion info on frame
                        self.draw_emotion_info(frame, face_coords, emotion, confidence)
                        
                        # Log to database
                        try:
                            self.db_handler.log_emotion(
                                emotion=emotion,
                                confidence=confidence,
                                user_id=self.user_id
                            )
                        except Exception as e:
                            print(f"Database logging error: {e}")
                
                # Display frame
                cv2.imshow('Emotion Detection System', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s') and emotions:
                    # Save snapshot of first detected face
                    face_coords, emotion, confidence = emotions[0]
                    self.save_snapshot(frame, face_coords, emotion, confidence)
                elif key == ord('r'):
                    # Reset database
                    self.db_handler.reset_database()
                    print("Database reset!")
                
        except KeyboardInterrupt:
            print("\nShutting down...")
        
        finally:
            self.cleanup()

    def cleanup(self):
        """Clean up resources"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Resources cleaned up successfully")

def main():
    parser = argparse.ArgumentParser(description='Facial Emotion Detection System')
    parser.add_argument('--user-id', type=str, help='Optional user ID for database logging')
    parser.add_argument('--no-snapshots', action='store_true', help='Disable snapshot saving')
    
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
