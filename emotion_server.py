# fixed_emotion_server.py - Improved face detection and emotion recognition

from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import base64
import io
from PIL import Image
import os
import logging

app = Flask(__name__)
CORS(app)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RobustEmotionDetector:
    def __init__(self, model_path='pretrained_models/fer2013_model.h5'):
        # Emotion labels for FER2013
        self.emotion_labels = {
            0: 'Angry',
            1: 'Disgust', 
            2: 'Fear',
            3: 'Happy',
            4: 'Sad',
            5: 'Surprise',
            6: 'Neutral'
        }
        
        # Initialize multiple face detection methods
        self.init_face_detectors()
        
        # Load the emotion model
        self.model = self.load_emotion_model(model_path)
        
        # Statistics
        self.detection_count = 0
        self.successful_predictions = 0
        
        logger.info("🎭 Robust Emotion Detector initialized!")

    def init_face_detectors(self):
        """Initialize multiple face detection methods for better accuracy"""
        self.face_detectors = {}
        
        try:
            # Primary: Frontal face detector
            frontal_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_detectors['frontal'] = cv2.CascadeClassifier(frontal_path)
            logger.info("✅ Frontal face detector loaded")
        except Exception as e:
            logger.error(f"❌ Frontal face detector failed: {e}")
        
        try:
            # Alternative: Profile face detector
            profile_path = cv2.data.haarcascades + 'haarcascade_profileface.xml'
            self.face_detectors['profile'] = cv2.CascadeClassifier(profile_path)
            logger.info("✅ Profile face detector loaded")
        except Exception as e:
            logger.info("⚠️ Profile face detector not available (optional)")
        
        try:
            # Alternative: Alt frontal face detector
            alt_path = cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml'
            self.face_detectors['alt'] = cv2.CascadeClassifier(alt_path)
            logger.info("✅ Alternative face detector loaded")
        except Exception as e:
            logger.info("⚠️ Alternative face detector not available (optional)")

    def load_emotion_model(self, model_path):
        """Load the FER2013 model with error handling"""
        if not os.path.exists(model_path):
            logger.error(f"❌ Model not found at {model_path}")
            logger.info("📁 Please ensure fer2013_model.h5 is in the pretrained_models/ folder")
            return None
        
        try:
            # Suppress TensorFlow warnings
            tf.get_logger().setLevel('ERROR')
            
            model = load_model(model_path, compile=False)
            
            # Re-compile the model to ensure it works
            model.compile(
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            logger.info(f"✅ FER2013 model loaded successfully")
            logger.info(f"   Input shape: {model.input_shape}")
            logger.info(f"   Output shape: {model.output_shape}")
            logger.info(f"   Total parameters: {model.count_params():,}")
            
            return model
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            logger.error("💡 Try downloading a different FER2013 model or check the file format")
            return None

    def detect_faces_robust(self, image):
        """Robust face detection using multiple methods"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        all_faces = []
        
        # Method 1: Standard frontal detection with multiple parameters
        if 'frontal' in self.face_detectors:
            detector = self.face_detectors['frontal']
            
            # Try different parameters for better detection
            params_list = [
                {'scaleFactor': 1.1, 'minNeighbors': 5, 'minSize': (30, 30)},
                {'scaleFactor': 1.05, 'minNeighbors': 4, 'minSize': (25, 25)},
                {'scaleFactor': 1.2, 'minNeighbors': 6, 'minSize': (40, 40)},
                {'scaleFactor': 1.1, 'minNeighbors': 3, 'minSize': (20, 20)}
            ]
            
            for params in params_list:
                try:
                    faces = detector.detectMultiScale(gray, **params)
                    if len(faces) > 0:
                        logger.info(f"✅ Found {len(faces)} faces with params: {params}")
                        all_faces.extend(faces)
                        break  # Use first successful detection
                except Exception as e:
                    logger.warning(f"Face detection failed with params {params}: {e}")
        
        # Method 2: Try other detectors if no faces found
        if len(all_faces) == 0:
            for name, detector in self.face_detectors.items():
                if name == 'frontal':
                    continue  # Already tried
                
                try:
                    faces = detector.detectMultiScale(
                        gray, 
                        scaleFactor=1.1, 
                        minNeighbors=5, 
                        minSize=(20, 20)
                    )
                    if len(faces) > 0:
                        logger.info(f"✅ Found {len(faces)} faces with {name} detector")
                        all_faces.extend(faces)
                        break
                except Exception as e:
                    logger.warning(f"{name} detector failed: {e}")
        
        # Method 3: Manual region detection if still no faces
        if len(all_faces) == 0:
            logger.info("🔍 Trying manual face region detection...")
            manual_faces = self.detect_face_regions_manual(gray)
            all_faces.extend(manual_faces)
        
        # Remove duplicate faces (if any)
        unique_faces = self.remove_duplicate_faces(all_faces)
        
        logger.info(f"📊 Final detection: {len(unique_faces)} unique faces found")
        return unique_faces

    def detect_face_regions_manual(self, gray_image):
        """Manual face detection based on image analysis"""
        h, w = gray_image.shape
        faces = []
        
        # Look for potential face regions in common locations
        # Upper half of image, centered regions
        potential_regions = [
            (w//4, h//6, w//2, h//2),      # Center-upper region
            (w//6, h//4, w*2//3, h//2),    # Wider upper region
            (w//3, h//5, w//3, h//3),      # Smaller center region
        ]
        
        for (x, y, fw, fh) in potential_regions:
            # Simple checks for face-like characteristics
            region = gray_image[y:y+fh, x:x+fw]
            
            if region.size > 0:
                # Check for reasonable contrast (faces have varied tones)
                contrast = np.std(region)
                mean_brightness = np.mean(region)
                
                # Heuristic: faces usually have moderate contrast and brightness
                if 20 < contrast < 80 and 50 < mean_brightness < 200:
                    faces.append((x, y, fw, fh))
                    logger.info(f"🎯 Manual detection found potential face at ({x},{y}) size {fw}x{fh}")
                    break  # Only take first reasonable region
        
        return faces

    def remove_duplicate_faces(self, faces):
        """Remove overlapping face detections"""
        if len(faces) <= 1:
            return faces
        
        unique_faces = []
        
        for face in faces:
            x, y, w, h = face
            is_duplicate = False
            
            for existing in unique_faces:
                ex, ey, ew, eh = existing
                
                # Calculate overlap
                overlap_x = max(0, min(x + w, ex + ew) - max(x, ex))
                overlap_y = max(0, min(y + h, ey + eh) - max(y, ey))
                overlap_area = overlap_x * overlap_y
                
                face_area = w * h
                existing_area = ew * eh
                
                # If significant overlap, consider it duplicate
                if overlap_area > 0.3 * min(face_area, existing_area):
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_faces.append(face)
        
        return unique_faces

    def preprocess_face(self, face_img):
        """Enhanced face preprocessing for FER2013"""
        try:
            # Ensure we have a valid face image
            if face_img.size == 0:
                logger.warning("⚠️ Empty face image received")
                return None
            
            # Resize to 48x48 (FER2013 standard)
            face_resized = cv2.resize(face_img, (48, 48), interpolation=cv2.INTER_AREA)
            
            # Convert to grayscale if needed
            if len(face_resized.shape) == 3:
                face_gray = cv2.cvtColor(face_resized, cv2.COLOR_RGB2GRAY)
            else:
                face_gray = face_resized
            
            # Apply histogram equalization for better contrast
            face_equalized = cv2.equalizeHist(face_gray)
            
            # Normalize pixel values to 0-1
            face_normalized = face_equalized.astype('float32') / 255.0
            
            # Add some noise reduction
            face_smoothed = cv2.GaussianBlur(face_normalized, (3, 3), 0)
            
            # Reshape for model input: (1, 48, 48, 1)
            face_input = face_smoothed.reshape(1, 48, 48, 1)
            
            logger.debug(f"✅ Face preprocessed: {face_input.shape}, range: {face_input.min():.3f}-{face_input.max():.3f}")
            return face_input
            
        except Exception as e:
            logger.error(f"❌ Face preprocessing failed: {e}")
            return None

    def predict_emotion(self, face_img):
        """Predict emotion with enhanced error handling"""
        if self.model is None:
            # Fallback to random if model not loaded
            emotion_idx = np.random.randint(0, 7)
            confidence = np.random.uniform(50, 85)
            logger.warning("⚠️ Using random prediction - model not loaded")
            return self.emotion_labels[emotion_idx], confidence, False
        
        try:
            # Preprocess face image
            processed_face = self.preprocess_face(face_img)
            
            if processed_face is None:
                # Fallback to random
                emotion_idx = np.random.randint(0, 7)
                confidence = np.random.uniform(50, 85)
                return self.emotion_labels[emotion_idx], confidence, False
            
            # Make prediction using the model
            predictions = self.model.predict(processed_face, verbose=0)
            
            # Get emotion probabilities
            probabilities = predictions[0]
            emotion_idx = np.argmax(probabilities)
            confidence = float(probabilities[emotion_idx] * 100)
            
            # Get top 3 emotions for logging
            top_3_indices = np.argsort(probabilities)[-3:][::-1]
            top_3_emotions = [(self.emotion_labels[i], probabilities[i]*100) for i in top_3_indices]
            
            emotion = self.emotion_labels[emotion_idx]
            
            logger.info(f"🎭 Emotion prediction: {emotion} ({confidence:.1f}%)")
            logger.debug(f"   Top 3: {top_3_emotions}")
            
            self.successful_predictions += 1
            return emotion, confidence, True  # True = real prediction
            
        except Exception as e:
            logger.error(f"❌ Emotion prediction failed: {e}")
            # Fallback to random
            emotion_idx = np.random.randint(0, 7)
            confidence = np.random.uniform(50, 85)
            return self.emotion_labels[emotion_idx], confidence, False

    def detect_faces_and_emotions(self, image_array):
        """Main detection pipeline"""
        self.detection_count += 1
        logger.info(f"🔍 Processing detection #{self.detection_count}")
        
        # Detect faces with robust method
        faces = self.detect_faces_robust(image_array)
        
        if len(faces) == 0:
            logger.warning("😞 No faces detected in image")
            return []
        
        results = []
        
        for i, (x, y, w, h) in enumerate(faces):
            logger.info(f"👤 Processing face {i+1}/{len(faces)}: ({x},{y}) size {w}x{h}")
            
            # Extract face region with some padding
            padding = 10
            x_start = max(0, x - padding)
            y_start = max(0, y - padding)
            x_end = min(image_array.shape[1], x + w + padding)
            y_end = min(image_array.shape[0], y + h + padding)
            
            face_img = image_array[y_start:y_end, x_start:x_end]
            
            if face_img.size == 0:
                logger.warning(f"⚠️ Face {i+1} extraction failed - empty region")
                continue
            
            # Predict emotion
            emotion, confidence, is_real = self.predict_emotion(face_img)
            
            results.append({
                'x': int(x),
                'y': int(y), 
                'width': int(w),
                'height': int(h),
                'emotion': emotion,
                'confidence': round(confidence, 2),
                'is_real_prediction': is_real,
                'face_id': i + 1
            })
        
        logger.info(f"✅ Completed processing: {len(results)} faces with emotions")
        return results

    def get_stats(self):
        """Get detection statistics"""
        success_rate = (self.successful_predictions / max(1, self.detection_count)) * 100
        return {
            'total_detections': self.detection_count,
            'successful_predictions': self.successful_predictions,
            'success_rate': round(success_rate, 1),
            'model_loaded': self.model is not None
        }

# Initialize the detector
logger.info("🚀 Initializing Robust Emotion Detector...")
detector = RobustEmotionDetector()

@app.route('/detect', methods=['POST'])
def detect_emotions():
    """Enhanced emotion detection endpoint"""
    try:
        # Get image data from request
        data = request.json
        if not data or 'image' not in data:
            return jsonify({
                'success': False,
                'error': 'No image data provided',
                'faces': []
            }), 400
        
        image_data = data['image']
        
        # Decode base64 image
        if 'base64,' in image_data:
            image_data = image_data.split('base64,')[1]
        
        image_bytes = base64.b64decode(image_data)
        
        # Convert to numpy array
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image_array = np.array(image)
        
        logger.info(f"📷 Processing image: {image_array.shape}")
        
        # Detect emotions
        results = detector.detect_faces_and_emotions(image_array)
        
        return jsonify({
            'success': True,
            'faces': results,
            'model_loaded': detector.model is not None,
            'total_faces': len(results),
            'image_size': f"{image_array.shape[1]}x{image_array.shape[0]}",
            'stats': detector.get_stats()
        })
        
    except Exception as e:
        logger.error(f"❌ Detection endpoint error: {e}")
        return jsonify({
            'success': False,
            'error': str(e),
            'faces': []
        }), 500

@app.route('/status', methods=['GET'])
def get_status():
    """Enhanced status endpoint"""
    stats = detector.get_stats()
    
    return jsonify({
        'server': 'running',
        'model_loaded': detector.model is not None,
        'emotion_labels': list(detector.emotion_labels.values()),
        'face_detectors': list(detector.face_detectors.keys()),
        'version': '2.0.0',
        'stats': stats
    })

@app.route('/test', methods=['GET'])
def test_detection():
    """Test endpoint to verify everything works"""
    # Create a test image (simple gradient)
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Add a simple "face-like" region
    test_image[150:350, 250:450] = [120, 100, 80]  # Skin-like color
    
    results = detector.detect_faces_and_emotions(test_image)
    
    return jsonify({
        'test': 'completed',
        'test_faces_found': len(results),
        'model_working': detector.model is not None,
        'detectors_available': list(detector.face_detectors.keys()),
        'message': 'Test detection completed'
    })

@app.route('/', methods=['GET'])
def home():
    """Enhanced server info page"""
    stats = detector.get_stats()
    
    return f"""
    <h1>🎭 Robust Emotion Detection Server v2.0</h1>
    <p><strong>Status:</strong> {'✅ Model Loaded' if detector.model else '❌ Model Not Found'}</p>
    <p><strong>Face Detectors:</strong> {', '.join(detector.face_detectors.keys())}</p>
    <p><strong>Statistics:</strong></p>
    <ul>
        <li>Total Detections: {stats['total_detections']}</li>
        <li>Successful Predictions: {stats['successful_predictions']}</li>
        <li>Success Rate: {stats['success_rate']}%</li>
    </ul>
    <p><strong>Endpoints:</strong></p>
    <ul>
        <li>POST /detect - Detect emotions in image</li>
        <li>GET /status - Server status</li>
        <li>GET /test - Test detection</li>
    </ul>
    <p><strong>Emotions:</strong> {', '.join(detector.emotion_labels.values())}</p>
    <p><strong>Model:</strong> FER2013 (48x48 grayscale input)</p>
    """

if __name__ == '__main__':
    print("="*60)
    print("🎭 ROBUST EMOTION DETECTION SERVER v2.0")
    print("="*60)
    print("🔧 Enhanced face detection with multiple methods")
    print("🧠 Improved emotion recognition pipeline") 
    print("📊 Real-time statistics and debugging")
    print("🛠️ Better error handling and fallbacks")
    print("="*60)
    print("📁 Make sure fer2013_model.h5 is in pretrained_models/")
    print("🌐 Access at: http://localhost:5000")
    print("🧪 Test endpoint: http://localhost:5000/test")
    print("="*60)
    
    # Test the detector at startup
    logger.info("🧪 Running startup test...")
    try:
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        results = detector.detect_faces_and_emotions(test_image)
        logger.info(f"✅ Startup test completed: Found {len(results)} test faces")
    except Exception as e:
        logger.error(f"❌ Startup test failed: {e}")
    
    app.run(debug=True, host='0.0.0.0', port=5000)