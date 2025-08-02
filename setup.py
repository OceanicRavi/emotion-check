
# =============================================================================
# setup.py - Setup script
# =============================================================================

import os
import sys
import subprocess
import mysql.connector
from mysql.connector import Error

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing requirements: {e}")
        return False
    return True

def create_directories():
    """Create necessary directories"""
    print("Creating project directories...")
    directories = [
        'models',
        'database', 
        'utils',
        'snapshots',
        'pretrained_models'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        # Create __init__.py files for packages
        if directory in ['models', 'database', 'utils']:
            init_file = os.path.join(directory, '__init__.py')
            if not os.path.exists(init_file):
                open(init_file, 'a').close()
    
    print("✓ Directories created successfully")

def setup_database():
    """Setup MySQL database"""
    print("Setting up MySQL database...")
    
    # Database configuration
    DB_HOST = 'localhost'
    DB_USER = 'root'
    DB_PASSWORD = input("Enter MySQL root password: ")
    DB_NAME = 'emotion_detection'
    
    try:
        # Connect to MySQL server
        connection = mysql.connector.connect(
            host=DB_HOST,
            user=DB_USER,
            password=DB_PASSWORD
        )
        
        cursor = connection.cursor()
        
        # Create database
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_NAME}")
        print(f"✓ Database '{DB_NAME}' created successfully")
        
        # Update config file with password
        config_content = f"""import os

class Config:
    # Project paths
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(PROJECT_ROOT, 'pretrained_models', 'fer2013_model.h5')
    SNAPSHOTS_DIR = os.path.join(PROJECT_ROOT, 'snapshots')
    
    # Database configuration
    DB_HOST = '{DB_HOST}'
    DB_NAME = '{DB_NAME}'
    DB_USER = '{DB_USER}'
    DB_PASSWORD = '{DB_PASSWORD}'
    DB_PORT = 3306
    
    # Camera settings
    CAMERA_WIDTH = 640
    CAMERA_HEIGHT = 480
    CAMERA_FPS = 30
    
    # Detection settings
    DETECTION_CONFIDENCE_THRESHOLD = 0.5
    FACE_DETECTION_SCALE_FACTOR = 1.1
    FACE_DETECTION_MIN_NEIGHBORS = 5
    FACE_MIN_SIZE = (30, 30)
    
    # Display settings
    FONT_SCALE = 0.7
    FONT_THICKNESS = 2
    RECTANGLE_COLOR = (0, 255, 0)  # Green
    TEXT_COLOR = (0, 0, 0)  # Black
"""
        
        with open('utils/config.py', 'w') as f:
            f.write(config_content)
        
        cursor.close()
        connection.close()
        
        return True
        
    except Error as e:
        print(f"✗ Error setting up database: {e}")
        print("You can continue without database functionality")
        return False

def download_model_info():
    """Provide information about downloading the model"""
    print("\n" + "="*60)
    print("MODEL SETUP REQUIRED")
    print("="*60)
    print("To use this emotion detection system, you need a trained FER2013 model.")
    print("\nOptions:")
    print("1. Download a pre-trained model from:")
    print("   - https://github.com/petercunha/Emotion-Recognition")
    print("   - https://www.kaggle.com/datasets/msambare/fer2013")
    print("\n2. Train your own model using the FER2013 dataset")
    print("\n3. Use the demo mode (random predictions for testing)")
    print("\nPlace the model file as: pretrained_models/fer2013_model.h5")
    print("="*60)

def main():
    print("Setting up Facial Emotion Detection System...")
    print("="*50)
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("Setup failed at requirements installation")
        return
    
    # Setup database
    setup_db = input("Do you want to setup MySQL database? (y/n): ").lower() == 'y'
    if setup_db:
        setup_database()
    
    # Model information
    download_model_info()
    
    print("\n" + "="*50)
    print("Setup completed!")
    print("="*50)
    print("Next steps:")
    print("1. Place your trained FER2013 model in pretrained_models/fer2013_model.h5")
    print("2. Run: python main.py")
    print("3. Optional: python test_system.py")
    print("\nFor help: python main.py --help")

if __name__ == "__main__":
    main()