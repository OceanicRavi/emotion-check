import os

class Config:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    SNAPSHOTS_DIR = "snapshots"
    
    # Database settings
    DB_HOST = 'localhost'
    DB_NAME = 'emotion_detection'
    DB_USER = 'root'
    DB_PASSWORD = ''
    DB_PORT = 3306
