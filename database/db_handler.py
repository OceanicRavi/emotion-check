
# =============================================================================
# database/db_handler.py - Database handler module
# =============================================================================

import mysql.connector
from mysql.connector import Error
from datetime import datetime
import os
import sys

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.config import Config

class DatabaseHandler:
    def __init__(self):
        self.connection = None
        self.connect_to_database()
        self.create_table()

    def connect_to_database(self):
        """Connect to MySQL database"""
        try:
            self.connection = mysql.connector.connect(
                host=Config.DB_HOST,
                database=Config.DB_NAME,
                user=Config.DB_USER,
                password=Config.DB_PASSWORD,
                port=Config.DB_PORT
            )
            
            if self.connection.is_connected():
                print("Connected to MySQL database successfully")
                
        except Error as e:
            print(f"Error connecting to MySQL: {e}")
            print("Continuing without database logging...")
            self.connection = None

    def create_table(self):
        """Create emotion_logs table if it doesn't exist"""
        if not self.connection:
            return
        
        try:
            cursor = self.connection.cursor()
            
            create_table_query = """
            CREATE TABLE IF NOT EXISTS emotion_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                timestamp DATETIME NOT NULL,
                emotion VARCHAR(20) NOT NULL,
                confidence FLOAT NOT NULL,
                user_id VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
            
            cursor.execute(create_table_query)
            self.connection.commit()
            cursor.close()
            
            print("Database table 'emotion_logs' ready")
            
        except Error as e:
            print(f"Error creating table: {e}")

    def log_emotion(self, emotion, confidence, user_id=None):
        """Log emotion detection to database"""
        if not self.connection:
            return False
        
        try:
            cursor = self.connection.cursor()
            
            insert_query = """
            INSERT INTO emotion_logs (timestamp, emotion, confidence, user_id)
            VALUES (%s, %s, %s, %s)
            """
            
            timestamp = datetime.now()
            record = (timestamp, emotion, confidence, user_id)
            
            cursor.execute(insert_query, record)
            self.connection.commit()
            cursor.close()
            
            return True
            
        except Error as e:
            print(f"Error logging to database: {e}")
            return False

    def get_emotion_history(self, user_id=None, limit=100):
        """Get emotion detection history"""
        if not self.connection:
            return []
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            
            if user_id:
                query = """
                SELECT * FROM emotion_logs 
                WHERE user_id = %s 
                ORDER BY timestamp DESC 
                LIMIT %s
                """
                cursor.execute(query, (user_id, limit))
            else:
                query = """
                SELECT * FROM emotion_logs 
                ORDER BY timestamp DESC 
                LIMIT %s
                """
                cursor.execute(query, (limit,))
            
            records = cursor.fetchall()
            cursor.close()
            
            return records
            
        except Error as e:
            print(f"Error retrieving history: {e}")
            return []

    def get_emotion_stats(self, user_id=None):
        """Get emotion statistics"""
        if not self.connection:
            return {}
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            
            if user_id:
                query = """
                SELECT emotion, COUNT(*) as count, AVG(confidence) as avg_confidence
                FROM emotion_logs 
                WHERE user_id = %s
                GROUP BY emotion
                ORDER BY count DESC
                """
                cursor.execute(query, (user_id,))
            else:
                query = """
                SELECT emotion, COUNT(*) as count, AVG(confidence) as avg_confidence
                FROM emotion_logs 
                GROUP BY emotion
                ORDER BY count DESC
                """
                cursor.execute(query)
            
            stats = cursor.fetchall()
            cursor.close()
            
            return stats
            
        except Error as e:
            print(f"Error retrieving stats: {e}")
            return {}

    def reset_database(self):
        """Reset the emotion_logs table"""
        if not self.connection:
            return False
        
        try:
            cursor = self.connection.cursor()
            cursor.execute("TRUNCATE TABLE emotion_logs")
            self.connection.commit()
            cursor.close()
            
            print("Database table reset successfully")
            return True
            
        except Error as e:
            print(f"Error resetting database: {e}")
            return False

    def close_connection(self):
        """Close database connection"""
        if self.connection and self.connection.is_connected():
            self.connection.close()
            print("Database connection closed")

    def __del__(self):
        """Destructor to ensure connection is closed"""
        self.close_connection()
