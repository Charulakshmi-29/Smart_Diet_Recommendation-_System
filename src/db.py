import os
import sqlite3
import hashlib
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "users.db")

def _get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password_hash TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            timestamp DATETIME,
            bmi REAL,
            systolic INTEGER,
            diastolic INTEGER,
            glucose REAL,
            recommendation TEXT,
            confidence REAL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')
    conn.commit()
    conn.close()

def _hash_pw(password):
    return hashlib.sha256(password.encode()).hexdigest()

def create_user(username, password):
    conn = _get_conn()
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)", 
                       (username, _hash_pw(password)))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def authenticate_user(username, password):
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM users WHERE username = ? AND password_hash = ?", 
                   (username, _hash_pw(password)))
    user = cursor.fetchone()
    conn.close()
    return user[0] if user else None

def save_prediction(user_id, bmi, systolic, diastolic, glucose, recommendation, confidence):
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO history (user_id, timestamp, bmi, systolic, diastolic, glucose, recommendation, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (user_id, datetime.now(), bmi, systolic, diastolic, glucose, recommendation, confidence))
    conn.commit()
    conn.close()

def get_user_history(user_id):
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT timestamp, bmi, systolic, diastolic, glucose, recommendation, confidence 
        FROM history WHERE user_id = ? ORDER BY timestamp DESC
    ''', (user_id,))
    rows = cursor.fetchall()
    conn.close()
    
    # Convert to list of dicts
    import pandas as pd
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=['Timestamp', 'BMI', 'Systolic_BP', 'Diastolic_BP', 'Glucose', 'Recommendation', 'Confidence'])
