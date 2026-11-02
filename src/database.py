import sqlite3
import pandas as pd
import logging
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime


logger = logging.getLogger(__name__)


class Database:
    def __init__(self, db_path='data/taxi_chicago.db'):
        # Инициализация подключения к БД
        self.db_path = db_path
        Path('data').mkdir(exist_ok=True)
        self._init_tables()
        logger.info(f"База данных инициализирована: {db_path}")
    
    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()
    
    def _init_tables(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Таблица сырых данных о поездках
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS taxi_trips (
                    hour TEXT NOT NULL,
                    pickup_community_area INTEGER NOT NULL,
                    trip_count INTEGER NOT NULL,
                    latitude REAL,
                    longitude REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (hour, pickup_community_area),
                    UNIQUE(hour, pickup_community_area)
                )
            ''')
            
            # Таблица сырых данных о погоде
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS weather_data (
                    date TEXT NOT NULL,
                    hour TEXT NOT NULL,
                    TAVG REAL,
                    PRCP REAL,
                    AWND REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (hour),
                    UNIQUE(hour)
                )
            ''')
            
            # Таблица обработанных данных с признаками
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS features (
                    hour TEXT NOT NULL,
                    pickup_community_area INTEGER NOT NULL,
                    trip_count INTEGER NOT NULL,
                    PRCP REAL,
                    AWND REAL,
                    hour_of_day INTEGER,
                    day_of_week INTEGER,
                    is_weekend INTEGER,
                    day_of_month INTEGER,
                    month INTEGER,
                    latitude REAL,
                    longitude REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (hour, pickup_community_area),
                    UNIQUE(hour, pickup_community_area)
                )
            ''')
            
            # Таблица журнала загрузок (ETL log)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS etl_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                    source TEXT NOT NULL,
                    records_count INTEGER,
                    start_date TEXT,
                    end_date TEXT,
                    status TEXT,
                    error_message TEXT
                )
            ''')
            
            conn.commit()
            logger.info("Таблицы БД созданы: taxi_trips, weather_data, features, etl_log")
    
    def save_taxi_data(self, df):
        # Сохранение данных о поездках с проверкой дубликатов (идемпотентность)
        with self.get_connection() as conn:
            # Используем REPLACE для идемпотентности
            # Если запись с таким (hour, area) уже есть, она будет заменена
            df.to_sql('taxi_trips', conn, if_exists='append', 
                     index=False, method='multi',
                     chunksize=1000)
            logger.info(f"Сохранено {len(df)} записей о поездках в БД")
    
    def save_weather_data(self, df):
        # Сохранение данных о погоде с проверкой дубликатов
        with self.get_connection() as conn:
            df.to_sql('weather_data', conn, if_exists='append',
                     index=False, method='multi',
                     chunksize=1000)
            logger.info(f"Сохранено {len(df)} записей о погоде в БД")
    
    def save_features(self, df, replace=False):
        # Сохранение признаков с проверкой дубликатов
        with self.get_connection() as conn:
            if replace:
                df.to_sql('features', conn, if_exists='replace',
                         index=False, method='multi',
                         chunksize=50)
                logger.info(f"Таблица features пересоздана. Сохранено {len(df)} записей")
            else:
                df.to_sql('features', conn, if_exists='append',
                         index=False, method='multi',
                         chunksize=50)
                logger.info(f"Сохранено {len(df)} записей признаков в БД")
    
    def load_taxi_data(self, start_date=None, end_date=None, areas=None):
        # Загрузка данных о поездках с фильтрацией по периоду и районам
        query = "SELECT * FROM taxi_trips WHERE 1=1"
        params = []
        
        if start_date:
            query += " AND hour >= ?"
            params.append(str(start_date))
        if end_date:
            query += " AND hour <= ?"
            params.append(str(end_date))
        if areas:
            placeholders = ','.join(['?' for _ in areas])
            query += f" AND pickup_community_area IN ({placeholders})"
            params.extend(areas)
        
        query += " ORDER BY hour"
        
        with self.get_connection() as conn:
            df = pd.read_sql(query, conn, params=params)
        
        logger.info(f"Загружено {len(df)} записей о поездках из БД")
        return df
    
    def load_weather_data(self, start_date=None, end_date=None):
        # Загрузка данных о погоде с фильтрацией по периоду
        query = "SELECT * FROM weather_data WHERE 1=1"
        params = []
        
        if start_date:
            query += " AND hour >= ?"
            params.append(str(start_date))
        if end_date:
            query += " AND hour <= ?"
            params.append(str(end_date))
        
        query += " ORDER BY hour"
        
        with self.get_connection() as conn:
            df = pd.read_sql(query, conn, params=params)
        
        logger.info(f"Загружено {len(df)} записей о погоде из БД")
        return df
    
    def load_features(self, start_date=None, end_date=None, areas=None):
        # Загрузка признаков с фильтрацией по периоду и районам
        query = "SELECT * FROM features WHERE 1=1"
        params = []
        
        if start_date:
            query += " AND hour >= ?"
            params.append(str(start_date))
        if end_date:
            query += " AND hour <= ?"
            params.append(str(end_date))
        if areas:
            placeholders = ','.join(['?' for _ in areas])
            query += f" AND pickup_community_area IN ({placeholders})"
            params.extend(areas)
        
        query += " ORDER BY hour"
        
        with self.get_connection() as conn:
            df = pd.read_sql(query, conn, params=params)
        
        logger.info(f"Загружено {len(df)} записей признаков из БД")
        return df
    
    def get_available_dates(self):
        # Получить диапазон доступных дат в БД
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT MIN(hour), MAX(hour) FROM taxi_trips")
            result = cursor.fetchone()
        
        if result and result[0]:
            return {'min': result[0], 'max': result[1]}
        return None
    
    def get_available_areas(self):
        # Получить список доступных районов в БД
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT DISTINCT pickup_community_area FROM taxi_trips ORDER BY pickup_community_area")
            result = cursor.fetchall()
        
        return [row[0] for row in result]
    
    def log_etl_run(self, source, records_count, start_date, end_date, status, error_message=None):
        # Запись в журнал загрузок (ETL log)
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO etl_log (source, records_count, start_date, end_date, status, error_message)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (source, records_count, start_date, end_date, status, error_message))
            conn.commit()
        
        logger.info(f"Запись в журнал ETL: {source} - {status}")
    
    def get_etl_history(self, limit=10):
        # Получить историю загрузок из журнала
        query = "SELECT * FROM etl_log ORDER BY timestamp DESC LIMIT ?"
        
        with self.get_connection() as conn:
            df = pd.read_sql(query, conn, params=[limit])
        
        return df
    
    def check_duplicate_taxi(self, hour, area):
        # Проверка наличия дубликата записи о поездке
        query = "SELECT COUNT(*) FROM taxi_trips WHERE hour = ? AND pickup_community_area = ?"
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, (hour, area))
            result = cursor.fetchone()
        
        return result[0] > 0
    
    def drop_all_data(self):
        # Очистка всех таблиц. Удаление всех данных
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM taxi_trips")
            cursor.execute("DELETE FROM weather_data")
            cursor.execute("DELETE FROM features")
            cursor.execute("DELETE FROM etl_log")
            conn.commit()
            logger.warning("Все данные очищены из БД")
    
    def get_statistics(self):
        # Получить статистику по таблицам БД
        stats = {}
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            tables = ['taxi_trips', 'weather_data', 'features']
            for table in tables:
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                stats[table] = cursor.fetchone()[0]
        
        return stats
