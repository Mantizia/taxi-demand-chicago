import sys
import os
import pandas as pd
import requests
import yaml
import logging
from pathlib import Path
from datetime import datetime, timedelta

# Добавляем путь к текущей папке, чтобы импортировать database.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from database import Database


def setup_logging():
    # Настройка логирования
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'etl_log.txt', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def load_config(config_path='config.yaml'):
    # Загрузка конфигурации
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_chicago_taxi_data(file_path, logger):
    # Загрузка и агрегация данных о поездках такси из CSV
    logger.info(f"Начинаю загрузку данных Chicago Taxi из {file_path}")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Файл не найден: {file_path}")
    
    cols = ['Trip Start Timestamp', 'Pickup Community Area', 
            'Pickup Centroid Latitude', 'Pickup Centroid Longitude']
    
    logger.info("Чтение CSV файла")
    df = pd.read_csv(file_path, usecols=cols, low_memory=False)
    
    # Преобразуем время
    df['Trip Start Timestamp'] = pd.to_datetime(df['Trip Start Timestamp'], format='mixed')
    
    # Оставляем только 2024 год
    df = df[(df['Trip Start Timestamp'] >= '2024-01-01') & 
            (df['Trip Start Timestamp'] < '2025-01-01')]
    
    # Убираем пустые районы
    df = df.dropna(subset=['Pickup Community Area'])
    
    # Берем топ-10 районов
    top_areas = df['Pickup Community Area'].value_counts().head(10).index
    df = df[df['Pickup Community Area'].isin(top_areas)]
    
    # Агрегируем до почасового спроса
    df['hour'] = df['Trip Start Timestamp'].dt.floor('h')
    demand_hourly = df.groupby(['hour', 'Pickup Community Area']).size().reset_index(name='trip_count')
    
    # Берем средние координаты для каждого района
    coords = df.groupby('Pickup Community Area')[
        ['Pickup Centroid Latitude', 'Pickup Centroid Longitude']
    ].mean().reset_index()
    
    demand_hourly = demand_hourly.merge(coords, on='Pickup Community Area', how='left')
    
    # Приводим час к строке для SQLite
    demand_hourly['hour'] = demand_hourly['hour'].astype(str)
    
    # Переименовываем колонки для соответствия схеме БД
    demand_hourly = demand_hourly.rename(columns={
        'Pickup Community Area': 'pickup_community_area',
        'Pickup Centroid Latitude': 'latitude',
        'Pickup Centroid Longitude': 'longitude'
    })
    
    logger.info(f"Загружено и агрегировано {len(demand_hourly)} записей о спросе за 2024 год")
    return demand_hourly


def fetch_noaa_weather_incremental(db, config, logger):
    # Инкрементальная загрузка погодных данных из NOAA API
    logger.info("Начинаю инкрементальную загрузку данных NOAA API")
    
    base_url = config['base_url']
    token = config['token']
    station_id = config['station_id']
    datatype_ids = config['datatype_ids']
    end_date = config.get('end_date', '2024-12-31')
    
    headers = {'token': token}
    all_results = []
    
    # Проверяем, до какой даты уже есть данные о погоде в БД
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT MAX(hour) FROM weather_data")
        result = cursor.fetchone()
    
    if result and result[0]:
        # Берем дату из weather_data и прибавляем 1 день
        last_date = datetime.fromisoformat(result[0])
        start_date = (last_date + timedelta(days=1)).strftime('%Y-%m-%d')
        logger.info(f"В БД данные о погоде есть до {result[0]}. Докачиваем с {start_date}")
    else:
        start_date = config.get('start_date', '2024-01-01')
        logger.info(f"В БД нет данных о погоде. Загружаем с {start_date}")
    
    # Если дата начала больше даты конца, ничего не делаем
    if start_date > end_date:
        logger.info("Все данные о погоде уже загружены.")
        return pd.DataFrame()
    
    date_range = pd.date_range(start_date, end_date, freq='D')
    
    for current_date in date_range:
        date_str = current_date.strftime('%Y-%m-%d')
        
        # Попытка с повторами 
        max_retries = 3
        for attempt in range(max_retries):
            try:
                params = {
                    'datasetid': 'GHCND',
                    'stationid': station_id,
                    'startdate': date_str,
                    'enddate': date_str,
                    'datatypeid': ','.join(datatype_ids),
                    'limit': 1000,
                    'units': 'metric'
                }
                
                response = requests.get(base_url, headers=headers, params=params, timeout=30)
                response.raise_for_status()
                
                data = response.json()
                
                if 'results' in data:
                    all_results.extend(data['results'])
                else:
                    logger.warning(f"Нет данных за {date_str}")
                
                break  # Успех, выходим из цикла retry
                
            except requests.exceptions.Timeout:
                if attempt < max_retries - 1:
                    logger.warning(f"Таймаут за {date_str}, попытка {attempt + 2}/{max_retries}")
                    import time
                    time.sleep(2)  # Ждём 2 секунды перед повтором
                else:
                    logger.error(f"Таймаут при запросе данных за {date_str}")
            except requests.exceptions.RequestException as e:
                logger.error(f"Ошибка при запросе данных за {date_str}: {e}")
                break
            except Exception as e:
                logger.error(f"Неизвестная ошибка при обработке {date_str}: {e}")
                break
    
    # Преобразуем JSON в таблицу
    if all_results:
        weather_df = pd.DataFrame(all_results)
        
        if 'datatype' in weather_df.columns:
            weather_df['datatype'] = weather_df['datatype'].str.upper()
        
        weather_pivot = weather_df.pivot_table(
            index='date',
            columns='datatype',
            values='value',
            aggfunc='mean'
        ).reset_index()
        
        weather_pivot['date'] = pd.to_datetime(weather_pivot['date'])
        weather_pivot['hour'] = weather_pivot['date'].dt.floor('h').astype(str)
        
        logger.info(f"Получено {len(weather_pivot)} новых записей о погоде")
        return weather_pivot
    else:
        logger.warning("Новые данные NOAA не получены")
        return pd.DataFrame()


def main():
    # Главная функция ETL-пайплайна
    logger = setup_logging()
    
    logger.info("Запуск ETL-пайплайна")
    
    try:
        config = load_config('config.yaml')
        logger.info("Конфигурация загружена")
        
        # Инициализация БД
        db = Database(config['database']['path'])
        logger.info(f"База данных инициализирована: {config['database']['path']}")
        
        # Загрузка данных о поездках
        stats = db.get_statistics()
        if stats.get('taxi_trips', 0) == 0:
            logger.info("Таблица taxi_trips пуста. Начинаем полную загрузку CSV")
            taxi_df = load_chicago_taxi_data(
                config['data']['chicago_taxi']['file_path'],
                logger
            )
            db.save_taxi_data(taxi_df)
            db.log_etl_run('chicago_taxi', len(taxi_df), 
                          '2024-01-01', '2024-12-31', 'success')
        else:
            logger.info(f"В таблице taxi_trips уже есть {stats['taxi_trips']} записей.")
        
        # Инкрементальная загрузка погоды
        weather_df = fetch_noaa_weather_incremental(
            db, config['data']['noaa_api'], logger
        )
        
        if not weather_df.empty:
            db.save_weather_data(weather_df)
            db.log_etl_run('noaa_api', len(weather_df),
                          weather_df['date'].min().strftime('%Y-%m-%d'),
                          weather_df['date'].max().strftime('%Y-%m-%d'),
                          'success')
        else:
            db.log_etl_run('noaa_api', 0, '2024-01-01', '2024-12-31', 'skipped', 'No new data')
        
        # Итоговая статистика
        final_stats = db.get_statistics()
        logger.info(f"Итоговая статистика БД: {final_stats}")
        logger.info("ETL-пайплайн завершён")
        
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}")
        raise


if __name__ == '__main__':
    main()
