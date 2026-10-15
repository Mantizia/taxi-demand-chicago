import pandas as pd
import requests
import yaml
import os
import logging
from pathlib import Path


def setup_logging():
    # Настройка логирования в файл и консоль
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
    # Загрузка конфигурации из YAML файла
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_chicago_taxi_data(file_path, logger):
    # Загрузка и агрегация данных о поездках такси
    logger.info(f"Начинаю загрузку данных из {file_path}")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Файл не найден: {file_path}")
    
    # Читаем нужных колонок
    cols = ['Trip Start Timestamp', 'Pickup Community Area',
            'Pickup Centroid Latitude', 'Pickup Centroid Longitude']
    
    df = pd.read_csv(file_path, usecols=cols, low_memory=False)
    
    # Преобразуем время
    df['Trip Start Timestamp'] = pd.to_datetime(df['Trip Start Timestamp'])
    
    # Фильтруем период
    df = df[(df['Trip Start Timestamp'] >= '2024-01-01') &
            (df['Trip Start Timestamp'] < '2024-03-01')]
    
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
    
    logger.info(f"Загружено и агрегировано {len(demand_hourly)} записей о спросе")
    return demand_hourly


def fetch_noaa_weather(config, logger):
    # Загрузка погодных данных из NOAA API
    logger.info("Начинаю загрузку данных NOAA API")
    
    base_url = config['base_url']
    token = config['token']
    station_id = config['station_id']
    start_date = config['start_date']
    end_date = config['end_date']
    datatype_ids = config['datatype_ids']
    
    headers = {'token': token}
    all_results = []
    
    # Делаем один запрос за весь период 
    try:
        params = {
            'datasetid': 'GHCND',
            'stationid': station_id,
            'startdate': start_date,
            'enddate': end_date,
            'datatypeid': ','.join(datatype_ids),
            'limit': 1000,
            'units': 'metric'
        }
        
        response = requests.get(base_url, headers=headers, params=params, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        # Отладка
        if 'results' in data:
            all_results = data['results']
            logger.info(f"Всего получено записей от NOAA: {len(all_results)}")
            
            if len(all_results) > 0:
                # Первые записи
                logger.info(f"Пример первой записи: {all_results[0]}")
                logger.info(f"Пример второй записи: {all_results[1] if len(all_results) > 1 else 'нет'}")
                
                # Покажем уникальные типы данных
                datatypes = set(r.get('datatype', '') for r in all_results)
                logger.info(f"Уникальные типы данных в ответе: {datatypes}")
        else:
            logger.warning(f"В ответе NOAA нет ключа 'results'. Полный ответ: {data}")
            
    except Exception as e:
        logger.error(f"Ошибка при запросе к NOAA: {e}")
        return pd.DataFrame()
    
    # Преобразуем JSON в таблицу
    if all_results:
        weather_df = pd.DataFrame(all_results)
        logger.info(f"Колонки DataFrame: {list(weather_df.columns)}")
        
        if 'datatype' in weather_df.columns:
            weather_df['datatype'] = weather_df['datatype'].str.upper()
        
        weather_pivot = weather_df.pivot_table(
            index='date',
            columns='datatype',
            values='value',
            aggfunc='mean'
        ).reset_index()
        
        weather_pivot['date'] = pd.to_datetime(weather_pivot['date'])
        weather_pivot['hour'] = weather_pivot['date'].dt.floor('h')
        
        logger.info(f"Колонки после pivot: {list(weather_pivot.columns)}")
        logger.info(f"Загружено {len(weather_pivot)} записей о погоде")
        return weather_pivot
    else:
        logger.warning("Данные NOAA не получены")
        return pd.DataFrame()


def check_idempotency(output_path, logger):
    # Проверка идемпотентности
    if os.path.exists(output_path):
        logger.info(f"Файл {output_path} уже существует.")
        return True
    return False


def main():
    # Функция ETL-пайплайна
    logger = setup_logging()
    
    logger.info("Запуск ETL-пайплана")
    
    try:
        # Загрузка конфигурации
        config = load_config('config.yaml')
        logger.info("Конфигурация загружена")
        
        taxi_df = load_chicago_taxi_data(
            config['data']['chicago_taxi']['file_path'],
            logger
        )
        
        weather_df = fetch_noaa_weather(
            config['data']['noaa_api'],
            logger
        )
        
        # Объединение данных
        if not weather_df.empty:
            # Проверка колонок
            available_cols = [c for c in ['TAVG', 'PRCP', 'AWND'] if c in weather_df.columns]
            logger.info(f"Доступные погодные колонки: {available_cols}")
            
            if available_cols:
                merged_df = taxi_df.merge(
                    weather_df[['hour'] + available_cols],
                    on='hour',
                    how='left'
                )
                logger.info(f"Объединено {len(merged_df)} записей")
            else:
                merged_df = taxi_df
                logger.warning("Ни одна из ожидаемых колонок не найдена")
        else:
            merged_df = taxi_df
            logger.warning("Данные о погоде отсутствуют")
        
        # Сохранение результата
        output_dir = Path('data/processed')
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / 'merged_data.csv'
        
        if not check_idempotency(str(output_path), logger):
            merged_df.to_csv(str(output_path), index=False)
            logger.info(f"Данные сохранены в {output_path}")
        else:
            logger.info("Данные уже существуют")
        
        logger.info("ETL-Пайплан завершён")
        
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}")
        raise


if __name__ == '__main__':
    main()