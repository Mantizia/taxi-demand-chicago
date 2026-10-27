
import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder


def setup_logging():
    # Настройка логирования
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'feature_engineering_log.txt', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def load_config(config_path='config.yaml'):
    # Загрузка конфигурации
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def create_lag_features(df, target_col='trip_count', lags=None):
    # Создание лаговых признаков
    if lags is None:
        lags = [1, 2, 3, 6, 12, 24, 168]  # часы
    
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df.groupby('Pickup Community Area')[target_col].shift(lag)
    
    return df


def create_rolling_features(df, columns=None, windows=None):
    # Создание признаков на основе скользящих окон
    if columns is None:
        columns = ['trip_count', 'PRCP', 'AWND']  
    if windows is None:
        windows = [3, 6, 12]
    
    for col in columns:
        if col in df.columns:
            for window in windows:
                df[f'{col}_rolling_mean_{window}'] = (
                    df.groupby('Pickup Community Area')[col]
                    .transform(lambda x: x.rolling(window, min_periods=1).mean())
                )
                df[f'{col}_rolling_std_{window}'] = (
                    df.groupby('Pickup Community Area')[col]
                    .transform(lambda x: x.rolling(window, min_periods=1).std())
                )
    
    return df


def create_calendar_features(df):
    # Создание календарных признаков из временной метки
    df['hour'] = pd.to_datetime(df['hour'])
    df['hour_of_day'] = df['hour'].dt.hour
    df['day_of_week'] = df['hour'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['day_of_month'] = df['hour'].dt.day
    df['month'] = df['hour'].dt.month
    
    return df


def encode_categorical_features(df, categorical_col='Pickup Community Area'):
    # Кодирование категориальных признаков (районы)
    # One-Hot Encoding
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoded = encoder.fit_transform(df[[categorical_col]])
    
    # Создаём DataFrame с закодированными признаками
    encoded_df = pd.DataFrame(
        encoded,
        columns=[f'{categorical_col}_{int(cat)}' for cat in encoder.categories_[0]],
        index=df.index
    )
    
    # Объединяем с исходным DataFrame
    df = pd.concat([df.drop(columns=[categorical_col]), encoded_df], axis=1)
    
    return df


def split_temporal_data(df, test_size=0.2):
    # Разбиение данных на train/test с учётом временного порядка
    df = df.sort_values('hour')
    
    split_idx = int(len(df) * (1 - test_size))
    
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    
    return train, test


def check_target_leakage(df, target_col='trip_count'):
    # Проверка отсутствия утечки целевой переменной
    # Проверяем, что все лаговые признаки имеют NaN в первых строках
    lag_cols = [col for col in df.columns if 'lag_' in col]
    
    for col in lag_cols:
        nan_count = df[col].isna().sum()
        if nan_count == 0:
            raise ValueError(f"Возможная утечка: колонка {col} не имеет NaN в начале")
    
    return True


def main():
    # Главная функция формирования признаков
    logger = setup_logging()
    
    logger.info("Запуск формирования признаков")
    
    try:
        # Загрузка конфигурации
        config = load_config('config.yaml')
        logger.info("Конфигурация загружена")
        
        # Загрузка данных
        input_path = 'data/processed/merged_data.csv'
        df = pd.read_csv(input_path)
        logger.info(f"Загружено {len(df)} записей из {input_path}")
        
        # Создание календарных признаков
        df = create_calendar_features(df)
        logger.info("Календарные признаки созданы")
        
        # Создание лаговых признаков
        lags = config.get('features', {}).get('lags', [1, 2, 3, 6, 12, 24, 168])
        df = create_lag_features(df, lags=lags)
        logger.info(f"Лаговые признаки созданы: {lags}")
        
        # Создание признаков скользящих окон
        df = create_rolling_features(df)
        logger.info("Признаки скользящих окон созданы")
        
        # Проверка утечки целевой переменной
        check_target_leakage(df)
        logger.info("Проверка утечки целевой переменной пройдена")
        
        # Удаление NaN только для целевой переменной и лагов и сохраняем строки, где есть хотя бы целевая переменная
        df = df[df['trip_count'].notna()]
        
        # Заполняем лаги нулями (или средним) вместо удаления
        lag_cols = [col for col in df.columns if 'lag_' in col]
        df[lag_cols] = df[lag_cols].fillna(0)
        
        # Заполняем скользящие окна
        rolling_cols = [col for col in df.columns if 'rolling_' in col]
        df[rolling_cols] = df[rolling_cols].fillna(0)
        
        logger.info(f"После обработки NaN: {len(df)} записей")
        
        # Кодирование категориальных признаков
        df = encode_categorical_features(df)
        logger.info("Категориальные признаки закодированы")
        
        # Разбиение на train/test
        train, test = split_temporal_data(df, test_size=0.2)
        logger.info(f"Разбиение: train={len(train)}, test={len(test)}")
        
        # Сохранение результатов
        output_dir = Path('data/processed')
        output_dir.mkdir(exist_ok=True)
        
        train.to_csv(output_dir / 'train_features.csv', index=False)
        test.to_csv(output_dir / 'test_features.csv', index=False)
        
        logger.info(f"Данные сохранены: train_features.csv, test_features.csv")
        logger.info("Формирование признаков завершено")
        
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}")
        raise


if __name__ == '__main__':
    main()