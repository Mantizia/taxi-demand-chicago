import sys
import os
import pandas as pd
import numpy as np
import yaml
import logging
import json
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from catboost import CatBoostRegressor
from prophet import Prophet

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
            logging.FileHandler(log_dir / 'models_log.txt', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_config(config_path='config.yaml'):
    # Загрузка конфигурации
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def load_selected_features(output_dir='data/processed', logger=None):
    # Загрузка отобранных признаков из результатов feature_selection.py
    results_path = Path(output_dir) / 'feature_selection_results.json'
    
    if results_path.exists():
        with open(results_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        selected = results.get('feature_selection', {}).get('selected_features', [])
        if logger:
            logger.info(f"Загружено {len(selected)} отобранных признаков")
        return selected
    else:
        if logger:
            logger.warning("Файл feature_selection_results.json не найден.")
        return None

def calculate_metrics(y_true, y_pred):
    # Расчёт метрик качества модели
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAPE 
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}

def train_baseline_model(X_test, y_test, lag=24):
    # Базовая модель: наивный прогноз
    lag_col = f'trip_count_lag_{lag}'
    if lag_col in X_test.columns:
        y_pred = X_test[lag_col].values
    else:
        y_pred = np.mean(y_test) * np.ones(len(y_test))
    
    metrics = calculate_metrics(y_test, y_pred)
    
    return {'model': 'baseline', 'name': 'Baseline', 'metrics': metrics, 'predictions': y_pred}

def train_catboost_model(X_train, y_train, X_test, y_test, config):
    # Обучение модели CatBoost
    model = CatBoostRegressor(
        iterations=config['models']['catboost']['iterations'],
        depth=config['models']['catboost']['depth'],
        learning_rate=config['models']['catboost']['learning_rate'],
        loss_function='RMSE',
        random_seed=config['validation']['random_seed'],
        verbose=False
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    return {'model': model, 'name': 'CatBoost', 'metrics': metrics, 'predictions': y_pred}

def train_prophet_with_regressors(train_df, test_df, feature_cols, config, max_regressors=5):
    # Обучение модели Prophet с регрессорами
    # Агрегируем по времени
    train_agg = train_df.groupby('hour', as_index=False).agg({
        'trip_count': 'sum',
        **{col: 'mean' for col in feature_cols if col in train_df.columns}
    })
    
    test_agg = test_df.groupby('hour', as_index=False).agg({
        'trip_count': 'sum',
        **{col: 'mean' for col in feature_cols if col in test_df.columns}
    })
    
    # Преобразуем ds к datetime
    train_agg['ds'] = pd.to_datetime(train_agg['hour'])
    test_agg['ds'] = pd.to_datetime(test_agg['hour'])
    
    # Переименовываем для Prophet
    train_agg = train_agg.rename(columns={'trip_count': 'y'})
    test_agg = test_agg.rename(columns={'trip_count': 'y'})
    
    # Заполняем NaN в регрессорах
    for col in feature_cols:
        if col in train_agg.columns:
            train_agg[col] = train_agg[col].fillna(0)
        if col in test_agg.columns:
            test_agg[col] = test_agg[col].fillna(0)
    
    # Выбираем только топ-N признаков как регрессоры
    regressor_cols = [col for col in feature_cols 
                     if col in train_agg.columns and col not in ['ds', 'y', 'hour']][:max_regressors]
    
    # Создаём модель
    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=True,
        changepoint_prior_scale=0.05
    )
    
    # Добавляем регрессоры
    for col in regressor_cols:
        model.add_regressor(col)
    
    # Обучаем модель
    model.fit(train_agg)
    
    # Создаём future dataframe
    future = model.make_future_dataframe(periods=len(test_agg), freq='h')
    
    # Добавляем регрессоры в future
    all_data = pd.concat([
        train_agg[['ds'] + regressor_cols],
        test_agg[['ds'] + regressor_cols]
    ], ignore_index=True).drop_duplicates(subset='ds')
    
    future = future.merge(all_data, on='ds', how='left')
    
    # Заполняем NaN в future
    for col in regressor_cols:
        future[col] = future[col].fillna(0)
    
    # Прогноз
    forecast = model.predict(future)
    
    # Берём только тестовый период
    y_pred = forecast['yhat'].iloc[-len(test_agg):].values
    y_true = test_agg['y'].values
    
    metrics = calculate_metrics(y_true, y_pred)
    
    return {'model': model, 'name': 'Prophet', 'metrics': metrics, 'predictions': y_pred, 'regressors': regressor_cols}

def save_results(results, output_path):
    # Сохранение результатов сравнения моделей
    results_df = pd.DataFrame([
        {
            'model': r.get('name', r['model']),  # Используем name если есть, иначе model
            'MAE': r['metrics']['MAE'],
            'RMSE': r['metrics']['RMSE'],
            'MAPE': r['metrics']['MAPE']
        }
        for r in results
    ])
    
    results_df.to_csv(output_path, index=False)
    
    return results_df

def main():
    # Главная функция обучения моделей
    logger = setup_logging()

    logger.info("Запуск обучения моделей")
    
    try:
        # Загрузка конфигурации
        config = load_config('config.yaml')
        logger.info("Конфигурация загружена")
        
        # Инициализация БД
        db = Database(config['database']['path'])
        logger.info(f"База данных инициализирована: {config['database']['path']}")
        
        # Загрузка данных из БД
        all_df = db.load_features()
        logger.info(f"Загружено {len(all_df)} записей с признаками из БД")
        
        # Загрузка отобранных признаков
        selected_features = load_selected_features(logger=logger)
        
        # Определение целевой переменной и признаков
        target_col = 'trip_count'
        exclude_cols = [target_col, 'hour', 'pickup_community_area', 'latitude', 'longitude', 'created_at']
        
        if selected_features:
            feature_cols = selected_features
            logger.info(f"Используем {len(feature_cols)} отобранных признаков")
        else:
            feature_cols = [col for col in all_df.columns if col not in exclude_cols]
            logger.info(f"Используем {len(feature_cols)} признаков")
        
        X = all_df[feature_cols]
        y = all_df[target_col]
        
        # Разбиение на train/test
        split_idx = int(len(all_df) * 0.8)
        train_df = all_df.iloc[:split_idx].copy()
        test_df = all_df.iloc[split_idx:].copy()
        
        X_train = X.iloc[:split_idx]
        y_train = y.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_test = y.iloc[split_idx:]
        
        logger.info(f"Разбиение: train={len(X_train)}, test={len(X_test)}")
        
        # Обучение базовой модели
        logger.info("Обучение базовой модели (наивный прогноз)")
        baseline_result = train_baseline_model(X_test, y_test, lag=24)
        logger.info(f"Baseline: MAE={baseline_result['metrics']['MAE']:.2f}, "
                    f"RMSE={baseline_result['metrics']['RMSE']:.2f}, "
                    f"MAPE={baseline_result['metrics']['MAPE']:.2f}%")
        
        # Обучение CatBoost
        logger.info("Обучение модели CatBoost")
        catboost_result = train_catboost_model(X_train, y_train, X_test, y_test, config)
        logger.info(f"CatBoost: MAE={catboost_result['metrics']['MAE']:.2f}, "
                    f"RMSE={catboost_result['metrics']['RMSE']:.2f}, "
                    f"MAPE={catboost_result['metrics']['MAPE']:.2f}%")
        
        # Обучение Prophet с регрессорами
        logger.info("Обучение модели Prophet с регрессорами")
        prophet_result = train_prophet_with_regressors(train_df, test_df, feature_cols, config)
        logger.info(f"Prophet: MAE={prophet_result['metrics']['MAE']:.2f}, "
                    f"RMSE={prophet_result['metrics']['RMSE']:.2f}, "
                    f"MAPE={prophet_result['metrics']['MAPE']:.2f}%")
        
        # Сравнение результатов
        results = [baseline_result, catboost_result, prophet_result]
        
        # Сохранение результатов
        output_dir = Path('data/processed')
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / 'model_results.csv'
        
        results_df = save_results(results, output_path)
        logger.info(f"Результаты сохранены в {output_path}")
        logger.info("\nСравнение моделей:")
        logger.info(results_df.to_string(index=False))
        
        # Определение лучшей модели
        best_model = results_df.loc[results_df['MAE'].idxmin()]
        logger.info(f"\nЛучшая модель: {best_model['model']} (MAE={best_model['MAE']:.2f})")
        
        logger.info("Обучение моделей завершено")
        
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}")
        raise

if __name__ == '__main__':
    main()
