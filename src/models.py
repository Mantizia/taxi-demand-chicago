import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from catboost import CatBoostRegressor
from prophet import Prophet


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


def calculate_metrics(y_true, y_pred):
    # Расчёт метрик качества модели
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAPE 
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}


def train_baseline_model(train_df, test_df, target_col='trip_count'):
    # Базовая модель: наивный прогноз (завтра = вчера)
    # Прогноз = значение целевой переменной 24 часа назад
    # Используем лаг 24 как прогноз
    y_pred = test_df[f'{target_col}_lag_24'].values
    y_true = test_df[target_col].values
    
    metrics = calculate_metrics(y_true, y_pred)
    
    return {'model': 'baseline', 'metrics': metrics, 'predictions': y_pred}


def train_catboost_model(train_df, test_df, target_col='trip_count'):
    # Обучение модели CatBoost.
    # Определяем признаки
    exclude_cols = [target_col, 'hour', 'Pickup Community Area']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    
    # Создаём и обучаем модель
    model = CatBoostRegressor(
        iterations=100,
        depth=6,
        learning_rate=0.1,
        loss_function='RMSE',
        verbose=False,
        random_seed=42
    )
    
    model.fit(X_train, y_train)
    
    # Прогноз
    y_pred = model.predict(X_test)
    
    metrics = calculate_metrics(y_test, y_pred)
    
    return {'model': 'catboost', 'metrics': metrics, 'predictions': y_pred}


def train_prophet_model(train_df, test_df, target_col='trip_count'):
    # Обучение модели Prophet для временных рядов
    # Готовим данные для Prophet
    # Агрегируем по времени (сумма по всем районам)
    train_agg = train_df.groupby('hour')[target_col].sum().reset_index()
    train_agg.columns = ['ds', 'y']
    
    test_agg = test_df.groupby('hour')[target_col].sum().reset_index()
    test_agg.columns = ['ds', 'y']
    
    # Создаём и обучаем модель
    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=True,
        changepoint_prior_scale=0.05
    )
    
    model.fit(train_agg)
    
    # Прогноз
    future = model.make_future_dataframe(periods=len(test_agg), freq='h')
    forecast = model.predict(future)
    
    # Берём только тестовый период
    y_pred = forecast['yhat'].iloc[-len(test_agg):].values
    y_true = test_agg['y'].values
    
    metrics = calculate_metrics(y_true, y_pred)
    
    return {'model': 'prophet', 'metrics': metrics, 'predictions': y_pred}


def save_results(results, output_path):
    # Сохранение результатов сравнения моделей
    results_df = pd.DataFrame([
        {
            'model': r['model'],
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
        
        # Загрузка данных
        train_path = 'data/processed/train_features.csv'
        test_path = 'data/processed/test_features.csv'
        
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        logger.info(f"Загружено: train={len(train_df)}, test={len(test_df)}")
        
        # Обучение базовой модели
        logger.info("Обучение базовой модели")
        baseline_result = train_baseline_model(train_df, test_df)
        logger.info(f"Baseline: MAE={baseline_result['metrics']['MAE']:.2f}, "
                    f"RMSE={baseline_result['metrics']['RMSE']:.2f}, "
                    f"MAPE={baseline_result['metrics']['MAPE']:.2f}%")
        
        # Обучение CatBoost
        logger.info("Обучение модели CatBoost")
        catboost_result = train_catboost_model(train_df, test_df)
        logger.info(f"CatBoost: MAE={catboost_result['metrics']['MAE']:.2f}, "
                    f"RMSE={catboost_result['metrics']['RMSE']:.2f}, "
                    f"MAPE={catboost_result['metrics']['MAPE']:.2f}%")
        
        # Обучение Prophet
        logger.info("Обучение модели Prophet")
        prophet_result = train_prophet_model(train_df, test_df)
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