import sys
import os
import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
from prophet import Prophet
import json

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
            logging.FileHandler(log_dir / 'feature_selection_log.txt', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_config(config_path='config.yaml'):
    # Загрузка конфигурации
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def train_baseline_model(X_test, y_test, lag=24):
    # Базовая модель: наивный прогноз
    lag_col = f'trip_count_lag_{lag}'
    if lag_col in X_test.columns:
        y_pred = X_test[lag_col].values
    else:
        y_pred = np.mean(y_test) * np.ones(len(y_test))
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    return {
        'model': 'baseline',
        'MAE': mae,
        'RMSE': rmse,
        'predictions': y_pred
    }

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
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    return {
        'model': model,
        'name': 'catboost',
        'MAE': mae,
        'RMSE': rmse,
        'predictions': y_pred
    }

def train_prophet_with_regressors(train_df, test_df, feature_cols, config, max_regressors=5):
    # Агрегируем по времени
    train_agg = train_df.groupby('hour', as_index=False).agg({
        'trip_count': 'sum',
        **{col: 'mean' for col in feature_cols if col in train_df.columns}
    })
    
    test_agg = test_df.groupby('hour', as_index=False).agg({
        'trip_count': 'sum',
        **{col: 'mean' for col in feature_cols if col in test_df.columns}
    })
    
    # Переименовываем для Prophet
    train_agg = train_agg.rename(columns={'hour': 'ds', 'trip_count': 'y'})
    test_agg = test_agg.rename(columns={'hour': 'ds', 'trip_count': 'y'})
    
    # Преобразуем ds к datetime
    train_agg['ds'] = pd.to_datetime(train_agg['ds'])
    test_agg['ds'] = pd.to_datetime(test_agg['ds'])
    
    # Заполняем NaN в регрессорах 
    for col in feature_cols:
        if col in train_agg.columns:
            train_agg[col] = train_agg[col].fillna(0)
        if col in test_agg.columns:
            test_agg[col] = test_agg[col].fillna(0)
    
    # Выбираем только топ-N признаков как регрессоры
    regressor_cols = [col for col in feature_cols 
                     if col in train_agg.columns and col not in ['ds', 'y']][:max_regressors]
    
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
    
    # Добавляем регрессоры в future через merge, чтобы избежать декартова произведения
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
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    return {
        'model': model,
        'name': 'prophet',
        'MAE': mae,
        'RMSE': rmse,
        'predictions': y_pred,
        'regressors': regressor_cols
    }

def get_catboost_importance(model, feature_names):
    # Способ 1: важность признаков через CatBoost
    importance = model.get_feature_importance()
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance,
        'method': 'catboost'
    })
    importance_df = importance_df.sort_values('importance', ascending=False)
    return importance_df

def get_permutation_importance(model, X_test, y_test, feature_names, n_repeats=5):
    # Способ 2: Permutation Importance
    result = permutation_importance(
        model, X_test, y_test, 
        n_repeats=n_repeats, 
        random_state=42,
        n_jobs=-1,
        scoring='neg_mean_absolute_error'
    )
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': result.importances_mean,
        'method': 'permutation'
    })
    importance_df = importance_df.sort_values('importance', ascending=False)
    
    return importance_df

def select_features_by_importance(importance_df, threshold=1.0):
    # Отбор признаков по порогу важности
    selected = importance_df[importance_df['importance'] >= threshold]['feature'].tolist()
    return selected

def main():
    # Главная функция отбора признаков
    logger = setup_logging()
    
    logger.info("Запуск отбора признаков")
    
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
        
        # Определение целевой переменной и признаков
        target_col = 'trip_count'
        exclude_cols = [target_col, 'hour', 'pickup_community_area', 'latitude', 'longitude', 'created_at']
        feature_cols = [col for col in all_df.columns if col not in exclude_cols]
        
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
        
        # Оценка важности признаков двумя способами
        logger.info("Оценка важности признаков")
        
        # Обучение CatBoost на всех признаках
        logger.info("Обучение CatBoost на всех признаках")
        catboost_full = train_catboost_model(X_train, y_train, X_test, y_test, config)
        logger.info(f"CatBoost на всех признаках: MAE={catboost_full['MAE']:.2f}, RMSE={catboost_full['RMSE']:.2f}")
        
        # Способ 1: Важность через CatBoost
        logger.info("Оценка важности признаков через CatBoost")
        cb_importance = get_catboost_importance(catboost_full['model'], feature_cols)
        
        # Способ 2: Permutation Importance
        logger.info("Оценка важности признаков через Permutation Importance")
        perm_importance = get_permutation_importance(
            catboost_full['model'], X_test, y_test, feature_cols, n_repeats=5
        )
        
        # Сохранение важности признаков
        output_dir = Path('data/processed')
        output_dir.mkdir(exist_ok=True)
        
        # Объединяем два способа
        combined_importance = cb_importance.merge(
            perm_importance[['feature', 'importance']], 
            on='feature', 
            suffixes=('_catboost', '_permutation')
        )
        combined_importance.columns = ['feature', 'importance_catboost', 'method_catboost', 'importance_permutation']
        combined_importance = combined_importance.sort_values('importance_catboost', ascending=False)
        
        combined_importance.to_csv(output_dir / 'feature_importance.csv', index=False)
        logger.info(f"Важность признаков (2 способа) сохранена в {output_dir / 'feature_importance.csv'}")
        
        # Показ
        logger.info("\nВажные признаки (CatBoost):")
        for idx, row in cb_importance.head(10).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.2f}")
        
        # Отбор признаков и оценка влияния на каждую модель
        logger.info("Сравнение моделей до и после отбора")
        
        # Отбор признаков по важности CatBoost (порог = 1.0)
        threshold = 1.0
        selected_features = select_features_by_importance(cb_importance, threshold)
        logger.info(f"\nОтбрано {len(selected_features)} признаков по важности с порогом {threshold}")
        logger.info(f"Отобранные признаки: {', '.join(selected_features[:5])}")
        
        # Подготовка данных с отобранными признаками
        X_train_selected = X_train[selected_features]
        X_test_selected = X_test[selected_features]
        
        # Словарь для хранения результатов
        results = {
            'feature_selection': {
                'method': 'catboost_importance',
                'threshold': threshold,
                'num_selected': len(selected_features),
                'selected_features': selected_features
            },
            'models_comparison': {}
        }
        
        # Baseline
        logger.info("\nBASELINE (наивный прогноз)")
        
        # На всех признаках 
        baseline_full = train_baseline_model(X_test, y_test, lag=24)
        logger.info(f"Baseline на всех признаках : MAE={baseline_full['MAE']:.2f}, RMSE={baseline_full['RMSE']:.2f}")
        
        # На отобранных признаках
        baseline_selected = train_baseline_model(X_test_selected, y_test, lag=24)
        logger.info(f"Baseline на отобранных признаках: MAE={baseline_selected['MAE']:.2f}, RMSE={baseline_selected['RMSE']:.2f}")
        
        results['models_comparison']['baseline'] = {
            'all_features': {'MAE': baseline_full['MAE'], 'RMSE': baseline_full['RMSE'], 'num_features': len(feature_cols)},
            'selected_features': {'MAE': baseline_selected['MAE'], 'RMSE': baseline_selected['RMSE'], 'num_features': len(selected_features)},
            'mae_diff': baseline_full['MAE'] - baseline_selected['MAE'],
            'rmse_diff': baseline_full['RMSE'] - baseline_selected['RMSE']
        }
        
        # CatBoost
        logger.info("\nCatBoost")
        
        # На всех признаках
        catboost_full = train_catboost_model(X_train, y_train, X_test, y_test, config)
        logger.info(f"CatBoost на всех признаках: MAE={catboost_full['MAE']:.2f}, RMSE={catboost_full['RMSE']:.2f}")
        
        # На отобранных признаках
        catboost_selected = train_catboost_model(X_train_selected, y_train, X_test_selected, y_test, config)
        logger.info(f"CatBoost на отобранных признаках: MAE={catboost_selected['MAE']:.2f}, RMSE={catboost_selected['RMSE']:.2f}")
        
        results['models_comparison']['catboost'] = {
            'all_features': {'MAE': catboost_full['MAE'], 'RMSE': catboost_full['RMSE'], 'num_features': len(feature_cols)},
            'selected_features': {'MAE': catboost_selected['MAE'], 'RMSE': catboost_selected['RMSE'], 'num_features': len(selected_features)},
            'mae_diff': catboost_full['MAE'] - catboost_selected['MAE'],
            'rmse_diff': catboost_full['RMSE'] - catboost_selected['RMSE']
        }
        
        # Prophet с регрессорами
        logger.info("\nProphet с регрессорами")
        
        # На всех признаках
        prophet_full = train_prophet_with_regressors(train_df, test_df, feature_cols, config)
        logger.info(f"Prophet на всех признаках, {len(prophet_full['regressors'])} регрессоров: MAE={prophet_full['MAE']:.2f}, RMSE={prophet_full['RMSE']:.2f}")
        
        # На отобранных признаках
        prophet_selected = train_prophet_with_regressors(train_df, test_df, selected_features, config)
        logger.info(f"Prophet на отобранных признаках, {len(prophet_selected['regressors'])} регрессоров: MAE={prophet_selected['MAE']:.2f}, RMSE={prophet_selected['RMSE']:.2f}")
        
        results['models_comparison']['prophet'] = {
            'all_features': {'MAE': prophet_full['MAE'], 'RMSE': prophet_full['RMSE'], 'num_features': len(prophet_full['regressors'])},
            'selected_features': {'MAE': prophet_selected['MAE'], 'RMSE': prophet_selected['RMSE'], 'num_features': len(prophet_selected['regressors'])},
            'mae_diff': prophet_full['MAE'] - prophet_selected['MAE'],
            'rmse_diff': prophet_full['RMSE'] - prophet_selected['RMSE']
        }
        
        # Итоговое сравнение
        logger.info("Итоговое сравнение качества")
        
        for model_name in ['baseline', 'catboost', 'prophet']:
            res = results['models_comparison'][model_name]
            mae_diff = res['mae_diff']
            rmse_diff = res['rmse_diff']
            
            logger.info(f"\n{model_name.upper()}:")
            logger.info(f"  MAE: {res['all_features']['MAE']:.2f} → {res['selected_features']['MAE']:.2f} ({'+' if mae_diff > 0 else ''}{mae_diff:.2f})")
            logger.info(f"  RMSE: {res['all_features']['RMSE']:.2f} → {res['selected_features']['RMSE']:.2f} ({'+' if rmse_diff > 0 else ''}{rmse_diff:.2f})")
            logger.info(f"  Признаков: {res['all_features']['num_features']} → {res['selected_features']['num_features']}")
        
        # Сохраняем результаты в JSON
        with open(output_dir / 'feature_selection_results.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=lambda x: float(x) if isinstance(x, np.floating) else x)
        
        logger.info(f"\nРезультаты отбора признаков сохранены в {output_dir / 'feature_selection_results.json'}")
        logger.info("Отбор признаков завершён")
        
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}")
        raise

if __name__ == '__main__':
    main()
