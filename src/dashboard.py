import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import yaml
import json

# Добавляем путь к текущей папке, чтобы импортировать database.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from database import Database

# Справочник районов Чикаго 
AREA_NAMES = {
    3.0: "Douglas",
    6.0: "Near West Side",
    7.0: "Lake View",
    8.0: "Near North Side",
    14.0: "Irving Park",
    23.0: "Lincoln Park",
    27.0: "Logan Square",
    28.0: "West Town",
    32.0: "Loop (Downtown)",
    33.0: "Near South Side",
    56.0: "West Lawn",
    76.0: "O'Hare Airport",
    77.0: "Edison Park"
}

def get_area_name(area_id):
    # Получить название района по номеру
    return AREA_NAMES.get(area_id, f"Area {int(area_id)}")

# Настройка страницы
st.set_page_config(
    page_title="Taxi Demand Chicago Dashboard",
    page_icon="🚕",
    layout="wide"
)

def load_config(config_path='config.yaml'):
    # Загрузка конфигурации
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def load_data_from_db(db, start_date=None, end_date=None, areas=None):
    # Загрузка данных из БД с фильтрацией
    features_df = db.load_features(start_date, end_date, areas)
    return features_df

def load_model_results():
    # Загрузка результатов моделей
    results_path = 'data/processed/model_results.csv'
    if Path(results_path).exists():
        return pd.read_csv(results_path)
    return None

def load_feature_importance():
    # Загрузка важности признаков
    importance_path = 'data/processed/feature_importance.csv'
    if Path(importance_path).exists():
        return pd.read_csv(importance_path)
    return None

def aggregate_by_period(df, period, time_col='hour', value_col='trip_count'):
    # Агрегация данных по выбранному периоду
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    
    if period == '7d':
        # Почасовые данные за последние 7 дней
        return df.tail(168)
    elif period == '30d':
        # Почасовые данные за последние 30 дней
        return df.tail(720)
    else:  # 'all'
        # Агрегация по дням для всего периода 
        df['date'] = df[time_col].dt.date
        aggregated = df.groupby('date')[value_col].sum().reset_index()
        aggregated['date'] = pd.to_datetime(aggregated['date'])
        return aggregated


def create_actual_vs_predicted_chart(df, period='7d'):
    # График фактических значений и прогноза
    # Агрегируем по времени
    df_agg = df.groupby('hour')['trip_count'].sum().reset_index()
    df_agg['hour'] = pd.to_datetime(df_agg['hour'])
    
    # Применяем выбранный период
    if period == 'all':
        # Для всего периода агрегируем по дням
        df_agg['date'] = df_agg['hour'].dt.date
        df_agg = df_agg.groupby('date')['trip_count'].sum().reset_index()
        df_agg['date'] = pd.to_datetime(df_agg['date'])
        df_agg['predicted'] = df_agg['trip_count'].shift(1)  
        df_agg = df_agg.dropna()
        x_col = 'date'
    else:
        # Для 7 и 30 дней
        hours = 168 if period == '7d' else 720
        df_agg = df_agg.tail(hours)
        df_agg['predicted'] = df_agg['trip_count'].shift(24)  
        df_agg = df_agg.dropna()
        x_col = 'hour'
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df_agg[x_col],
        y=df_agg['trip_count'],
        mode='lines',
        name='Факт',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=df_agg[x_col],
        y=df_agg['predicted'],
        mode='lines',
        name='Прогноз',
        line=dict(color='red', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title=None, 
        xaxis_title='Время',
        yaxis_title='Количество поездок',
        template='plotly_white',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def create_demand_chart(df, selected_areas, period='7d'):
    # График спроса по выбранным районам
    df_filtered = df[df['area_name'].isin(selected_areas)]
    
    df_agg = df_filtered.groupby('hour')['trip_count'].sum().reset_index()
    df_agg['hour'] = pd.to_datetime(df_agg['hour'])
    
    # Применяем выбранный период
    if period == 'all':
        df_agg['date'] = df_agg['hour'].dt.date
        df_agg = df_agg.groupby('date')['trip_count'].sum().reset_index()
        df_agg['date'] = pd.to_datetime(df_agg['date'])
        x_col = 'date'
        title = 'Спрос на такси по дням'
    else:
        hours = 168 if period == '7d' else 720
        df_agg = df_agg.tail(hours)
        x_col = 'hour'
        title = f'Спрос на такси'
    
    fig = px.line(
        df_agg,
        x=x_col,
        y='trip_count',
        title=title,
        labels={x_col: 'Время', 'trip_count': 'Количество поездок'}
    )
    
    fig.update_layout(
        xaxis_title='Время',
        yaxis_title='Количество поездок',
        template='plotly_white'
    )
    
    return fig

def create_weather_impact_chart(df, period='7d'):
    # График влияния погоды на спрос
    df_filtered = df.dropna(subset=['PRCP', 'AWND']).copy()
    
    # Применяем выбранный период
    if period == '7d':
        df_filtered = df_filtered.tail(168)
    elif period == '30d':
        df_filtered = df_filtered.tail(720)
    # Для всех данных
    
    fig = px.scatter(
        df_filtered,
        x='PRCP',
        y='trip_count',
        color='AWND',
        size='trip_count',
        title='Влияние осадков и ветра на спрос',
        labels={
            'PRCP': 'Осадки (мм)',
            'AWND': 'Скорость ветра (м/с)',
            'trip_count': 'Количество поездок'
        }
    )
    
    fig.update_layout(template='plotly_white')
    
    return fig

def create_area_comparison_chart(df, selected_areas):
    # Сравнение спроса по районам
    df_filtered = df[df['area_name'].isin(selected_areas)]
    
    df_agg = df_filtered.groupby('area_name')['trip_count'].mean().reset_index()
    df_agg.columns = ['Район', 'Средний спрос']
    
    fig = px.bar(
        df_agg,
        x='Район',
        y='Средний спрос',
        title='Средний спрос по районам',
        labels={'Район': 'Район', 'Средний спрос': 'Среднее количество поездок в час'}
    )
    
    fig.update_layout(template='plotly_white')
    
    return fig

def create_hourly_pattern_chart(df):
    # Паттерн спроса по часам дня
    df['hour'] = pd.to_datetime(df['hour'])
    df['hour_of_day'] = df['hour'].dt.hour
    
    df_agg = df.groupby('hour_of_day')['trip_count'].mean().reset_index()
    
    fig = px.line(
        df_agg,
        x='hour_of_day',
        y='trip_count',
        title='График спроса в течение суток',
        labels={'hour_of_day': 'Час дня', 'trip_count': 'Среднее количество поездок'}
    )
    
    fig.update_layout(
        xaxis_title='Час дня',
        yaxis_title='Среднее количество поездок',
        template='plotly_white'
    )
    
    return fig

def create_feature_importance_chart(importance_df):
    # График важности признаков
    if importance_df is None or importance_df.empty:
        return None
    
    # Берём признаки
    top_features = importance_df.head(15).copy()
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=top_features['feature'],
        x=top_features['importance_catboost'],
        name='CatBoost',
        orientation='h',
        marker_color='blue'
    ))
    
    if 'importance_permutation' in top_features.columns:
        fig.add_trace(go.Bar(
            y=top_features['feature'],
            x=top_features['importance_permutation'],
            name='Permutation',
            orientation='h',
            marker_color='orange'
        ))
    
    fig.update_layout(
        title=' Важность признаков',
        xaxis_title='Важность',
        yaxis_title='Признак',
        template='plotly_white',
        barmode='group',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def main():
    # Главная функция дашборда
    st.title("🚕 Taxi Demand Chicago Dashboard")
    st.markdown("### Прогнозно-аналитическая система для прогнозирования спроса на такси")
    
    # Загрузка конфигурации
    config = load_config('config.yaml')
    
    # Инициализация БД
    db = Database(config['database']['path'])
    
    # Получаем доступные даты
    available_dates = db.get_available_dates()
    
    if available_dates is None:
        st.error(" База данных пуста. Запустите src/data_collection.py")
        return
    
    min_date = pd.to_datetime(available_dates['min'])
    max_date = pd.to_datetime(available_dates['max'])
    
    # Боковая панель с фильтрами
    st.sidebar.header("🔍 Фильтры")
    
    # Выбор периода для графиков
    st.sidebar.subheader("📅 Период отображения")
    chart_period = st.sidebar.radio(
        "Выберите период для графиков:",
        options=['7d', '30d', 'all'],
        format_func=lambda x: {'7d': '📆 Последние 7 дней', '30d': '📆 Последние 30 дней', 'all': '📆 Весь период'}[x],
        index=0
    )
    
    # Выбор периода данных 
    st.sidebar.subheader("🗓️ Диапазон данных")
    start_date = st.sidebar.date_input(
        "Начальная дата",
        value=min_date.date(),
        min_value=min_date.date(),
        max_value=max_date.date()
    )
    
    end_date = st.sidebar.date_input(
        "Конечная дата",
        value=max_date.date(),
        min_value=min_date.date(),
        max_value=max_date.date()
    )
    
    # Выбор районов
    st.sidebar.subheader("🏙️ Районы")
    all_areas = db.get_available_areas()
    all_area_names = [get_area_name(area) for area in all_areas]
    
    selected_area_names = st.sidebar.multiselect(
        "Выберите районы:",
        options=all_area_names,
        default=all_area_names[:5]
    )
    
    # Преобразуем названия обратно в номера для запроса к БД
    selected_areas = [area for area, name in zip(all_areas, all_area_names) if name in selected_area_names]
    
    if not selected_areas:
        st.warning("⚠️ Выберите хотя бы один район")
        return
    
    # Загрузка данных из БД с фильтрацией
    try:
        # Преобразуем даты в формат для запроса
        start_date_str = start_date.strftime('%Y-%m-%d')
        end_date_str = end_date.strftime('%Y-%m-%d')
        
        df = load_data_from_db(db, start_date_str, end_date_str, selected_areas)
        
        # Добавляем названия районов
        df['area_name'] = df['pickup_community_area'].apply(get_area_name)
        
        # Применяем фильтр по периоду отображения
        df['hour'] = pd.to_datetime(df['hour'])
        
        if chart_period == '7d':
            # Последние 7 дней из выбранного диапазона
            max_date = df['hour'].max()
            min_date_filter = max_date - pd.Timedelta(days=7)
            df = df[df['hour'] >= min_date_filter]
        elif chart_period == '30d':
            # Последние 30 дней из выбранного диапазона
            max_date = df['hour'].max()
            min_date_filter = max_date - pd.Timedelta(days=30)
            df = df[df['hour'] >= min_date_filter]
        # Для всех данных из выбранного диапазона
        
        st.success(f" Загружено {len(df)} записей за период {start_date} — {end_date}")
    except Exception as e:
        st.error(f" Ошибка загрузки данных: {e}")
        return
    
    # Основной контент
    st.markdown("---")
    
    # Метрики моделей
    st.subheader(" Метрики моделей")
    model_results = load_model_results()
    
    if model_results is not None:
        col1, col2, col3 = st.columns(3)
        
        best_model = model_results.loc[model_results['MAE'].idxmin()]
        
        col1.metric("Лучшая модель", best_model['model'])
        col2.metric("MAE", f"{best_model['MAE']:.2f}")
        col3.metric("MAPE", f"{best_model['MAPE']:.1f}%")
        
        # Таблица сравнения моделей
        display_df = model_results[['model', 'MAE', 'RMSE', 'MAPE']].copy()
        display_df.columns = ['Модель', 'MAE', 'RMSE', 'MAPE']
        st.dataframe(display_df, use_container_width=True)
        
        # Общее объяснение метрик
        st.info("""
        **Что означают эти метрики?**
        - **MAE (Mean Absolute Error)** — средняя абсолютная ошибка. Показывает, на сколько единиц в среднем ошибается модель. Чем меньше, тем лучше.
        - **RMSE (Root Mean Square Error)** — корень из среднеквадратичной ошибки. Это метрика показывает, насколько в среднем прогнозы модели отклоняются от реальных значений.
        - **MAPE (Mean Absolute Percentage Error)** — средняя абсолютная процентная ошибка. Показывает, на сколько процентов в среднем прогноз отклоняется от фактических значений.
        """)
    else:
        st.warning("⚠️ Результаты моделей не найдены. Запустите src/models.py")
    
    st.markdown("---")
    
    # График факта и прогноза
    st.subheader(" Факт и прогноз")
    fig_actual_pred = create_actual_vs_predicted_chart(df, chart_period)
    st.plotly_chart(fig_actual_pred, use_container_width=True)
    
    st.markdown("---")
    
    # Графики
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(" Спрос по времени")
        fig_demand = create_demand_chart(df, selected_area_names, chart_period)
        st.plotly_chart(fig_demand, use_container_width=True)
    
    with col2:
        st.subheader(" Влияние погоды")
        fig_weather = create_weather_impact_chart(df, chart_period)
        st.plotly_chart(fig_weather, use_container_width=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(" Сравнение районов")
        fig_areas = create_area_comparison_chart(df, selected_area_names)
        st.plotly_chart(fig_areas, use_container_width=True)
    
    with col2:
        st.subheader(" Средний спрос по часам дня")
        fig_hourly = create_hourly_pattern_chart(df)
        st.plotly_chart(fig_hourly, use_container_width=True)
    
    st.markdown("---")
    
    # Важность признаков
    st.subheader(" Важность признаков")
    importance_df = load_feature_importance()
    
    if importance_df is not None:
        fig_importance = create_feature_importance_chart(importance_df)
        if fig_importance:
            st.plotly_chart(fig_importance, use_container_width=True)
        else:
            st.warning("Не удалось построить график важности признаков")
    else:
        st.warning("⚠️ Данные о важности признаков не найдены. Запустите src/feature_selection.py")
    
    st.markdown("---")
        
    st.subheader("Интерпретируемость моделей")
    
    # Создаём вкладки для разных аспектов интерпретируемости и карта
    tab1, tab2, tab3, tab4 = st.tabs([
        " Объяснение прогноза (SHAP)",
        " Зависимость от признаков (PDP)",
        " Сравнение периодов",
        " Карта поездок"
    ])
    
    with tab1:
        st.markdown("### Объяснение отдельного прогноза")
        st.markdown("Выберите дату и район, чтобы увидеть вклад каждого признака в прогноз.")
        
        # Загрузка SHAP-значений
        shap_path = Path('data/processed/shap_values.csv')
        
        if not shap_path.exists():
            st.warning("⚠️ SHAP-значения не найдены")
        else:
            shap_df = pd.read_csv(shap_path)
            
            # Определяем список признаков (без метаданных)
            meta_cols = ['hour', 'pickup_community_area', 'trip_count']
            feature_cols = [col for col in shap_df.columns if col not in meta_cols]
            
            # Фильтры выбора
            col1, col2 = st.columns(2)
            
            with col1:
                # Получаем доступные даты из SHAP-файла
                shap_df['hour_dt'] = pd.to_datetime(shap_df['hour'])
                available_dates = sorted(shap_df['hour_dt'].dt.date.unique())
                
                selected_date = st.date_input(
                    "Выберите дату:",
                    value=available_dates[0] if available_dates else min_date.date(),
                    min_value=min(available_dates) if available_dates else min_date.date(),
                    max_value=max(available_dates) if available_dates else max_date.date()
                )
            
            with col2:
                selected_area = st.selectbox(
                    "Выберите район:",
                    options=selected_area_names
                )
            
            # Находим ID района
            area_id = None
            for area, name in zip(all_areas, all_area_names):
                if name == selected_area:
                    area_id = area
                    break
            
            # Ищем данные в SHAP-файле
            selected_date_str = pd.Timestamp(selected_date).strftime('%Y-%m-%d %H:%M:%S')
            
            mask = (
                (shap_df['hour'] == selected_date_str) & 
                (shap_df['pickup_community_area'] == area_id)
            )
            matched_rows = shap_df[mask]
            
            if len(matched_rows) > 0:
                # Берём первую найденную строку
                shap_row = matched_rows.iloc[0]
                actual_value = shap_row['trip_count']
                
                # Получаем только SHAP-значения (без метаданных)
                shap_values_row = shap_row[feature_cols]
                
                # Показываем результат
                st.markdown(f"**Прогноз для {selected_date} в районе {selected_area}:**")
                st.info(f" Фактическое значение: **{int(actual_value)}** поездок")
                
                # Сортируем признаки по абсолютному значению SHAP
                shap_sorted = shap_values_row.abs().sort_values(ascending=False).head(10)
                
                fig_shap = go.Figure()
                
                fig_shap.add_trace(go.Bar(
                    y=shap_sorted.index,
                    x=shap_sorted.values,
                    orientation='h',
                    marker_color=['blue' if shap_values_row[feat] > 0 else 'red' 
                                 for feat in shap_sorted.index],
                    text=[f"{shap_values_row[feat]:.2f}" for feat in shap_sorted.index],
                    textposition='auto'
                ))
                
                fig_shap.update_layout(
                    title='Признаки по влиянию на прогноз',
                    xaxis_title='Вклад признака',
                    yaxis_title='Признак',
                    template='plotly_white'
                )
                
                st.plotly_chart(fig_shap, use_container_width=True)
                
                # Пояснение
                st.markdown("""
                **Обозначения:**  
                🔵 — признаки, которые увеличили прогноз  
                🔴 — признаки, которые уменьшили прогноз
                """)
            else:
                st.warning(f"Нет SHAP-данных для {selected_date} в районе {selected_area}. "
                          f"Попробуйте другую дату.")
    
    with tab2:
        st.markdown("### Зависимость прогноза от значения признака (Partial Dependence Plots)")
        st.markdown("Графики показывают, как изменяется прогноз при изменении значения признака")
        
        pdp_path = Path('data/processed/pdp_plots.png')
        
        if pdp_path.exists():
            st.image(str(pdp_path), caption='PDP для 3 признаков', width='stretch')
        else:
            st.warning("⚠️ PDP графики не найдены")
    
    with tab3:
        st.markdown("### Сравнение важности признаков между периодами")
        st.markdown("Сравнение структуры важности признаков")
        
        comparison_path = Path('data/processed/feature_importance_comparison.csv')
        
        if comparison_path.exists():
            comparison_df = pd.read_csv(comparison_path)
            
            # Берём признаки
            top_10 = comparison_df.head(10)
            
            fig_comparison = go.Figure()
            
            fig_comparison.add_trace(go.Bar(
                y=top_10['feature'],
                x=top_10['importance_january'],
                name='Январь 2024',
                orientation='h',
                marker_color='blue'
            ))
            
            fig_comparison.add_trace(go.Bar(
                y=top_10['feature'],
                x=top_10['importance_february'],
                name='Февраль 2024',
                orientation='h',
                marker_color='orange'
            ))
            
            fig_comparison.update_layout(
                title='Важность признаков',
                xaxis_title='Важность признака',
                yaxis_title='Признак',
                template='plotly_white',
                barmode='group',
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            st.plotly_chart(fig_comparison, use_container_width=True)
            
            # Анализ изменений
            st.markdown("### Анализ изменений")
            
            # Находим признаки с наибольшим изменением
            comparison_df['diff'] = (comparison_df['importance_february'] - comparison_df['importance_january']).abs()
            top_changes = comparison_df.nlargest(3, 'diff')
            
            st.markdown("**Признаки с наибольшим изменением важности:**")
            for idx, row in top_changes.iterrows():
                change = row['importance_february'] - row['importance_january']
                direction = "увеличилась" if change > 0 else "уменьшилась"
                st.markdown(f"- **{row['feature']}**: важность {direction} на {abs(change):.2f}")
        else:
            st.warning("⚠️ Данные сравнения не найдены. Запустите src/interpretability.py")
    
    with tab4:
        st.markdown("### Географическое распределение спроса на такси")
        st.markdown("Карта показывает плотность поездок по районам Чикаго. Размер и цвет точки отражают количество поездок.")
        
        # Реальные координаты центров районов Чикаго
        AREA_COORDINATES = {
            3.0: {'lat': 41.8486, 'lon': -87.6156},   # Douglas
            6.0: {'lat': 41.8781, 'lon': -87.6598},   # Near West Side
            7.0: {'lat': 41.9403, 'lon': -87.6542},   # Lake View
            8.0: {'lat': 41.8986, 'lon': -87.6279},   # Near North Side
            14.0: {'lat': 41.9536, 'lon': -87.7298},  # Irving Park
            23.0: {'lat': 41.9214, 'lon': -87.6467},  # Lincoln Park
            27.0: {'lat': 41.9292, 'lon': -87.7073},  # Logan Square
            28.0: {'lat': 41.9003, 'lon': -87.6773},  # West Town
            32.0: {'lat': 41.8781, 'lon': -87.6298},  # Loop (Downtown)
            33.0: {'lat': 41.8581, 'lon': -87.6198},  # Near South Side
            56.0: {'lat': 41.7736, 'lon': -87.7098},  # West Lawn
            76.0: {'lat': 41.9786, 'lon': -87.9048},  # O'Hare Airport
            77.0: {'lat': 41.9886, 'lon': -87.8048},  # Edison Park
        }
        
        # Агрегируем по районам (только сумма поездок)
        map_data = df.groupby('pickup_community_area').agg({
            'trip_count': 'sum',
            'area_name': 'first'
        }).reset_index()
        
        # Добавляем реальные координаты центров районов
        map_data['latitude'] = map_data['pickup_community_area'].map(
            lambda x: AREA_COORDINATES.get(x, {}).get('lat', 41.8781)
        )
        map_data['longitude'] = map_data['pickup_community_area'].map(
            lambda x: AREA_COORDINATES.get(x, {}).get('lon', -87.6298)
        )
        
        # Создаём логарифмическую шкалу для размера точек
        import numpy as np
        map_data['trip_count_log'] = np.log1p(map_data['trip_count'])
        
        fig_map = px.scatter_map(
            map_data,
            lat='latitude',
            lon='longitude',
            size='trip_count_log',
            color='trip_count',
            hover_name='area_name',
            hover_data={
                'trip_count': True,
                'trip_count_log': False,
                'latitude': False,
                'longitude': False
            },
            color_continuous_scale='plasma',  
            size_max=25,
            zoom=10,
            center={'lat': 41.8781, 'lon': -87.6298},
            title='Плотность поездок по районам Чикаго'
        )
          
        st.plotly_chart(fig_map, use_container_width=True)
        
        # Дополнительная информация
        st.markdown("### Районы по количеству поездок")
        
        top_areas = map_data.nlargest(5, 'trip_count')[['area_name', 'trip_count', 'latitude', 'longitude']]
        top_areas.columns = ['Район', 'Всего поездок', 'Широта', 'Долгота']
        
        st.dataframe(top_areas, use_container_width=True)
        
if __name__ == '__main__':
    main()
