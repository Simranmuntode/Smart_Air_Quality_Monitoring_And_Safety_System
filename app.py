from flask import Flask, render_template, jsonify

import pandas as pd
import os
from datetime import datetime, timedelta
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# ==================== CORE AIR QUALITY FUNCTIONS ====================

def calculate_air_quality_score(mq135, mq6, temp, humidity):
    """Optimized scoring algorithm"""
    if mq135 <= 50: air_score = 60
    elif mq135 <= 100: air_score = 50
    elif mq135 <= 150: air_score = 40
    elif mq135 <= 200: air_score = 25
    elif mq135 <= 300: air_score = 15
    elif mq135 <= 400: air_score = 8
    else: air_score = 3
    
    temp_score = max(0, 20 - abs(temp - 23) * 0.8)
    humidity_score = max(0, 20 - abs(humidity - 45) * 0.4)
    
    return min(100, air_score + temp_score + humidity_score)

def analyze_time_patterns(df):
    """Simplified pattern analysis"""
    insights = ["🕒 **HOURLY AIR QUALITY ANALYSIS:"]
    
    df['hour'] = df['timestamp'].dt.hour
    hourly_stats = df.groupby('hour')['field4'].agg(['mean', 'count']).round(1)
    
    if len(hourly_stats) < 6:
        insights.append("   • Insufficient data for hourly pattern analysis")
        return insights
    
    aqi_variation = hourly_stats['mean'].max() - hourly_stats['mean'].min()
    
    if aqi_variation < 15:
        insights.append("   • Air quality remains consistently stable")
        insights.append(f"   • Maximum variation: {aqi_variation:.1f} AQI points")
    else:
        valid_hours = hourly_stats[hourly_stats['count'] >= 3]
        if len(valid_hours) >= 6:
            worst_3 = valid_hours.nsmallest(3, 'mean')
            best_3 = valid_hours.nlargest(3, 'mean')
            
            insights.append("   📉 **PEAK POLLUTION HOURS:**")
            for hour in worst_3.index:
                insights.append(f"      • {hour:02d}:00 - AQI: {worst_3.loc[hour, 'mean']:.0f}")
            
            insights.append("   📈 **CLEANEST AIR HOURS:**")
            for hour in best_3.index:
                insights.append(f"      • {hour:02d}:00 - AQI: {best_3.loc[hour, 'mean']:.0f}")
    
    return insights

def analyze_air_quality_timeline(df):
    """Optimized timeline analysis"""
    timeline = ["📅 **DAILY AIR QUALITY TIMELINE:**"]
    
    df['date'] = df['timestamp'].dt.date
    daily_quality = df.groupby('date').agg({
        'aq_score': 'mean', 'field4': 'mean'
    }).round(1)
    
    if len(daily_quality) >= 3:
        best_day = daily_quality['aq_score'].idxmax()
        best_score = daily_quality['aq_score'].max()
        worst_day = daily_quality['aq_score'].idxmin() 
        worst_score = daily_quality['aq_score'].min()
        
        timeline.append(f"   🏆 **Best Day**: {best_day} (Score: {best_score}/100)")
        timeline.append(f"   ⚠️ **Worst Day**: {worst_day} (Score: {worst_score}/100)")
        
        excellent = len(daily_quality[daily_quality['aq_score'] >= 80])
        good = len(daily_quality[(daily_quality['aq_score'] >= 60) & (daily_quality['aq_score'] < 80)])
        fair = len(daily_quality[(daily_quality['aq_score'] >= 40) & (daily_quality['aq_score'] < 60)])
        poor = len(daily_quality[daily_quality['aq_score'] < 40])
        
        timeline.append("   📊 **Quality Distribution:**")
        timeline.append(f"      • Excellent (≥80): {excellent} days")
        timeline.append(f"      • Good (60-79): {good} days") 
        timeline.append(f"      • Fair (40-59): {fair} days")
        timeline.append(f"      • Poor (<40): {poor} days")
    else:
        timeline.append(f"   • Limited data: {len(daily_quality)} day(s) available")
    
    return timeline

def analyze_pollution_events(df):
    """Simplified pollution analysis"""
    events = ["⚠️ **POLLUTION EVENT ANALYSIS:**"]
    
    avg_aqi = df['field4'].mean()
    std_aqi = df['field4'].std()
    
    if std_aqi < 15:
        events.append("   • Pollution levels remain consistently stable")
        events.append(f"   • Average AQI: {avg_aqi:.0f} (±{std_aqi:.1f})")
    else:
        high_threshold = avg_aqi + (std_aqi * 1.5)
        high_events = df[df['field4'] > high_threshold]
        
        if len(high_events) > 0:
            events.append(f"   🚨 **High Pollution Events**: {len(high_events)} detected")
            high_events['date'] = high_events['timestamp'].dt.date
            daily_events = high_events.groupby('date').size()
            
            if len(daily_events) > 0:
                events.append("   📅 **Days with elevated pollution:**")
                for date, count in daily_events.nlargest(3).items():
                    max_aqi = high_events[high_events['date'] == date]['field4'].max()
                    events.append(f"      • {date}: {count} readings (Max AQI: {max_aqi:.0f})")
    
    return events

def generate_detailed_insights(df):
    """Optimized insights"""
    insights = ["🔍 **ENVIRONMENTAL INSIGHTS:**"]
    
    # Correlations
    temp_corr = df['field1'].corr(df['field4'])
    humidity_corr = df['field2'].corr(df['field4'])
    
    if abs(temp_corr) > 0.2:
        direction = "increases" if temp_corr > 0 else "decreases"
        insights.append(f"   🌡️ **Temperature**: Pollution {direction} with temperature (r={temp_corr:.2f})")
    
    if abs(humidity_corr) > 0.2:
        direction = "increases" if humidity_corr > 0 else "decreases" 
        insights.append(f"   💧 **Humidity**: Pollution {direction} with humidity (r={humidity_corr:.2f})")
    
    # Summary stats
    insights.append("📊 **SUMMARY STATISTICS:**")
    insights.append(f"   • Average Score: {df['aq_score'].mean():.1f}/100")
    insights.append(f"   • Average AQI: {df['field4'].mean():.0f}")
    insights.append(f"   • Score Range: {df['aq_score'].min():.1f} - {df['aq_score'].max():.1f}")
    insights.append(f"   • AQI Range: {df['field4'].min():.0f} - {df['field4'].max():.0f}")
    
    return insights

# ==================== ENHANCED AI FUNCTIONS ====================

def create_ai_features(df):
    """Enhanced feature engineering for better AQI prediction"""
    df = df.copy()
    
    # Basic time features
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Enhanced rolling averages
    df['aqi_rolling_6h'] = df['field4'].rolling(window=6, min_periods=1).mean()
    df['aqi_rolling_12h'] = df['field4'].rolling(window=12, min_periods=1).mean()
    df['temp_rolling_6h'] = df['field1'].rolling(window=6, min_periods=1).mean()
    
    # Cyclical time features (better for ML models)
    df['sin_hour'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['cos_hour'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
    df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Lag features (previous hours' data)
    df['aqi_lag_1'] = df['field4'].shift(1)
    df['aqi_lag_2'] = df['field4'].shift(2)
    df['temp_lag_1'] = df['field1'].shift(1)
    
    # Rate of change features
    df['aqi_1h_change'] = df['field4'].diff(1)
    df['temp_1h_change'] = df['field1'].diff(1)
    
    return df

def train_predictive_model(df):
    """Train improved AI model to predict next hour's AQI"""
    if len(df) < 30:
        return {"error": "Need at least 30 data points for accurate AI prediction"}
    
    try:
        # Prepare data with enhanced features
        df = create_ai_features(df)
        df = df.dropna()
        
        # Create target (next hour's AQI)
        df['next_hour_aqi'] = df['field4'].shift(-1)
        df = df.dropna()
        
        if len(df) < 15:
            return {"error": "Not enough consecutive data for reliable prediction"}
        
        # Enhanced feature set
        feature_cols = [
            'field1', 'field2', 'field3', 'field4',
            'hour', 'day_of_week', 'month', 'is_weekend',
            'aqi_rolling_6h', 'aqi_rolling_12h', 'temp_rolling_6h',
            'sin_hour', 'cos_hour', 'sin_month', 'cos_month',
            'aqi_lag_1', 'aqi_lag_2', 'temp_lag_1',
            'aqi_1h_change', 'temp_1h_change'
        ]
        
        # Only use features that exist in the dataframe
        available_features = [col for col in feature_cols if col in df.columns]
        X = df[available_features]
        y = df['next_hour_aqi']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # IMPROVED MODEL with better parameters
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        
        # Enhanced evaluation
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Create models directory if it doesn't exist
        os.makedirs('ai_models', exist_ok=True)
        
        # Save model and feature list
        joblib.dump(model, 'ai_models/aqi_predictor.pkl')
        joblib.dump(available_features, 'ai_models/feature_columns.pkl')
        
        # Get feature importance
        importance = dict(zip(available_features, model.feature_importances_))
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'model_trained': True,
            'prediction_accuracy': f"±{mae:.1f} AQI points",
            'rmse_accuracy': f"±{rmse:.1f} AQI points",
            'r2_score': f"{r2:.3f}",
            'top_factors': [f"{f[0]} ({f[1]:.3f})" for f in sorted_importance[:5]],
            'training_data_points': len(df),
            'feature_count': len(available_features),
            'status': f"✅ Model trained successfully on {len(df)} data points"
        }
        
    except Exception as e:
        return {"error": f"AI training failed: {str(e)}"}

def generate_ai_predictions(df):
    """Generate enhanced predictions for next few hours"""
    try:
        if not os.path.exists('ai_models/aqi_predictor.pkl'):
            return {"error": "No trained AI model available"}
        
        model = joblib.load('ai_models/aqi_predictor.pkl')
        feature_cols = joblib.load('ai_models/feature_columns.pkl')
        
        # Prepare latest data with enhanced features
        df_enhanced = create_ai_features(df)
        latest_data = df_enhanced.iloc[-1:]
        
        # Ensure we have all required features
        missing_features = set(feature_cols) - set(latest_data.columns)
        for feature in missing_features:
            if feature in df_enhanced.columns:
                latest_data[feature] = df_enhanced[feature].iloc[-1] if len(df_enhanced) > 0 else 0
            else:
                latest_data[feature] = 0
        
        # Predict next hour
        next_aqi = model.predict(latest_data[feature_cols])[0]
        current_aqi = latest_data['field4'].iloc[0]
        
        # Enhanced trend analysis
        trend_direction = "improving" if next_aqi < current_aqi else "worsening" if next_aqi > current_aqi else "stable"
        change_amount = abs(next_aqi - current_aqi)
        
        # Better confidence calculation
        if change_amount > 20:
            confidence = "High"
        elif change_amount > 10:
            confidence = "Medium"
        elif change_amount > 5:
            confidence = "Moderate"
        else:
            confidence = "Low"
        
        # AQI category classification
        if next_aqi <= 50:
            aqi_category = "Good"
            health_impact = "Ideal air quality"
        elif next_aqi <= 100:
            aqi_category = "Moderate" 
            health_impact = "Acceptable for most"
        elif next_aqi <= 150:
            aqi_category = "Unhealthy for Sensitive Groups"
            health_impact = "Sensitive individuals should limit exposure"
        elif next_aqi <= 200:
            aqi_category = "Unhealthy"
            health_impact = "Everyone may experience health effects"
        elif next_aqi <= 300:
            aqi_category = "Very Unhealthy"
            health_impact = "Health alert: everyone may experience serious effects"
        else:
            aqi_category = "Hazardous"
            health_impact = "Health warnings of emergency conditions"
        
        return {
            'prediction': f"{next_aqi:.0f} AQI",
            'trend': trend_direction,
            'change': f"{change_amount:.1f} points",
            'confidence': confidence,
            'aqi_category': aqi_category,
            'health_impact': health_impact,
            'current_vs_predicted': f"{current_aqi:.0f} → {next_aqi:.0f} AQI",
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
    except Exception as e:
        return {"error": f"Prediction failed: {str(e)}"}

def generate_ai_recommendations(df, prediction_result):
    """Generate enhanced smart recommendations based on AI analysis"""
    recommendations = []
    
    current_aqi = df['field4'].iloc[-1]
    current_hour = df['timestamp'].iloc[-1].hour
    current_temp = df['field1'].iloc[-1]
    current_humidity = df['field2'].iloc[-1]
    
    # Enhanced AQI-based recommendations
    if current_aqi > 150:
        recommendations.append("🚨 **CRITICAL**: Close all windows and use air purifiers immediately")
        recommendations.append("🏠 **Indoor Safety**: Remain indoors and avoid outdoor activities")
        recommendations.append("😷 **Health Alert**: Wear N95 mask if going outside is necessary")
    elif current_aqi > 100:
        recommendations.append("⚠️ **CAUTION**: Limit window opening and use ventilation fans")
        recommendations.append("⏰ **Timing**: Schedule outdoor activities for cleaner hours")
        recommendations.append("💨 **Purification**: Consider using air purifiers in main rooms")
    elif current_aqi < 50:
        recommendations.append("🌬️ **EXCELLENT**: Perfect time for thorough ventilation")
        recommendations.append("🌿 **Ideal Conditions**: Open windows for fresh air circulation")
        recommendations.append("🚶 **Activity**: Great time for outdoor exercise and activities")
    else:
        recommendations.append("✅ **MODERATE**: Maintain normal ventilation patterns")
        recommendations.append("📊 **Monitoring**: Continue regular air quality checks")
    
    # Enhanced time-based recommendations
    if 7 <= current_hour <= 9:
        recommendations.append("🌅 **Morning Rush**: Pollution peaks during commute hours - avoid major roads")
    elif 17 <= current_hour <= 19:
        recommendations.append("🌇 **Evening Peak**: Industrial and traffic pollution highest now")
    elif 22 <= current_hour <= 6:
        recommendations.append("🌙 **Overnight**: Lower pollution levels - good for ventilation")
    
    # Weather-based recommendations
    if current_temp > 30:
        recommendations.append("🔥 **Hot Weather**: High temperatures can increase ozone formation")
    if current_humidity > 70:
        recommendations.append("💧 **High Humidity**: Mold and allergen risk increased")
    elif current_humidity < 30:
        recommendations.append("🏜️ **Low Humidity**: Consider humidifier for respiratory comfort")
    
    # Enhanced prediction-based recommendations
    if 'prediction' in prediction_result and 'error' not in prediction_result:
        if prediction_result['trend'] == 'improving':
            if prediction_result['confidence'] in ['High', 'Medium']:
                recommendations.append(f"📉 **AI FORECAST**: Air quality improving significantly in 1-2 hours")
                recommendations.append("🕐 **Planning**: Ideal time to schedule outdoor activities later")
        elif prediction_result['trend'] == 'worsening':
            if prediction_result['confidence'] in ['High', 'Medium']:
                recommendations.append(f"📈 **AI ALERT**: Conditions deteriorating soon")
                recommendations.append("⏳ **Action**: Complete outdoor tasks now before quality worsens")
    
    # Health recommendations with better granularity
    if current_aqi > 100:
        recommendations.append("👵 **Sensitive Groups**: Children, elderly, and asthma patients should stay indoors")
    if current_aqi > 150:
        recommendations.append("🏥 **Health Warning**: Everyone may experience irritation - limit exposure")
    
    # Long-term recommendations based on patterns
    if len(df) > 100:
        hourly_pattern = df.groupby(df['timestamp'].dt.hour)['field4'].mean()
        if hourly_pattern.idxmax() in [8, 9, 17, 18]:
            recommendations.append("📊 **Pattern Detected**: Pollution peaks during rush hours - adjust schedules accordingly")
    
    return recommendations if recommendations else [
        "✅ **AI Assessment**: Current conditions are optimal",
        "🌱 **Maintenance**: Continue current ventilation practices",
        "📊 **Monitoring**: Regular checks maintain good air quality"
    ]

# ==================== FLASK ROUTES ====================

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/generate-report')
def generate_report():
    try:
        # --- MODIFIED: Use dummy_air_quality.csv explicitly ---
        dummy_file = 'dummy_air_quality.csv'
        if os.path.exists(dummy_file):
            df = pd.read_csv(dummy_file)
        else:
            # If dummy file not found, fallback to sample data (or raise error)
            print(f"Warning: {dummy_file} not found. Generating sample data.")
            dates = pd.date_range(start='2024-06-01', end=datetime.now(), freq='H')
            np.random.seed(42)
            base_aqi = 120
            trend = np.sin(np.arange(len(dates)) * 0.1) * 30  # Daily pattern
            noise = np.random.normal(0, 15, len(dates))
            
            df = pd.DataFrame({
                'created_at': dates,
                'field1': np.random.normal(26.5, 3, len(dates)),  # Temperature
                'field2': np.random.normal(57.4, 10, len(dates)), # Humidity
                'field3': np.random.normal(120, 25, len(dates)),  # MQ6
                'field4': np.clip(base_aqi + trend + noise, 50, 300)  # AQI with realistic pattern
            })
        
        # Data processing
        df['timestamp'] = pd.to_datetime(df['created_at'], errors='coerce')
        df = df.dropna(subset=['timestamp']).sort_values('timestamp')
        
        if len(df) == 0:
            return jsonify({'error': 'No valid data available'})
        
        # Calculate scores
        df['aq_score'] = df.apply(
            lambda row: calculate_air_quality_score(
                row['field4'], row['field3'], row['field1'], row['field2']
            ), axis=1
        )
        
        # Generate analyses
        overall_score = df['aq_score'].mean()
        quality_label = "EXCELLENT" if overall_score >= 80 else "GOOD" if overall_score >= 60 else "FAIR" if overall_score >= 40 else "POOR"
        
        # Enhanced AI Integration
        ai_training = train_predictive_model(df)
        ai_prediction = generate_ai_predictions(df) if 'error' not in ai_training else {"error": "Need more data for predictions"}
        ai_recommendations = generate_ai_recommendations(df, ai_prediction)
        
        report = {
            'overall_score': round(overall_score, 1),
            'quality_label': quality_label,
            'period': datetime.now().strftime('%B %Y'),
            'data_summary': f"Analysis of {len(df)} readings over {df['timestamp'].dt.date.nunique()} days",
            'time_patterns': analyze_time_patterns(df),
            'quality_timeline': analyze_air_quality_timeline(df),
            'pollution_analysis': analyze_pollution_events(df),
            'detailed_insights': generate_detailed_insights(df),
            # Enhanced AI Data
            'ai_training': ai_training,
            'ai_prediction': ai_prediction,
            'ai_recommendations': ai_recommendations,
            'statistics': {
                'avg_temperature': f"{df['field1'].mean():.1f}°C",
                'avg_humidity': f"{df['field2'].mean():.1f}%",
                'avg_aqi': f"{df['field4'].mean():.0f}",
                'score_range': f"{df['aq_score'].min():.1f} - {df['aq_score'].max():.1f}",
                'aqi_range': f"{df['field4'].min():.0f} - {df['field4'].max():.0f}",
                'data_points': len(df),
                'analysis_period': f"{df['timestamp'].min().strftime('%Y-%m-%d')} to {df['timestamp'].max().strftime('%Y-%m-%d')}"
            }
        }
        
        return jsonify(report)
        
    except Exception as e:
        return jsonify({'error': f'Error generating report: {str(e)}'})

@app.route('/test-ai')
def test_ai():
    """Test endpoint to check AI model performance"""
    try:
        # --- MODIFIED: Use dummy_air_quality.csv explicitly ---
        dummy_file = 'dummy_air_quality.csv'
        if os.path.exists(dummy_file):
            df = pd.read_csv(dummy_file)
            df['timestamp'] = pd.to_datetime(df['created_at'], errors='coerce')
            df = df.dropna(subset=['timestamp']).sort_values('timestamp')
            df['aq_score'] = df.apply(
                lambda row: calculate_air_quality_score(
                    row['field4'], row['field3'], row['field1'], row['field2']
                ), axis=1
            )
            
            ai_result = train_predictive_model(df)
            return jsonify({
                'status': 'AI Test Completed',
                'result': ai_result,
                'data_points': len(df),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })
        else:
            return jsonify({'error': f'{dummy_file} not found for testing'})
            
    except Exception as e:
        return jsonify({'error': f'AI test failed: {str(e)}'})

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('ai_models', exist_ok=True)
    
    print("🚀 Starting Enhanced Air Quality AI Server...")
    print("📊 Features: Enhanced AI Predictions, Better Accuracy, Smart Recommendations")
    print("🌐 Server running at: http://localhost:5000")
    print("📈 AI Model: Random Forest with Enhanced Feature Engineering")
    print("📁 Using data from: dummy_air_quality.csv")
    
    app.run(debug=True, port=5000)