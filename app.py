import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import gradio as gr

# Load trained model
rf_model = joblib.load("random_forest_model.pkl")

# Define feature columns
feature_cols = [
    'distance-to-solar-noon',
    'temperature',
    'wind-direction',
    'wind-speed',
    'sky-cover',
    'visibility',
    'humidity',
    'average-wind-speed-(period)',
    'average-pressure-(period)'
]

# Clean data: fill nulls and cap outliers
def clean_data(df):
    df_clean = df.copy()
    for col in feature_cols:
        df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        ll = Q1 - 1.5 * IQR
        uu = Q3 + 1.5 * IQR
        df_clean[col] = np.clip(df_clean[col], ll, uu)
    return df_clean

# Bulk prediction
def process_uploaded_file(file):
    df = pd.read_csv(file.name)
    df_test = df[df['power-generated'] == 0].copy()
    df_test_cleaned = clean_data(df_test)
    predictions = rf_model.predict(df_test_cleaned[feature_cols])
    df_test_cleaned['Predicted Power Generated'] = predictions

    fig = plt.figure(figsize=(6, 4))
    plt.hist(predictions, bins=20, color='green', edgecolor='black')
    plt.title("🔋 Distribution of Predicted Power Generated (Test Set)")

    return df_test_cleaned.head(100), fig, f"✅ Showing {len(df_test_cleaned)} predicted rows"

# Manual prediction
def manual_predict(distance, temp, wind_dir, wind_speed, sky, vis, humidity, avg_wind, avg_pressure):
    input_data = np.array([[distance, temp, wind_dir, wind_speed, sky, vis, humidity, avg_wind, avg_pressure]])
    prediction = rf_model.predict(input_data)[0]
    return f"🔆 Predicted Solar Power Output: **{round(prediction, 2)} Watts**"

# Gradio App
with gr.Blocks(css="body {background-image: url('https://images.unsplash.com/photo-1584270354949-1b7d5f6f1f3d'); background-size: cover;}") as app:
    gr.Markdown("## ☀️ Solar Power Prediction Dashboard")
    gr.Markdown("Upload your dataset or manually input values to forecast solar power.")

    with gr.Tab("📁 Upload & Predict Missing Power"):
        file_input = gr.File(label="Upload CSV Dataset")
        predict_btn = gr.Button("🔍 Predict Missing Power")
        table_output = gr.Dataframe()
        chart_output = gr.Plot()
        row_count = gr.Markdown()

        predict_btn.click(process_uploaded_file, inputs=file_input, outputs=[table_output, chart_output, row_count])

    with gr.Tab("🧮 Manual Prediction"):
        gr.Markdown("Enter realistic values using sliders below. No upload needed.")

        # Precision-tuned manual input sliders
        distance = gr.Slider(0.0, 1.0, value=0.5, label="Distance to Solar Noon (normalized)")
        temp = gr.Slider(60, 85, value=72, label="Temperature (°F)")
        wind_dir = gr.Slider(0, 360, value=180, label="Wind Direction (°)")
        wind_speed = gr.Slider(0, 30, value=10, label="Wind Speed (km/h)")
        sky = gr.Slider(0, 100, value=10, label="Sky Cover (%)")
        vis = gr.Slider(0, 20, value=10, label="Visibility (km)")
        humidity = gr.Slider(0, 100, value=50, label="Humidity (%)")
        avg_wind = gr.Slider(0, 30, value=10, label="Avg Wind Speed (Period)")
        avg_pressure = gr.Slider(29.5, 30.5, value=29.9, label="Avg Pressure (inHg)")

        predict_manual_btn = gr.Button("🌞 Predict Solar Power", variant="primary")
        manual_output = gr.Markdown()

        predict_manual_btn.click(
            manual_predict,
            inputs=[distance, temp, wind_dir, wind_speed, sky, vis, humidity, avg_wind, avg_pressure],
            outputs=manual_output
        )

app.launch()