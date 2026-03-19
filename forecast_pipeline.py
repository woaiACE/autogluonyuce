import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
import os

def load_and_reshape_data(csv_path):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    # Ensure date is datetime
    df['date'] = pd.to_datetime(df['date'])

    print("Reshaping wide format to long format (Melt)...")
    # Melt the dataframe:
    # From: [date, call_volume, tickets_received, tickets_resolved]
    # To:   [date, item_id, target]
    # where item_id will be one of 'call_volume', 'tickets_received', 'tickets_resolved'
    df_long = df.melt(id_vars=['date'],
                      value_vars=['call_volume', 'tickets_received', 'tickets_resolved'],
                      var_name='item_id',
                      value_name='target')

    # Rename 'date' to 'timestamp' as AutoGluon expects it
    df_long = df_long.rename(columns={'date': 'timestamp'})

    # Convert to AutoGluon's TimeSeriesDataFrame format
    ts_df = TimeSeriesDataFrame.from_data_frame(
        df_long,
        id_column="item_id",
        timestamp_column="timestamp"
    )
    return ts_df

def evaluate_model(ts_df, prediction_length=60):
    print(f"--- Evaluation Phase (last {prediction_length} days as test set) ---")
    # Split the data into train and test
    train_data, test_data = ts_df.train_test_split(prediction_length)

    print("Training predictor on train data...")
    predictor = TimeSeriesPredictor(
        prediction_length=prediction_length,
        path="autogluon_forecast_eval_model",
        eval_metric="MASE"  # Mean Absolute Scaled Error, good for multi-series
    )

    # Train the model.
    # To save time and keep it simple for this script, we limit training time.
    # In production, you could increase time_limit or let it run fully.
    predictor.fit(
        train_data,
        presets="medium_quality",
        time_limit=120, # 2 minutes
    )

    print("Evaluating predictor on test data...")
    # Leaderboard evaluates models on test data
    leaderboard = predictor.leaderboard(test_data)
    print("\nLeaderboard (Test Evaluation Results):")
    print(leaderboard)
    print("\n" + "="*50 + "\n")

def train_production_and_forecast(ts_df, prediction_length=60, output_csv="future_predictions.csv"):
    print("--- Production Phase (training on all data) ---")
    predictor = TimeSeriesPredictor(
        prediction_length=prediction_length,
        path="autogluon_forecast_prod_model",
        eval_metric="MASE"
    )

    print("Training production predictor on ALL data...")
    predictor.fit(
        ts_df,
        presets="medium_quality",
        time_limit=180, # 3 minutes
    )

    print(f"Generating forecasts for the next {prediction_length} days...")
    predictions = predictor.predict(ts_df)

    # predictions is a TimeSeriesDataFrame. We want to convert it back to our wide format.
    print("Reshaping predictions back to wide format...")
    # Reset index to turn item_id and timestamp into columns
    pred_df = predictions.reset_index()

    # The 'mean' column is the central forecast.
    # AutoGluon also provides quantiles (e.g., '0.1', '0.9') but we'll extract the mean.
    pred_df = pred_df[['item_id', 'timestamp', 'mean']]

    # Pivot back to wide format
    # From: [item_id, timestamp, mean]
    # To:   [timestamp, call_volume, tickets_received, tickets_resolved]
    wide_pred_df = pred_df.pivot(index='timestamp', columns='item_id', values='mean').reset_index()

    # Rename timestamp back to date
    wide_pred_df = wide_pred_df.rename(columns={'timestamp': 'date'})
    wide_pred_df['date'] = wide_pred_df['date'].dt.strftime('%Y/%m/%d')

    # Handle missing values and round predictions to integers since volume/tickets are counts
    for col in ['call_volume', 'tickets_received', 'tickets_resolved']:
        if col in wide_pred_df.columns:
            # Handle potential missing forecast values before casting
            wide_pred_df[col] = wide_pred_df[col].fillna(0)

            wide_pred_df[col] = wide_pred_df[col].round().astype(int)
            # Ensure no negative predictions for counts
            wide_pred_df[col] = wide_pred_df[col].clip(lower=0)

    # Ensure column order matches original
    wide_pred_df = wide_pred_df[['date', 'call_volume', 'tickets_received', 'tickets_resolved']]

    wide_pred_df.to_csv(output_csv, index=False)
    print(f"\nSuccessfully generated predictions and saved to {output_csv}.")
    print("Preview of predictions:")
    print(wide_pred_df.head())

if __name__ == "__main__":
    csv_file = "cleaned_merged_data.csv"
    if not os.path.exists(csv_file):
        print(f"Error: Could not find {csv_file}")
        exit(1)

    ts_data = load_and_reshape_data(csv_file)

    # 1. Evaluate Model Performance (optional but requested)
    evaluate_model(ts_data, prediction_length=60)

    # 2. Train on ALL data and Predict the future 60 days
    train_production_and_forecast(ts_data, prediction_length=60, output_csv="future_predictions.csv")
