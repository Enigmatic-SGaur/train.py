import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

def convert_sqft_to_num(x):
    """Converts text ranges like '1100 - 1200' to a clean average number."""
    if isinstance(x, str):
        tokens = x.split('-')
        if len(tokens) == 2:
            return (float(tokens[0]) + float(tokens[1])) / 2
        try:
            return float(x)
        except ValueError:
            return None
    return float(x)

def clean_and_prepare_data(data_path):
    print("Fetching and reading dataset...")
    df = pd.read_csv(data_path)

    # 1. Cleaning & Formats
    df['total_sqft'] = df['total_sqft'].apply(convert_sqft_to_num)
    df['total_sqft'] = df['total_sqft'].fillna(df['total_sqft'].median())

    # Handle missing values in bedrooms (size column), bathrooms, and balconies
    df['bath'] = df['bath'].fillna(df['size'].apply(lambda x: int(x.split()[0]) if isinstance(x, str) else 2))
    df['balcony'] = df['balcony'].fillna(0)
    df['location'] = df['location'].fillna('Other').apply(lambda x: x.strip())

    # 2. Outlier Removal (Price per sqft logic)
    df['price_per_sqft'] = (df['price'] * 100000) / df['total_sqft']

    # Keep only locations that have at least 10 data points to prevent dummy explosion
    location_stats = df.groupby('location')['location'].agg('count').sort_values(ascending=False)
    locations_less_than_10 = location_stats[location_stats <= 10]
    df.location = df.location.apply(lambda x: 'other' if x in locations_less_than_10 else x)

    def remove_pps_outliers(dataframe):
        df_out = pd.DataFrame()
        for key, subdf in dataframe.groupby('location'):
            m = np.mean(subdf.price_per_sqft)
            st = np.std(subdf.price_per_sqft)
            reduced_df = subdf[(subdf.price_per_sqft > (m - st)) & (subdf.price_per_sqft <= (m + st))]
            df_out = pd.concat([df_out, reduced_df], ignore_index=True)
        return df_out

    df_cleaned = remove_pps_outliers(df)

    # 3. Structural Encoding
    dummies = pd.get_dummies(df_cleaned.location, drop_first=True)
    X = pd.concat([df_cleaned[['total_sqft', 'bath', 'balcony']], dummies], axis='columns')
    y = df_cleaned['price']

    # Convert all dummy boolean types to 1 and 0 values explicitly
    X = X.astype(float)

    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_model():
    X_train, X_test, y_train, y_test = clean_and_prepare_data('/content/archive (25).zip')

    print("Training Gradient Boosting Regressor model...")
    model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate performance
    predictions = model.predict(X_test)
    print(f"\n--- Model Evaluation ---")
    print(f"Model R² Accuracy Score: {r2_score(y_test, predictions):.4f}")
    print(f"Mean Absolute Error: ₹{mean_absolute_error(y_test, predictions):.2f} Lakhs")

    # Save the artifacts required for real-time production inference
    joblib.dump(model, 'real_estate_model.pkl')
    joblib.dump(X_train.columns.tolist(), 'model_features.pkl')
    print("\nModel assets saved successfully as local artifacts.")

if __name__ == "__main__":
    train_model()
