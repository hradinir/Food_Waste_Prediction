"""Machine-learning utilities for food waste prediction."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

FEATURES = ["Food_Item", "Food_Prepared_kg", "Food_Consumed_kg", "Customers", "Day"]
TARGET = "Food_Wasted_kg"

def train_model(data: pd.DataFrame):
    """Train a Random Forest model and return model, MAE, and test data."""
    required = FEATURES + [TARGET]
    clean = data[required].dropna().copy()
    X, y = clean[FEATURES], clean[TARGET]
    categorical = ["Food_Item", "Day"]
    numeric = ["Food_Prepared_kg", "Food_Consumed_kg", "Customers"]
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", "passthrough", numeric),
    ])
    model = Pipeline([
        ("preprocessor", prep),
        ("regressor", RandomForestRegressor(n_estimators=150, random_state=42)),
    ])
    if len(clean) < 5:
        model.fit(X, y)
        return model, None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    mae = mean_absolute_error(y_test, model.predict(X_test))
    # Refit on all available data for use in the interactive prediction form.
    model.fit(X, y)
    return model, mae

def predict_waste(model, food_item, prepared_kg, consumed_kg, customers, day):
    """Predict waste in kg for one scenario."""
    sample = pd.DataFrame([{
        "Food_Item": food_item,
        "Food_Prepared_kg": float(prepared_kg),
        "Food_Consumed_kg": float(consumed_kg),
        "Customers": int(customers),
        "Day": day,
    }])
    return max(0.0, float(model.predict(sample)[0]))
