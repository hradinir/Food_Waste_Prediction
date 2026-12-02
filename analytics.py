"""Reusable data analytics functions."""
import pandas as pd

def load_dataset(path="dataset.csv"):
    data = pd.read_csv(path)
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    numeric = ["Food_Prepared_kg", "Food_Consumed_kg", "Customers", "Food_Wasted_kg"]
    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Date"] + numeric + ["Food_Item", "Day"]).copy()
    return data

def summary_metrics(data):
    prepared = float(data["Food_Prepared_kg"].sum())
    consumed = float(data["Food_Consumed_kg"].sum())
    wasted = float(data["Food_Wasted_kg"].sum())
    pct = (wasted / prepared * 100) if prepared else 0.0
    return {"prepared": prepared, "consumed": consumed, "wasted": wasted, "waste_pct": pct}

def daily_waste(data):
    return data.groupby("Date", as_index=False)["Food_Wasted_kg"].sum().sort_values("Date")

def item_waste(data):
    return data.groupby("Food_Item", as_index=False)["Food_Wasted_kg"].sum().sort_values("Food_Wasted_kg", ascending=False)
