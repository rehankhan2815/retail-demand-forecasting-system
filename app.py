from flask import Flask, request, render_template
from src.pipeline.predict_pipeline import PredictPipeline, CustomData
import pandas as pd
import os 
app = Flask(__name__)


@app.route("/")
def home():
    df = pd.read_csv("artifacts/feature_data.csv")

    stores = sorted(df["store"].unique())
    items = sorted(df["item"].unique())
    return render_template("home.html", stores=stores, items=items)


@app.route("/predict", methods=["POST"])
def predict():

    

    store = int(request.form.get("store"))
    item = int(request.form.get("item"))
    date = request.form.get("date")

    date = pd.to_datetime(date)

    year = date.year
    month = date.month
    day = date.day
    day_of_week = date.dayofweek
    week_of_year = int(date.isocalendar().week)
    quarter = date.quarter
    is_weekend = int(day_of_week >= 5)

    

    history = pd.read_csv("artifacts/feature_data.csv")
    history["date"] = pd.to_datetime(history["date"])

    history = history[(history["store"] == store) &(history["item"] == item)].sort_values("date")

    if history.empty:

        df = pd.read_csv("artifacts/feature_data.csv")
        stores = sorted(df["store"].unique())
        items = sorted(df["item"].unique())

        return render_template(
            "home.html",
            stores=stores,
            items=items,
            prediction_text="Invalid Store or Item combination."
        )
    if len(history) < 30:

        df = pd.read_csv("artifacts/feature_data.csv")
        stores = sorted(df["store"].unique())
        items = sorted(df["item"].unique())

        return render_template(
            "home.html",
            stores=stores,
            items=items,
            prediction_text="Not enough historical data for prediction."
    )

    lag_1 = history["sales"].iloc[-1]
    lag_7 = history["sales"].iloc[-7]
    lag_30 = history["sales"].iloc[-30]

    rolling_mean_7 = history["sales"].tail(7).mean()
    rolling_mean_30 = history["sales"].tail(30).mean()

    data = CustomData(
    store=store,
    item=item,
    year=year,
    month=month,
    day=day,
    day_of_week=day_of_week,
    week_of_year=week_of_year,
    quarter=quarter,
    is_weekend=is_weekend,
    lag_1=lag_1,
    lag_7=lag_7,
    lag_30=lag_30,
    rolling_mean_7=rolling_mean_7,
    rolling_mean_30=rolling_mean_30
    )

    pred_df = data.get_data_as_dataframe()

    pipeline = PredictPipeline()
    prediction = pipeline.predict(pred_df)

    df = pd.read_csv("artifacts/feature_data.csv")
    stores = sorted(df["store"].unique())
    items = sorted(df["item"].unique())

    return render_template(
        "home.html",
        stores=stores,
        items=items,
        prediction_text=f"Predicted Sales: {prediction[0]:.2f}"
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)