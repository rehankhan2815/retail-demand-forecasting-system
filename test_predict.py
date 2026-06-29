from src.pipeline.predict_pipeline import PredictPipeline, CustomData


def main():

    data = CustomData(
        store=1,
        item=1,
        year=2024,
        month=6,
        day=28,
        day_of_week=5,
        week_of_year=26,
        quarter=2,
        is_weekend=1,
        lag_1=20,
        lag_7=18,
        lag_30=15,
        rolling_mean_7=19.2,
        rolling_mean_30=17.5,
        
    )

    df = data.get_data_as_dataframe()

    pipeline = PredictPipeline()

    print(df.columns.tolist())
    prediction = pipeline.predict(df)

    print("Prediction:", prediction)


if __name__ == "__main__":
    main()