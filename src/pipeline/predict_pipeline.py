import pandas as pd
import os
import sys

from src.utils import load_object
from src.exception import CustomException


class PredictPipeline:

    def __init__(self):
        pass

    def predict(self, features):
        try:
            model_path = os.path.join("artifacts", "model.pkl")
            model = load_object(model_path)

            predictions = model.predict(features)

            return predictions

        except Exception as e:
            raise CustomException(e, sys)
        
class CustomData:

    def __init__(
        self,
        store,
        item,
        lag_1,
        lag_7,
        lag_30,
        rolling_mean_7,
        rolling_mean_30,
        year,
        month,
        day,
        day_of_week,
        week_of_year,
        quarter,
        is_weekend
    ):
        self.store = store
        self.item = item
        self.lag_1 = lag_1
        self.lag_7 = lag_7
        self.lag_30 = lag_30
        self.rolling_mean_7 = rolling_mean_7
        self.rolling_mean_30 = rolling_mean_30
        self.year = year
        self.month = month
        self.day = day
        self.day_of_week = day_of_week
        self.week_of_year = week_of_year
        self.quarter = quarter
        self.is_weekend = is_weekend

    def get_data_as_dataframe(self):
        return pd.DataFrame([{
            "store": self.store,
            "item": self.item,
            "year": self.year,
            "month": self.month,
            "day": self.day,
            "day_of_week": self.day_of_week,
            "week_of_year": self.week_of_year,
            "quarter": self.quarter,
            "is_weekend": self.is_weekend,
            "lag_1": self.lag_1,
            "lag_7": self.lag_7,
            "lag_30": self.lag_30,
            "rolling_mean_7": self.rolling_mean_7,
            "rolling_mean_30": self.rolling_mean_30
        }])