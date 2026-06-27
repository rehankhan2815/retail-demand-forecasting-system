import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

from sklearn.linear_model import LinearRegression


@dataclass
class ModelTrainerConfig:

    model_path = os.path.join(
        "artifacts",
        "model.pkl"
    )


class ModelTrainer:

    def __init__(self):
        self.model_config = (
            ModelTrainerConfig()
        )

    def initiate_model_training(
        self,
        feature_data_path
    ):

        try:

            df = pd.read_csv(
                feature_data_path
            )

            df["date"] = pd.to_datetime(
                df["date"]
            )

            logging.info(
                "Chronological split"
            )

            split_date = (
                df["date"]
                .max()
                - pd.Timedelta(days=90)
            )

            train_df = df[
                df["date"] < split_date
            ]

            test_df = df[
                df["date"] >= split_date
            ]

            feature_columns = [
                col
                for col in df.columns
                if col not in [
                    "date",
                    "sales"
                ]
            ]

            X_train = train_df[
                feature_columns
            ]

            y_train = train_df[
                "sales"
            ]

            X_test = test_df[
                feature_columns
            ]

            y_test = test_df[
                "sales"
            ]

            logging.info(
                "Training model"
            )

            
            model = LinearRegression()
            print("Training started")
            model.fit(
                X_train,
                y_train
            )
            print("Training finished")
            predictions = (
                model.predict(
                    X_test
                )
            )

            print("Prediction finished")
            mae = (
                mean_absolute_error(
                    y_test,
                    predictions
                )
            )

            print(
                f"MAE: {mae:.4f}"
            )

            save_object(
                self.model_config.model_path,
                model
            )
            print("Model saved")
            logging.info(
                "Model saved"
            )

            return mae

        except Exception as e:
            raise CustomException(
                e,
                sys
            )