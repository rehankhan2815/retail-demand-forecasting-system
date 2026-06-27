import os
import sys
from dataclasses import dataclass

import pandas as pd

from src.exception import CustomException
from src.logger import logging

@dataclass
class FeatureEngineeringConfig:

    feature_data_path = os.path.join(
        "artifacts",
        "feature_data.csv"
    )

class FeatureEngineering:

    def __init__(self):
        self.feature_config = (
            FeatureEngineeringConfig()
        )

    def initiate_feature_engineering(
        self,
        processed_data_path
    ):

        try:

            logging.info(
                "Reading processed dataset"
            )

            df = pd.read_csv(
                processed_data_path
            )

            df["date"] = pd.to_datetime(
                df["date"]
            )

            df = df.sort_values(
                ["store", "item", "date"]
            )

            logging.info(
                "Creating lag features"
            )

            df["lag_1"] = (
                df.groupby(
                    ["store", "item"]
                )["sales"]
                .shift(1)
            )

            df["lag_7"] = (
                df.groupby(
                    ["store", "item"]
                )["sales"]
                .shift(7)
            )

            df["lag_30"] = (
                df.groupby(
                    ["store", "item"]
                )["sales"]
                .shift(30)
            )

            logging.info(
                "Creating rolling means"
            )

            df["rolling_mean_7"] = (
                df.groupby(
                    ["store", "item"]
                )["sales"]
                .transform(
                    lambda x:
                    x.shift(1)
                    .rolling(7)
                    .mean()
                )
            )

            df["rolling_mean_30"] = (
                df.groupby(
                    ["store", "item"]
                )["sales"]
                .transform(
                    lambda x:
                    x.shift(1)
                    .rolling(30)
                    .mean()
                )
            )

            df.dropna(
                inplace=True
            )

            df.to_csv(
                self.feature_config
                .feature_data_path,
                index=False
            )

            logging.info(
                "Feature dataset saved"
            )

            return (
                self.feature_config
                .feature_data_path
            )

        except Exception as e:
            raise CustomException(
                e,
                sys
            )