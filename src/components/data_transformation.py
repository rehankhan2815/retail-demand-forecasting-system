import os
import sys
from dataclasses import dataclass

import pandas as pd

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataTransformationConfig:

    transformed_data_path = os.path.join(
        "artifacts",
        "processed_data.csv"
    )

class DataTransformation:

    def __init__(self):
        self.transformation_config = (
            DataTransformationConfig()
        )

    def initiate_data_transformation(
        self,
        raw_data_path
    ):

        try:

            logging.info(
                "Reading raw dataset"
            )

            df = pd.read_csv(
                raw_data_path
            )

            logging.info(
                "Converting date column"
            )

            df["date"] = pd.to_datetime(
                df["date"]
            )

            logging.info(
                "Creating time features"
            )

            df["year"] = (
                df["date"].dt.year
            )

            df["month"] = (
                df["date"].dt.month
            )

            df["day"] = (
                df["date"].dt.day
            )

            df["dayofweek"] = (
                df["date"].dt.dayofweek
            )

            df["weekofyear"] = (
                df["date"]
                .dt.isocalendar()
                .week
                .astype(int)
            )

            os.makedirs(
                os.path.dirname(
                    self.transformation_config
                    .transformed_data_path
                ),
                exist_ok=True
            )

            df.to_csv(
                self.transformation_config
                .transformed_data_path,
                index=False
            )

            logging.info(
                "Processed data saved"
            )

            return (
                self.transformation_config
                .transformed_data_path
            )

        except Exception as e:
            raise CustomException(
                e,
                sys
            )