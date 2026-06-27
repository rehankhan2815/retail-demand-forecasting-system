import os
import sys
from dataclasses import dataclass

import pandas as pd

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:

    raw_data_path: str = os.path.join(
        "artifacts",
        "raw.csv"
    )

class DataIngestion:

    def __init__(self):

        self.ingestion_config = (
            DataIngestionConfig()
        )

    def initiate_data_ingestion(self):

        logging.info(
            "Entered the data ingestion method"
        )

        try:
            data_path = os.path.join(
                "notebooks",
                "data",
                "train.csv"
            )

            df = pd.read_csv(data_path)

            logging.info(
                "Dataset loaded successfully"
            )

            os.makedirs(
                os.path.dirname(
                    self.ingestion_config.raw_data_path
                ),
                exist_ok=True
            )

            df.to_csv(
                self.ingestion_config.raw_data_path,
                index=False,
                header=True
            )

            logging.info(
                "Raw data saved successfully"
            )

            return (
                self.ingestion_config.raw_data_path
            )

        except Exception as e:
            raise CustomException(e, sys)