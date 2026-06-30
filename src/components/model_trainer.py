import os
import sys
from dataclasses import dataclass
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

#below are function from the projects
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object
from src.evaluation import evaluate_model
from src.utils import evaluate_models



@dataclass
class ModelTrainerConfig:

    model_path = os.path.join("artifacts", "model.pkl")


class ModelTrainer:

    def __init__(self):
        self.model_config = ModelTrainerConfig()
        

    def initiate_model_training(self, feature_data_path):

        try:

            df = pd.read_csv(feature_data_path)
            df["date"] = pd.to_datetime(df["date"])
            

            

            logging.info("Chronological split")

            split_date = df["date"].max()- pd.Timedelta(days=90)

            train_df = df[df["date"] < split_date]

            test_df = df[df["date"] >= split_date]

            feature_columns = X_train.columns.tolist()

            X_train = train_df[feature_columns]

            y_train = train_df["sales"]

            X_test = test_df[feature_columns]

            y_test = test_df["sales"]

            print(X_train.columns.tolist())

            logging.info("Training model")

            
            models = {
                "Linear Regression": LinearRegression(),
                "Decision Tree": DecisionTreeRegressor(random_state=42),
                "Random Forest": RandomForestRegressor(random_state=42)
            }

            
            params = {
                "Linear Regression": {},
                "Decision Tree": {},
                "Random Forest": {}
            }

            model_report, trained_models = evaluate_models(X_train,y_train,X_test,y_test,models,params)

            best_model_score = max(model_report.values())

            best_model_name = list(model_report.keys())[list(model_report.values()).index(best_model_score)]

            best_model= trained_models[best_model_name]

            save_object(self.model_config.model_path, best_model)
            print("Model saved")
            logging.info("Model saved")

            return model_report, trained_models

        except Exception as e:
            raise CustomException(e,sys)