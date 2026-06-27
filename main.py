import logging
from src.logger import *
from src.utils import save_object, load_object
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.feature_engineering import FeatureEngineering

logging.info("Application Started")
logging.info("Logger Working Successfully")


if __name__ == "__main__":

    ingestion = DataIngestion()

    raw_path = (ingestion.initiate_data_ingestion())
    
    print(raw_path)
    

    transformation = DataTransformation()
    
    processed_path = (transformation.initiate_data_transformation(raw_path))
    
    print(processed_path)


    feature = FeatureEngineering()

    feature_path = (feature.initiate_feature_engineering(processed_path))

    print(feature_path)


    trainer = ModelTrainer()

    mae = (trainer.initiate_model_training(feature_path))

    print(f"Final MAE: {mae}")