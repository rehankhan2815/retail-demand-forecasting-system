import os
import sys
import pickle

from src.exception import CustomException
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score




def save_object(file_path, obj):

    try:
        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)
    


def load_object(file_path):

    try:

        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys)
    

def evaluate_models(X_train, y_train, X_test, y_test, models, param):
    
    trained_models = {}

    report = {}

    for i in range(len(models)):

        model = list(models.values())[i]
        para = param[list(models.keys())[i]]
        '''if len(para) != 0:
            gs = GridSearchCV(model,para,cv=2,n_jobs=-1,verbose=1)
            
            gs.fit(X_train, y_train)

            model.set_params(**gs.best_params_)''' 

        model.fit(X_train,y_train)

        trained_models[list(models.keys())[i]] = model

        y_train_pred = model.predict(X_train)

        y_test_pred = model.predict(X_test)

        test_model_score = r2_score(y_test,y_test_pred)

        report[list(models.keys())[i]] = test_model_score

    return report, trained_models