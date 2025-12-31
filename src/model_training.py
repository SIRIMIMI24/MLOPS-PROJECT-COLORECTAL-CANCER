import os
import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from src.logger import get_logger
from src.custom_exception import CustomException

import mlflow
import mlflow.sklearn

logger = get_logger(__name__)

class ModelTraining:
    def __init__(self, processed_data_path = "artifacts/processed"):
        self.processed_data_path = processed_data_path
        self.model_dir = "artifacts/model"
        os.makedirs(self.model_dir, exist_ok=True)

        logger.info("ModelTraining initialized....")
    
    def load_data(self):
        try:
            self.X_train = joblib.load(os.path.join(self.processed_data_path, 'X_train.pkl'))
            self.X_test = joblib.load(os.path.join(self.processed_data_path, 'X_test.pkl'))
            self.y_train = joblib.load(os.path.join(self.processed_data_path, 'y_train.pkl'))
            self.y_test = joblib.load(os.path.join(self.processed_data_path, 'y_test.pkl'))

            logger.info("data loaded successfully for model training...")

        except Exception as e:
            logger.error(f"Error while loading data {e}")
            raise CustomException("Failed to load processed data for model training")
    
    def train_model(self):
        try:
            self.model =  LGBMClassifier(objective='binary',
                                         n_estimators = 300,
                                         learning_rate = 0.01,
                                         max_depth = 4,
                                         min_child_samples = 5, 
                                         random_state=42,
                                         verbose=-1)
            self.model.fit(self.X_train, self.y_train)

            joblib.dump(self.model, os.path.join(self.model_dir, 'model.pkl'))

            logger.info("Model trained and saved successfully...")

        except Exception as e:
            logger.error(f"Error during model training: {e}")
            raise CustomException("Failed to train the model")

    def evaluate_model(self):
        try:
            y_pred = self.model.predict(self.X_test)
            y_proba = self.model.predict_proba(self.X_test)[:, 1] if len(np.unique(self.y_test)) == 2 else None

            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average="weighted")
            recall = recall_score(self.y_test, y_pred, average="weighted")
            f1 = f1_score(self.y_test, y_pred, average="weighted")
            roc_auc = roc_auc_score(self.y_test, y_proba) 

            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("roc_auc", roc_auc)

            logger.info(f"Model Evaluation Metrics: Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1-Score: {f1}, ROC-AUC: {roc_auc}")
            logger.info("Model evaluation completed successfully...")
        
        except Exception as e:
            logger.error(f"Error during model evaluation: {e}")
            raise CustomException("Failed to evaluate the model")
    
    def run(self):
        self.load_data()
        self.train_model()
        self.evaluate_model()
        logger.info("Model training pipeline completed successfully.")

if __name__ == "__main__":
    with mlflow.start_run():
        trainer = ModelTraining()
        trainer.run()
