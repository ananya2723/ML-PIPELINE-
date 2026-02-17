"""
FastAPI-based Machine Learning Pipeline API
Provides endpoints for model training, evaluation, and predictions
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime
import json

from ml_pipeline.data_processor import DataProcessor
from ml_pipeline.model_trainer import ModelTrainer
from ml_pipeline.model_evaluator import ModelEvaluator
from ml_pipeline.predictor import Predictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="ML Pipeline API",
    description="End-to-end Machine Learning Pipeline with REST endpoints",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== Pydantic Models ====================

class DataConfig(BaseModel):
    """Configuration for data processing"""
    file_path: str = Field(..., description="Path to the data file (CSV)")
    test_size: float = Field(0.2, ge=0.0, le=1.0, description="Test set ratio")
    random_state: int = Field(42, description="Random state for reproducibility")
    target_column: str = Field(..., description="Name of target column")
    categorical_features: Optional[List[str]] = Field(None, description="List of categorical feature names")
    numerical_features: Optional[List[str]] = Field(None, description="List of numerical feature names")


class TrainingConfig(BaseModel):
    """Configuration for model training"""
    algorithm: str = Field("random_forest", description="ML algorithm: 'random_forest', 'logistic_regression', 'gradient_boosting'")
    test_size: float = Field(0.2, ge=0.0, le=1.0, description="Test set ratio")
    random_state: int = Field(42, description="Random state")
    hyperparameters: Optional[Dict[str, Any]] = Field(None, description="Algorithm-specific hyperparameters")


class PredictionRequest(BaseModel):
    """Request body for predictions"""
    features: Dict[str, Any] = Field(..., description="Feature dictionary for single prediction")


class BatchPredictionRequest(BaseModel):
    """Request body for batch predictions"""
    features_list: List[Dict[str, Any]] = Field(..., description="List of feature dictionaries")


class PredictionResponse(BaseModel):
    """Response for predictions"""
    prediction: float
    confidence: Optional[float] = None
    timestamp: str


class BatchPredictionResponse(BaseModel):
    """Response for batch predictions"""
    predictions: List[float]
    timestamp: str


# ==================== Global Pipeline Objects ====================

data_processor = None
model_trainer = None
model_evaluator = None
predictor = None


# ==================== Utility Functions ====================

def get_pipeline_status():
    """Get the current status of the pipeline"""
    return {
        "data_processor_loaded": data_processor is not None,
        "model_trained": model_trainer is not None and model_trainer.model is not None,
        "predictor_ready": predictor is not None,
    }


# ==================== Health Check ====================

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "pipeline": get_pipeline_status()
    }


# ==================== Data Processing Endpoints ====================

@app.post("/data/load")
async def load_and_process_data(config: DataConfig):
    """
    Load and preprocess data
    
    Steps:
    1. Load CSV file
    2. Handle missing values
    3. Encode categorical features
    4. Normalize numerical features
    5. Split into train/test sets
    """
    global data_processor
    
    try:
        logger.info(f"Loading data from {config.file_path}")
        
        data_processor = DataProcessor(
            file_path=config.file_path,
            target_column=config.target_column,
            test_size=config.test_size,
            random_state=config.random_state
        )
        
        # Load and preprocess data
        data_processor.load_data()
        data_processor.handle_missing_values()
        data_processor.identify_features(
            categorical_features=config.categorical_features,
            numerical_features=config.numerical_features
        )
        data_processor.encode_categorical_features()
        data_processor.normalize_numerical_features()
        data_processor.split_data()
        
        stats = data_processor.get_data_stats()
        
        logger.info("Data processing completed successfully")
        return {
            "status": "success",
            "message": "Data loaded and preprocessed",
            "statistics": stats
        }
    
    except Exception as e:
        logger.error(f"Error processing data: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/data/stats")
async def get_data_statistics():
    """Get statistics about loaded data"""
    if data_processor is None:
        raise HTTPException(status_code=400, detail="No data loaded. Call /data/load first.")
    
    try:
        stats = data_processor.get_data_stats()
        return {
            "status": "success",
            "statistics": stats
        }
    except Exception as e:
        logger.error(f"Error retrieving statistics: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/data/features")
async def get_feature_info():
    """Get information about features"""
    if data_processor is None:
        raise HTTPException(status_code=400, detail="No data loaded. Call /data/load first.")
    
    try:
        info = data_processor.get_feature_info()
        return {
            "status": "success",
            "feature_info": info
        }
    except Exception as e:
        logger.error(f"Error retrieving feature info: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


# ==================== Model Training Endpoints ====================

@app.post("/model/train")
async def train_model(config: TrainingConfig, background_tasks: BackgroundTasks):
    """
    Train machine learning model
    
    Supported algorithms:
    - random_forest: Random Forest Classifier/Regressor
    - logistic_regression: Logistic Regression
    - gradient_boosting: Gradient Boosting
    """
    global model_trainer, model_evaluator
    
    if data_processor is None:
        raise HTTPException(status_code=400, detail="No data loaded. Call /data/load first.")
    
    try:
        logger.info(f"Starting model training with algorithm: {config.algorithm}")
        
        model_trainer = ModelTrainer(
            algorithm=config.algorithm,
            random_state=config.random_state,
            hyperparameters=config.hyperparameters or {}
        )
        
        # Train the model
        model_trainer.train(
            X_train=data_processor.X_train,
            y_train=data_processor.y_train
        )
        
        logger.info("Model training completed")
        
        return {
            "status": "success",
            "message": f"Model trained successfully with {config.algorithm}",
            "algorithm": config.algorithm,
            "training_timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Error training model: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/model/info")
async def get_model_info():
    """Get information about the trained model"""
    if model_trainer is None or model_trainer.model is None:
        raise HTTPException(status_code=400, detail="No model trained. Call /model/train first.")
    
    try:
        info = model_trainer.get_model_info()
        return {
            "status": "success",
            "model_info": info
        }
    except Exception as e:
        logger.error(f"Error retrieving model info: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


# ==================== Model Evaluation Endpoints ====================

@app.get("/model/evaluate")
async def evaluate_model():
    """
    Evaluate model performance on test set
    
    Returns:
    - Accuracy, Precision, Recall, F1-Score
    - Confusion Matrix
    - Classification Report
    """
    if model_trainer is None or model_trainer.model is None:
        raise HTTPException(status_code=400, detail="No model trained. Call /model/train first.")
    
    if data_processor is None:
        raise HTTPException(status_code=400, detail="No data loaded.")
    
    try:
        logger.info("Evaluating model performance")
        
        global model_evaluator
        model_evaluator = ModelEvaluator(model_trainer.model)
        
        metrics = model_evaluator.evaluate(
            X_test=data_processor.X_test,
            y_test=data_processor.y_test
        )
        
        logger.info("Model evaluation completed")
        
        return {
            "status": "success",
            "metrics": metrics,
            "evaluation_timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Error evaluating model: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/model/feature-importance")
async def get_feature_importance():
    """Get feature importance scores from the model"""
    if model_trainer is None or model_trainer.model is None:
        raise HTTPException(status_code=400, detail="No model trained. Call /model/train first.")
    
    try:
        importance = model_trainer.get_feature_importance(
            feature_names=data_processor.feature_names if data_processor else None
        )
        
        if importance is None:
            return {
                "status": "info",
                "message": "Feature importance not available for this model type"
            }
        
        return {
            "status": "success",
            "feature_importance": importance
        }
    
    except Exception as e:
        logger.error(f"Error retrieving feature importance: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


# ==================== Prediction Endpoints ====================

@app.post("/predict/single", response_model=PredictionResponse)
async def predict_single(request: PredictionRequest):
    """
    Make a single prediction
    
    Input: Dictionary of feature names and values
    Output: Prediction with confidence score
    """
    global predictor
    
    if model_trainer is None or model_trainer.model is None:
        raise HTTPException(status_code=400, detail="No model trained. Call /model/train first.")
    
    try:
        if predictor is None:
            predictor = Predictor(
                model=model_trainer.model,
                data_processor=data_processor
            )
        
        logger.info(f"Making single prediction with features: {list(request.features.keys())}")
        
        prediction, confidence = predictor.predict_single(request.features)
        
        return PredictionResponse(
            prediction=float(prediction),
            confidence=float(confidence) if confidence is not None else None,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        logger.error(f"Error making prediction: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Make batch predictions
    
    Input: List of feature dictionaries
    Output: List of predictions
    """
    global predictor
    
    if model_trainer is None or model_trainer.model is None:
        raise HTTPException(status_code=400, detail="No model trained. Call /model/train first.")
    
    try:
        if predictor is None:
            predictor = Predictor(
                model=model_trainer.model,
                data_processor=data_processor
            )
        
        logger.info(f"Making batch predictions for {len(request.features_list)} samples")
        
        predictions = predictor.predict_batch(request.features_list)
        
        return BatchPredictionResponse(
            predictions=[float(p) for p in predictions],
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        logger.error(f"Error making batch predictions: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


# ==================== Model Persistence ====================

@app.post("/model/save")
async def save_model(model_path: str = "trained_model"):
    """Save the trained model to disk"""
    if model_trainer is None or model_trainer.model is None:
        raise HTTPException(status_code=400, detail="No model trained. Call /model/train first.")
    
    try:
        logger.info(f"Saving model to {model_path}")
        model_trainer.save_model(model_path)
        
        return {
            "status": "success",
            "message": f"Model saved to {model_path}",
            "path": model_path
        }
    
    except Exception as e:
        logger.error(f"Error saving model: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/model/load")
async def load_model(model_path: str):
    """Load a trained model from disk"""
    global model_trainer
    
    try:
        logger.info(f"Loading model from {model_path}")
        model_trainer = ModelTrainer()
        model_trainer.load_model(model_path)
        
        return {
            "status": "success",
            "message": f"Model loaded from {model_path}",
            "path": model_path
        }
    
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


# ==================== Pipeline Status ====================

@app.get("/pipeline/status")
async def get_pipeline_status_endpoint():
    """Get the current status of the entire pipeline"""
    return {
        "status": "success",
        "pipeline_status": get_pipeline_status(),
        "timestamp": datetime.now().isoformat()
    }


@app.get("/")
async def root():
    """API documentation and available endpoints"""
    return {
        "message": "ML Pipeline API v1.0.0",
        "documentation": "/docs",
        "endpoints": {
            "health": "GET /health",
            "data": {
                "load": "POST /data/load",
                "stats": "GET /data/stats",
                "features": "GET /data/features"
            },
            "model": {
                "train": "POST /model/train",
                "info": "GET /model/info",
                "evaluate": "GET /model/evaluate",
                "feature_importance": "GET /model/feature-importance",
                "save": "POST /model/save",
                "load": "POST /model/load"
            },
            "predictions": {
                "single": "POST /predict/single",
                "batch": "POST /predict/batch"
            },
            "pipeline": "GET /pipeline/status"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)