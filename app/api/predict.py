from fastapi import APIRouter
from app.services.model_service import predict_sentiment
from app.schemas.predict_schema import PredictRequest

router = APIRouter()

@router.post("/predict")
def predict(request: PredictRequest):
    return {"sentiment": predict_sentiment(request.text)}