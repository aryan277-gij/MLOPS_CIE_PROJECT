from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import os

app = FastAPI()

base_dir = os.path.dirname(os.path.dirname(__file__))
model_path = os.path.join(base_dir, "models", "best_model.pkl")
model = joblib.load(model_path)

class InputData(BaseModel):
    constituency_population: int = Field(..., ge=50000, le=500000)
    candidates_count: int = Field(..., ge=3, le=15)
    literacy_rate: float = Field(..., ge=50, le=95)
    is_urban: int = Field(..., ge=0, le=1)

@app.get("/heartbeat")
def health():
    return {"status": "healthy", "model_loaded": True}

@app.post("/score")
def predict(data: InputData):
    input_data = [[
        data.constituency_population,
        data.candidates_count,
        data.literacy_rate,
        data.is_urban
    ]]
    pred = model.predict(input_data)[0]
    return {"prediction": float(pred)}