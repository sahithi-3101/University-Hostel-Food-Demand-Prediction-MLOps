from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.features import engineer,FEATURES
ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/'models/production_model.joblib'
app=FastAPI(title='Hostel Food Demand Prediction API',version='1.0')
model=None
class MealInput(BaseModel):
    day_of_week:str
    meal_type:str
    total_students:int=Field(gt=0,le=5000)
    expected_attendance:int=Field(ge=0)
    is_exam_period:int=Field(ge=0,le=1)
    is_weekend:int=Field(ge=0,le=1)
    previous_meal_attendance:int=Field(ge=0)
    weather:str
    def valid_counts(self):
        if self.expected_attendance>self.total_students or self.previous_meal_attendance>self.total_students:
            raise ValueError('Attendance cannot exceed total students')
        if self.day_of_week not in ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']:
            raise ValueError('Invalid day_of_week')
        if self.meal_type not in ['Breakfast','Lunch','Dinner']: raise ValueError('Invalid meal_type')
        if self.weather not in ['Clear','Rainy','Cloudy']: raise ValueError('Invalid weather')
@app.on_event('startup')
def load_model():
    global model
    if MODEL_PATH.exists(): model=joblib.load(MODEL_PATH)
@app.get('/health')
def health(): return {'status':'ok','model_loaded':model is not None}
@app.post('/predict')
def predict(payload:MealInput):
    if model is None: raise HTTPException(503,'Model not trained. Run the workflow first.')
    try: payload.valid_counts()
    except ValueError as e: raise HTTPException(422,str(e))
    row=pd.DataFrame([payload.model_dump()]); x=engineer(row)[FEATURES]
    estimate=max(0,int(round(float(model.predict(x)[0]))))
    return {'estimated_meals_required':estimate,'unit':'meals','model':'production_model','is_exam_period':payload.is_exam_period}
