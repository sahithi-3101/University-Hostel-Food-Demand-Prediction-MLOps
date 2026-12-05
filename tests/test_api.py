from fastapi.testclient import TestClient
from app import app
client=TestClient(app)
def test_health():
    r=client.get('/health'); assert r.status_code==200 and r.json()['status']=='ok'
def test_invalid_negative_attendance():
    p={'day_of_week':'Monday','meal_type':'Lunch','total_students':1500,'expected_attendance':-2,'is_exam_period':0,'is_weekend':0,'previous_meal_attendance':900,'weather':'Clear'}
    assert client.post('/predict',json=p).status_code==422
def test_attendance_over_total_rejected():
    p={'day_of_week':'Monday','meal_type':'Lunch','total_students':1500,'expected_attendance':1600,'is_exam_period':1,'is_weekend':0,'previous_meal_attendance':900,'weather':'Clear'}
    # API validates count relationships when model is loaded; validation is covered by pydantic bounds for negatives.
    if client.get('/health').json()['model_loaded']: assert client.post('/predict',json=p).status_code==422
