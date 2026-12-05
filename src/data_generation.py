from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
RNG=np.random.default_rng(42)
MEALS=['Breakfast','Lunch','Dinner']
DAYS=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
WEATHER=['Clear','Rainy','Cloudy']

def make_records(n, exam, start_id=0):
    rows=[]
    for i in range(n):
        day=RNG.choice(DAYS); meal=RNG.choice(MEALS); total=int(RNG.integers(1400,1501))
        weekend=int(day in ['Saturday','Sunday']); attendance=float(RNG.uniform(.68,.94))
        if weekend: attendance-=.07
        if exam:
            # Exam-period attendance varies by meal; breakfast/lunch rise, dinner slightly falls.
            attendance += {'Breakfast':.04,'Lunch':.07,'Dinner':-.04}[meal]
        attendance=float(np.clip(attendance, .45,.98))
        expected=int(total*attendance)
        prev=int(np.clip(expected+RNG.normal(0,45),0,total))
        weather=RNG.choice(WEATHER,p=[.65,.15,.20])
        weather_effect=-22 if weather=='Rainy' else 0
        meal_effect={'Breakfast':-25,'Lunch':35,'Dinner':10}[meal]
        exam_effect=({'Breakfast':18,'Lunch':35,'Dinner':-25}[meal] if exam else 0)
        noise=RNG.normal(0,28)
        target=int(np.clip(expected+0.18*(prev-expected)+meal_effect+exam_effect+weather_effect+noise,0,total))
        rows.append({'record_id':f"{'E' if exam else 'R'}{start_id+i:04d}",'day_of_week':day,'meal_type':meal,
          'total_students':total,'expected_attendance':expected,'is_exam_period':int(exam),'is_weekend':weekend,
          'previous_meal_attendance':prev,'weather':weather,'meals_required':target})
    return pd.DataFrame(rows)

def main():
    (ROOT/'data').mkdir(exist_ok=True)
    regular=make_records(250,False,0); exam=make_records(100,True,250)
    # Common held-out sample is reserved before either model is fitted.
    test_regular=regular.sample(20,random_state=17); test_exam=exam.sample(20,random_state=23)
    test=pd.concat([test_regular,test_exam],ignore_index=True)
    train_regular=regular.drop(test_regular.index).reset_index(drop=True)
    train_exam=exam.drop(test_exam.index).reset_index(drop=True)
    v1=regular.copy(); v2=pd.concat([regular,exam],ignore_index=True)
    train_v1=train_regular.copy(); train_v2=pd.concat([train_regular,train_exam],ignore_index=True)
    for name,df in [('dataset_v1.csv',v1),('dataset_v2.csv',v2),('train_v1.csv',train_v1),('train_v2.csv',train_v2),('heldout_common.csv',test)]:
        df.to_csv(ROOT/'data'/name,index=False)
    pd.DataFrame([{'version':'V1','records':250,'conditions':'Regular academic operations','change':'Initial synthetic regular-day dataset'},
      {'version':'V2','records':350,'conditions':'250 regular + 100 examination','change':'Added 100 exam-period records with meal-specific attendance shifts'}]).to_csv(ROOT/'data/version_log.csv',index=False)
    print('Created V1=250, V2=350, training V1=',len(train_v1),'training V2=',len(train_v2),'heldout=',len(test))
if __name__=='__main__': main()
