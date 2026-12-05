from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
TARGET='meals_required'
NUM=['total_students','expected_attendance','is_exam_period','is_weekend','previous_meal_attendance','attendance_ratio','previous_attendance_ratio','exam_attendance_effect']
CAT=['day_of_week','meal_type','weather']
FEATURES=NUM+CAT

def engineer(df):
    x=df.copy()
    x['attendance_ratio']=x['expected_attendance']/x['total_students'].clip(lower=1)
    x['previous_attendance_ratio']=x['previous_meal_attendance']/x['total_students'].clip(lower=1)
    x['exam_attendance_effect']=x['is_exam_period']*x['attendance_ratio']
    return x

def store_feature_sets():
    (ROOT/'features').mkdir(exist_ok=True)
    for name in ['train_v1','train_v2','heldout_common']:
        df=pd.read_csv(ROOT/'data'/f'{name}.csv')
        out=engineer(df)
        out.to_csv(ROOT/'features'/f'{name}_features.csv',index=False)
    print('Feature files saved; same feature engineering function is reused at inference.')
if __name__=='__main__': store_feature_sets()
