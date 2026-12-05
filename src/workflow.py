from prefect import flow, task
from data_generation import main as generate
from features import store_feature_sets
from train import run_training
@task(name='Generate-and-version-data')
def data_task(): generate()
@task(name='Engineer-and-store-features')
def feature_task(): store_feature_sets()
@task(name='Train-evaluate-register-models')
def train_task(): run_training()
@flow(name='Hostel-Food-Demand-MLOps')
def mlops_flow():
    data_task(); feature_task(); train_task()
if __name__=='__main__': mlops_flow()
