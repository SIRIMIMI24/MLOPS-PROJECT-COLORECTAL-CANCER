import kfp
from kfp import dsl

### Component Definitions ###
def data_processing_op():
    return dsl.ContainerOp(
        name='Data Processing',
        image='topmimi2411/my-mlops-app',
        command=['python', 'src/data_processing.py']
    )

def model_training_op():
    return dsl.ContainerOp(
        name='Model Training',
        image='topmimi2411/my-mlops-app',
        command=['python', 'src/model_training.py']
    )

### Pipeline Definition ###
@dsl.pipeline(
    name='MLOps Pipeline',
    description='MLOps pipeline ever kubeflow pipeline'
)

def mlops_pipeline():
    data_processing = data_processing_op()
    model_training = model_training_op().after(data_processing)

### Run Pipeline ###
if __name__ == '__main__':
    kfp.compiler.Compiler().compile(
        mlops_pipeline, 
        'mlops_pipeline.yaml')