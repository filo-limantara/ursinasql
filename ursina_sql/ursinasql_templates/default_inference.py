import lightning as L
import torch
import torch.nn as nn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import ursina_torch as pp
import ursina_torch.ssa as ps

def execute_script(param_dict):

    # ---------------------------------------------------------
    # 1. Load Data
    # ---------------------------------------------------------
    # Skipped, will be given as local / global context

    # ---------------------------------------------------------
    # 2. Symbolic Graph Definition
    # ---------------------------------------------------------
    print("Defining Symbolic Graph...")
    ctx = ps.CTX(name="{{model_name}}")

    {{ursina_torch_code}}

    # ---------------------------------------------------------
    # 3. Compile
    # ---------------------------------------------------------
    print("Compiling Model...")
    # EXPOSE GENERATED CODE
    # We generate the source explicitly to show it
    src = ps.pytorch_codegen(
        out, 
        input_map = {{input_map}}, 
        classtype = 'regession', 
        class_name="{{model_name}}"
    )
    print("\n--- GENERATED PYTORCH CODE ---\n")
    print(src)
    print("\n------------------------------\n")

    # input_map maps the DataFrame ID ('X') to the 
    # generated function argument name ('x')
    {{model_name}} = ps.pytorch_compile(
        out, 
        input_map = {{input_map}}, 
        classtype = 'classifier'
    )

    # ---------------------------------------------------------
    # 4. Train & Evaluate
    # ---------------------------------------------------------
    # Define Training Spec
    spec = ps.TrainingSpec(
        epochs={{spec.epochs}},
        lr={{spec.lr}},
        optimizer={{spec.optimizer}},
        batch_size={{spec.batch_size}},      # Explicit batch size
        criterion={{spec.criterion}},
        use_fabric={{spec.use_fabric}},    # Use Fabric for consistency
        compile_model={{spec.compile_model}}, # Enable compilation
        classtype={{spec.classtype}}
    )

    # Instantiate with Spec
    # BaseClassifier expects `training_spec`
    model = {{model_name}}(training_spec=spec)

    print(f"Inference on {model.device if hasattr(model, 'device') else 'Auto Device'}...")
    # predict() accepts input_variables and outputs a tensor
    
    output = model.predict({{input_variables}})

    return locals()