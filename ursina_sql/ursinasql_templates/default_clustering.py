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
    print("Loading Iris Dataset...")
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # ---------------------------------------------------------
    # 2. Symbolic Graph Definition
    # ---------------------------------------------------------
    print("Defining Symbolic Graph...")
    ctx = ps.CTX(name="{{model_name}}")

    # Input: 4 Features
    # We use shape=(None, 4) to indicate var-length batch
    X_sym = pp.DataFrame(
        ctx, 
        cols=[f'x{i}' for i in range(4)], types=[torch.float32]*4, 
        shape=(None, 4), id='X'
    )

    # MLP: 4 -> 16 -> 8 -> 3
    out = X_sym.linear(16).relu().linear(8).relu().linear(3)

    # ---------------------------------------------------------
    # 3. Compile
    # ---------------------------------------------------------
    print("Compiling Model...")
    # EXPOSE GENERATED CODE
    # We generate the source explicitly to show it
    src = ps.pytorch_codegen(out, input_map={'X': 'x'}, classtype='classifier', class_name="IrisNet")
    print("\n--- GENERATED PYTORCH CODE ---\n")
    print(src)
    print("\n------------------------------\n")

    # input_map maps the DataFrame ID ('X') to the 
    # generated function argument name ('x')
    {{model_name}} = ps.pytorch_compile(
        out, 
        input_map={'X': 'x'}, 
        classtype='classifier'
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

    print(f"Training on {model.device if hasattr(model, 'device') else 'Auto Device'}...")
    # fit() accepts Numpy arrays and converts them to TensorDataset/DataLoader automatically
    model.fit(X_train, y_train)

    # Score
    acc = model.score(X_test, y_test)
    print(f"Final Test Accuracy: {acc:.4f}")

    return locals()