import sys
sys.path.append('c:/Users/Filo/Desktop/Projects/git/ursinasql/ursina_dev/src')
import ursina_torch.ssa.compiler as compiler
with open('c:/Users/Filo/Desktop/Projects/git/ursinasql/ursina_dev/src/ursina_torch/ssa/compiler.py', 'r') as f:
    content = f.read()

content = content.replace(\"if getattr(df.ctx, 'dump_model_source', False):\", \"if True:\")
with open('c:/Users/Filo/Desktop/Projects/git/ursinasql/ursina_dev/src/ursina_torch/ssa/compiler.py', 'w') as f:
    f.write(content)
