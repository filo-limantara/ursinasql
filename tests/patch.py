import re
with open('c:/Users/Filo/Desktop/Projects/git/ursinasql/ursina_dev/src/ursina_torch/ssa/compiler.py', 'r') as f:
    content = f.read()

replacement = '''        if getattr(df.ctx, 'training_spec', None) and df.ctx.training_spec.callback:
            exec_context['_spec_callback'] = df.ctx.training_spec.callback
            
        # Built-in optional debug dumping
        df.ctx.last_compiled_code = code
        if getattr(df.ctx, 'dump_model_source', False):
            print("======== GENERATED MODEL CODE ========")
            print(code)
            print("======================================")
            
        exec(code, exec_context)
        class_name = df.ctx.name
        if class_name in exec_context:
            cls = exec_context[class_name]
            cls._source_code = code'''

old_code = '''        if getattr(df.ctx, 'training_spec', None) and df.ctx.training_spec.callback:
            exec_context['_spec_callback'] = df.ctx.training_spec.callback
        exec(code, exec_context)
        class_name = df.ctx.name
        if class_name in exec_context:
            cls = exec_context[class_name]'''

content = content.replace(old_code, replacement)

# Remove the old print statements
content = content.replace('        print("======== GENERATED MODEL CODE ========")\n        print(code)\n        print("======================================")\n', '')

with open('c:/Users/Filo/Desktop/Projects/git/ursinasql/ursina_dev/src/ursina_torch/ssa/compiler.py', 'w') as f:
    f.write(content)
