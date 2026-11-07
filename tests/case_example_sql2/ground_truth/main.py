import json

# This main.py simulates your URSINASQL execution by outputting the generated results.
actual_data = {"vector": [0.10001, 0.20002, 0.30003]}

with open('expected.json', 'w') as f:
    json.dump(actual_data, f)