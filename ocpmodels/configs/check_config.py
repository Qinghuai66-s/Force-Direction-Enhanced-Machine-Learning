# check_config.py
import yaml

with open('ocp/configs/train_equiformer_v2.yml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

print("Keys in config:", list(config.keys()))
print("\nModel field:")
print("  Type:", type(config.get('model')))
print("  Value:", config.get('model'))
print("\nDataset field:")
print("  Type:", type(config.get('dataset')))
print("  Value:", config.get('dataset'))