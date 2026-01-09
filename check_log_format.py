# check_log_format.py
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
log_file = ROOT / "logs" / "prediction_log.jsonl"

print("📖 Checking first prediction entry...")
print()

with open(log_file, 'r') as f:
    first_line = f.readline()
    entry = json.loads(first_line)
    
print("🔍 Available fields in log:")
print("-" * 70)
for key, value in entry.items():
    if isinstance(value, (dict, list)):
        print(f"{key}: {type(value).__name__} (length: {len(value)})")
    else:
        # Truncate long values
        value_str = str(value)
        if len(value_str) > 60:
            value_str = value_str[:60] + "..."
        print(f"{key}: {value_str}")

print()
print("📄 Full JSON (first 1000 chars):")
print("-" * 70)
full_json = json.dumps(entry, indent=2)
print(full_json[:1000])
