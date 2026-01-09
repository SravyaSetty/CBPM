# find_data.py
from pathlib import Path

ROOT = Path(__file__).resolve().parent

print("🔍 Searching for CSV files in your project...\n")

# Search in common locations
search_paths = [
    ROOT,
    ROOT / "data",
    ROOT / "data_day1",
    ROOT / "datasets",
    ROOT / "Normal",
]

found_csvs = []

for search_path in search_paths:
    if search_path.exists():
        csvs = list(search_path.rglob("*.csv"))  # Recursive search
        if csvs:
            found_csvs.extend(csvs)
            print(f"✅ Found {len(csvs)} CSV files in: {search_path}")
            
            # Show first few files
            for csv in csvs[:3]:
                print(f"   - {csv.relative_to(ROOT)}")
            if len(csvs) > 3:
                print(f"   ... and {len(csvs) - 3} more")
            print()

if not found_csvs:
    print("❌ No CSV files found anywhere in project")
    print(f"\n📂 Current project root: {ROOT}")
    print("\n💡 Please check:")
    print("   1. Are your CSV files in this project folder?")
    print("   2. What is the actual folder structure?")
else:
    print(f"\n📊 Total CSV files found: {len(found_csvs)}")
    
    # Try to detect Normal/Faulty structure
    normal_files = [f for f in found_csvs if "Normal" in str(f)]
    faulty_files = [f for f in found_csvs if "Faulty" in str(f) or "Fault" in str(f)]
    
    if normal_files:
        print(f"🟢 Normal files: {len(normal_files)}")
        print(f"   Example: {normal_files[0].relative_to(ROOT)}")
        print(f"   Folder: {normal_files[0].parent.relative_to(ROOT)}")
    
    if faulty_files:
        print(f"🔴 Faulty files: {len(faulty_files)}")
        print(f"   Example: {faulty_files[0].relative_to(ROOT)}")
