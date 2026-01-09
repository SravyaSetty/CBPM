# Data Reading and Testing in CBPM Project

## 📂 Where Data is Being Read

### 1. **Main Application (User Interface)**
- **File**: `cbpm_app.py`
- **Lines**: 33, 37
- **Function**: 
  - `load_csv_bytes()` - Reads uploaded CSV files from user
  - `load_local_csv()` - Reads sample files from local datasets
- **Data Source**: 
  - User uploads OR
  - Local datasets: `data_day1/`, `data_day2/`, `data_day3/`

### 2. **Data Loader (Training/Validation)**
- **File**: `data_loader.py`
- **Line**: 91
- **Class**: `EnhancedDataLoader`
- **Functions**:
  - `load_normal()` - Loads all normal CSV files from normal directories
  - `load_faults()` - Loads all fault CSV files from fault subdirectories
- **Data Source**:
  - Normal data: `data_day1/normal/`, `data_day2/Normal/`, etc.
  - Fault data: All subdirectories under `data_dayX/` (except normal)

### 3. **Prediction Modules**
- **Files**: 
  - `predict_core.py` (line 242)
  - `predict_adaptive.py` (line 344)
  - `predict_file.py` (line 35)
- **Purpose**: Read CSV files for making predictions
- **Data Source**: Any CSV file path provided

### 4. **Explainer Module**
- **File**: `explainer.py`
- **Line**: 43
- **Purpose**: Reads normal data to compute baseline statistics
- **Data Source**: `data_day1/Normal/` (default)

---

## 🧪 Where Data is Being Tested

### 1. **Main Validation Script** ⭐
- **File**: `validate_model.py`
- **Purpose**: **Complete model validation on entire datasets**
- **What it does**:
  - Reads ALL normal files from dataset
  - Reads ALL fault files from dataset (grouped by fault type)
  - Runs prediction on each file
  - Computes metrics: Precision, Recall, F1, False Positive Rate
  - Generates per-fault-type recall statistics
- **Usage**:
  ```bash
  python validate_model.py --dataset_root data_day1
  python validate_model.py --dataset_root data_day2
  python validate_model.py --dataset_root data_day3
  ```
- **Output**: `logs/validation_results_data_dayX.json`

### 2. **Adaptive Validation**
- **File**: `validate_adaptive.py`
- **Lines**: 72, 119
- **Purpose**: Tests the adaptive prediction system (with override logic)
- **What it does**:
  - Validates adaptive prediction on all files
  - Tracks override statistics
  - Compares standard vs adaptive performance
- **Output**: `logs/validation_adaptive_data_dayX.json`

### 3. **Fault Classifier Validation**
- **File**: `validate_fault_classifier.py`
- **Line**: 65
- **Purpose**: Tests fault classification accuracy
- **What it does**:
  - Tests fault type prediction accuracy
  - Generates confusion matrix
  - Computes per-class precision/recall
- **Usage**:
  ```bash
  python validate_fault_classifier.py --dataset_roots data_day1 data_day2 data_day3
  ```

### 4. **Diagnostic Tools**
- **Files**:
  - `diagnose_false_negatives.py` (line 51)
  - `diagnose_adaptive.py` (line 52)
- **Purpose**: Analyze specific failure cases
- **What they do**:
  - Identify files that were misclassified
  - Generate detailed reports on false negatives
- **Output**: `logs/false_negative_report.csv`

### 5. **Real-time Monitor**
- **File**: `realtime_monitor.py`
- **Line**: 54
- **Purpose**: Continuous monitoring of new data files
- **What it does**:
  - Watches a directory for new CSV files
  - Automatically runs prediction on new files
  - Logs results for dashboard

---

## 📊 Data Directories Structure

```
cbpm_anomaly_pkg/
├── data_day1/           # Dataset 1
│   ├── normal/          # Normal bearing data
│   ├── Inner Race/      # Fault type 1
│   ├── Outer Race/      # Fault type 2
│   └── [other faults]/
├── data_day2/           # Dataset 2
│   ├── Normal/          # Normal data (different naming)
│   ├── Normal With Loader/
│   └── [fault folders]/
└── data_day3/           # Dataset 3
    ├── normal/
    └── [fault folders]/
```

---

## 🔄 Testing Workflow

1. **Training Phase**:
   - `data_loader.py` reads all data
   - Model is trained on normal + fault data

2. **Validation Phase**:
   - `validate_model.py` tests on entire dataset
   - Generates performance metrics
   - Results saved to `logs/validation_results_*.json`

3. **Production Phase**:
   - `cbpm_app.py` reads user uploads or samples
   - `predict_adaptive.py` makes predictions
   - Results logged to `logs/prediction_log.jsonl`

4. **Monitoring Phase**:
   - `dashboard.py` reads logs
   - Displays real-time metrics and trends

---

## 📝 Key Testing Outputs

| File | Purpose | Location |
|------|---------|----------|
| `validation_results_data_day1.json` | Model validation metrics | `logs/` |
| `validation_adaptive_data_day1.json` | Adaptive system metrics | `logs/` |
| `false_negative_report.csv` | Misclassified files | `logs/` |
| `prediction_log.jsonl` | All predictions (production) | `logs/` |
