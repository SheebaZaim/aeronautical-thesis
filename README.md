Sonic Boom Validation Project

This project validates and visualizes sonic boom propagation data using Python. It includes scripts for running validation tests, generating reports, and visualizing results.

---

## Setup Instructions

1. **Clone or download the repository:**


git clone <repository-url>
cd <repository-folder>
Create a Python virtual environment:


python -m venv .venv
Activate the environment:

Windows:

.venv\Scripts\activate

Linux/Mac:


source .venv/bin/activate


Install dependencies: scipy,numpy,matplotlib

Using pip:


pip install --upgrade pip
pip install -e .


Project Structure
plaintext

src/
 └─ soni_boom_validation/
     ├─ __init__.py
     ├─ validation.py
     └─ visualization.py
Running the Project
1. Validation Script
Run the main validation:

bash
Copy code
python -m src.soni_boom_validation.validation
Outputs:

Console logs: Step-by-step execution of each test case, propagation, and metrics.

Results folder:

results/tables/validation_summary.csv → CSV summary of test results.

results/validation_report.txt → Detailed textual report.

The validation script automatically generates figures at the end of validation.py.

3. Individual Modules

atmosphere.py → Standard atmospheric calculations.

data_extraction.py → Extracts and validates experimental/literature data.

propagation.py → Propagates sonic boom pressure signals through the atmosphere.

Notes

Ensure Python ≥ 3.10 is used.

All generated results are stored in the results/ folder.

Visualization automatically marks error percentages and peak comparisons.

Windows UTF-8 Issue: If you face encoding issues, run Python with UTF-8:

set PYTHONUTF8=1