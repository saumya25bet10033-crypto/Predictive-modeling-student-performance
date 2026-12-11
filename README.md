# Predictive Modeling for Student Performance

## What this project does
This practical trains a Decision Tree Classifier to predict whether a student passes
or is at risk/fails, using the UCI Student Performance dataset (Mathematics course).

- **Pass (1):** final grade G3 is 10 or higher
- **At risk/Fail (0):** final grade G3 is below 10
- **Split:** 80% training and 20% testing
- **Algorithm:** Decision Tree Classifier

**Important:** G1 and G2 (earlier grades) are excluded from the input features. This
helps avoid target leakage because they are strongly related to the final grade G3.

## Run in VS Code (Windows)
1. Extract this ZIP file.
2. Open the extracted `student_performance_prediction` folder in VS Code.
3. Open **Terminal > New Terminal**.
4. Create a virtual environment (recommended):
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```
   If activation is blocked, you can skip the virtual environment and continue.
5. Install libraries:
   ```powershell
   py -m pip install -r requirements.txt
   ```
6. Run:
   ```powershell
   py main.py
   ```

The first run needs an internet connection to download the dataset from the UCI
Machine Learning Repository. The script creates an `outputs` folder automatically.

## Output files
- `model_metrics.csv` — accuracy, precision, recall and F1-score
- `classification_report.txt` — detailed class-wise evaluation
- `confusion_matrix.png` — correct and incorrect predictions
- `feature_importance.csv` — feature importance values
- `feature_importance.png` — top features graph
- `decision_tree.png` — decision tree visualization
- `interpretation.txt` — automatically generated interpretation

## How to interpret the metrics
- **Accuracy:** overall proportion of correct predictions.
- **Precision:** among students predicted as Pass, how many actually passed.
- **Recall:** among students who actually passed, how many were identified.
- **F1-score:** balance between precision and recall.

Do not write a result value in your report until you run the code and read the actual
output. Results can vary if the dataset, split or model settings change.

## Dataset source
UCI Machine Learning Repository — Student Performance:
https://archive.ics.uci.edu/dataset/320/student+performance

## Suggested GitHub repository name
`student-performance-prediction`

## Suggested repository description
`A beginner-friendly machine learning practical using a Decision Tree Classifier to
predict student pass/fail outcomes and analyze important performance-related factors.`
