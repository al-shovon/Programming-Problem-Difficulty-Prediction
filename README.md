# LeetCode Problem Difficulty Prediction

# Live Deployment Link: https://find-difficulty.streamlit.app/

Predicts whether a LeetCode problem is Easy, Medium or Hard from its statistics, topics and description text. The notebook covers the full workflow from raw data to a tuned model, and a Streamlit app serves the trained model.

## Overview

- **Task:** three-class classification (Easy / Medium / Hard)
- **Data:** 1,825 LeetCode problems with 19 columns (the CSV is not included in this repository)
- **Workflow:** EDA, preprocessing, numerical analysis, visualization, feature engineering, feature selection, model comparison, tuning, evaluation and export
- **Models:** Logistic Regression, Decision Tree and Random Forest (the best one tuned with `GridSearchCV`)

### Features

- topic and company counts, description length and word count
- likes per 1,000 submissions
- one-hot encoding of the 10 most common topics
- log transform of the skewed count columns
- 14 features kept after removing correlated pairs and features with a random forest importance below 1%

## Results

Evaluated on a stratified 20% test set.

| Metric | Value |
|---|---|
| Baseline accuracy (always "Medium") | 52.8% |
| Accuracy | 70.7% |
| Class-wise accuracy (Easy / Medium / Hard) | 80.0% / 67.9% / 66.2% |
| Mean ROC AUC (one-vs-rest) | 0.879 |

Most errors are between neighbouring classes. In the test set no Easy problem was predicted as Hard, or the other way round.

## Repository contents

```
.
├── LeetCode_Difficulty_Prediction.ipynb
├── app.py
├── leetcode_model.joblib      created by the notebook
├── requirements.txt           created by the notebook
└── README.md
```

## Usage

**Train.** Open the notebook in Google Colab, upload `leetcode_dataset_-_lc.csv` when asked, and run all cells. The last steps create `app_files.zip` with `leetcode_model.joblib` and `requirements.txt`.

**Run the app.** Put `leetcode_model.joblib` and `requirements.txt` next to `app.py`, then:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app can also be deployed on Streamlit Community Cloud by selecting `app.py` from this repository.

## Limitations

- The dataset is small and imbalanced (Medium is 52.8% of the problems).
- Acceptance rate, submission counts and likes are only known after a problem has been attempted, so the model cannot grade a brand-new problem.
- Difficulty labels are assigned by LeetCode and are partly subjective.
