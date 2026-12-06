from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Problem Difficulty Predictor", layout="wide")


@st.cache_resource
def load_saved():
    folder = Path(__file__).resolve().parent
    for place in (folder, folder / "app_files"):
        file = place / "leetcode_model.joblib"
        if file.exists():
            return joblib.load(file)
    return None


saved = load_saved()
if saved is None:
    st.error("The file leetcode_model.joblib was not found. Put it in the same folder as app.py "
             "(run the notebook to create it).")
    st.stop()


def to_number(text):
    text = str(text).strip().upper()
    if text.endswith("M"):
        return float(text[:-1]) * 1000000
    if text.endswith("K"):
        return float(text[:-1]) * 1000
    return float(text)


def to_text(number):
    if number >= 1000000:
        return f"{number / 1000000:.1f}M"
    if number >= 1000:
        return f"{number / 1000:.1f}K"
    return str(int(number))


def build_features(problem):
    row = {}
    row["acceptance_rate"] = problem["acceptance_rate"]
    row["frequency"] = problem["frequency"]
    row["discuss_count"] = problem["discuss_count"]
    row["is_premium"] = problem["is_premium"]
    row["asked_by_faang"] = problem["asked_by_faang"]
    row["log_likes"] = np.log1p(problem["likes"])
    row["log_dislikes"] = np.log1p(problem["dislikes"])
    row["log_accepted"] = np.log1p(problem["accepted"])
    row["log_submissions"] = np.log1p(problem["submissions"])
    row["topic_count"] = len(problem["topics"])
    row["company_count"] = problem["company_count"]
    row["desc_length"] = len(problem["description"])
    row["word_count"] = len(problem["description"].split())
    row["likes_per_1k"] = problem["likes"] / problem["submissions"] * 1000
    for topic in saved["top_topics"]:
        row["topic_" + topic] = int(topic in problem["topics"])
    return pd.DataFrame([row])[saved["features"]]


def predict_difficulty(problem):
    features = build_features(problem)
    scaled = saved["scaler"].transform(features)
    probabilities = saved["model"].predict_proba(scaled)[0]
    best = probabilities.argmax()
    return saved["class_names"][best], probabilities


st.title("Programming Problem Difficulty Predictor")
st.caption("Predicts whether a problem is Easy, Medium or Hard.")

with st.sidebar:
    st.header("About the model")
    st.write("Model: **Random Forest**")
    st.metric("Test accuracy", f"{saved['test_accuracy']:.1%}")
    st.metric("Average AUC", f"{saved['auc']:.2f}")
    st.caption("Baseline (always answer 'Medium'): 52.8%")
    st.write("**Features used:**")
    st.write(", ".join(saved["features"]))
    st.caption("Not official LeetCode labels.")


start = {
    "title": "My own problem",
    "description": "Given an integer array `nums` and an integer `k`, return the `k` most frequent elements. "
                   "You may return the answer in any order.\n\nExample 1:\nInput: nums = [1,1,1,2,2,3], k = 2\n"
                   "Output: [1,2]\n\nExample 2:\nInput: nums = [1], k = 1\nOutput: [1]\n\nConstraints:\n"
                   "`1 <= nums.length <= 105`\n\nFollow up: Your algorithm's time complexity must be better "
                   "than `O(n log n)`.",
    "topics": ["Hash Table", "Heap"],
    "is_premium": 0,
    "asked_by_faang": 1,
    "acceptance_rate": 62.6,
    "frequency": 76.8,
    "discuss_count": 999,
    "accepted": 569300,
    "submissions": 909600,
    "likes": 4738,
    "dislikes": 265,
    "company_count": 12,
}


examples = saved["examples"]
choice = st.selectbox("Start from an example problem (optional)", ["My own problem"] + [e["title"] for e in examples])
for example in examples:
    if example["title"] == choice:
        start = example
        st.caption(f"The real difficulty of this example is **{example['difficulty']}**.")

left, right = st.columns(2)

with left:
    st.subheader("Problem statistics")
    st.caption("Copy these numbers from the LeetCode problem page.")
    acceptance_rate = st.slider("Acceptance rate (%)", 0.0, 100.0, float(start["acceptance_rate"]), step=0.1)
    frequency = st.slider("Interview frequency (0 to 100)", 0.0, 100.0, float(start["frequency"]), step=0.1)
    col1, col2 = st.columns(2)
    accepted_text = col1.text_input("Accepted submissions", to_text(start["accepted"]), help="Like 904.7K or 1.3M")
    submissions_text = col2.text_input("Total submissions", to_text(start["submissions"]), help="Like 2.9M or 540K")
    col3, col4 = st.columns(2)
    likes = col3.number_input("Likes", min_value=0, value=int(start["likes"]), step=10)
    dislikes = col4.number_input("Dislikes", min_value=0, value=int(start["dislikes"]), step=10)
    col5, col6 = st.columns(2)
    discuss_count = col5.number_input("Discussion posts", min_value=0, value=int(start["discuss_count"]), step=10)
    company_count = col6.number_input("Companies that asked it", min_value=0, value=int(start["company_count"]), step=1)
    is_premium = st.checkbox("Premium problem", value=bool(start["is_premium"]))
    asked_by_faang = st.checkbox("Asked by a FAANG company", value=bool(start["asked_by_faang"]))

with right:
    st.subheader("Problem content")
    topics = st.multiselect("Topics", saved["all_topics"],
                            default=[t for t in start["topics"] if t in saved["all_topics"]])
    description = st.text_area("Problem description (paste the statement)", start["description"], height=330)

if st.button("Predict difficulty", type="primary"):
    try:
        accepted = to_number(accepted_text)
        submissions = to_number(submissions_text)
    except ValueError:
        st.error("Please write the submissions like 904.7K, 1.3M or 500.")
        st.stop()

    if submissions <= 0:
        st.error("Total submissions must be bigger than 0.")
        st.stop()
    if accepted > submissions:
        st.warning("Accepted submissions are bigger than total submissions. Please check the two numbers.")

    problem = {
        "description": description,
        "topics": topics,
        "is_premium": int(is_premium),
        "asked_by_faang": int(asked_by_faang),
        "acceptance_rate": acceptance_rate,
        "frequency": frequency,
        "discuss_count": discuss_count,
        "accepted": accepted,
        "submissions": submissions,
        "likes": likes,
        "dislikes": dislikes,
        "company_count": company_count,
    }

    label, probabilities = predict_difficulty(problem)

    st.divider()
    message = f"Predicted difficulty: **{label}**  (confidence {probabilities.max():.0%})"
    if label == "Easy":
        st.success(message)
    elif label == "Medium":
        st.warning(message)
    else:
        st.error(message)

    for name, probability in zip(saved["class_names"], probabilities):
        st.write(f"{name}: {probability:.0%}")
        st.progress(float(probability))

    with st.expander("See the feature values the model received"):
        st.dataframe(build_features(problem).T.rename(columns={0: "value"}))

with st.expander("About the prediction"):
    st.markdown(
        "The inputs are converted into the features used in training, scaled with the saved scaler and passed "
        "to the random forest. The class with the highest probability is shown.\n\n"
        "Acceptance rate, submissions and likes only exist after a problem has been attempted, so this app "
        "demonstrates the model and cannot grade a brand-new problem."
    )
