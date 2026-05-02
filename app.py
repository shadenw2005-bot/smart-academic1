
import re
import string
import time

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =========================
# Page Configuration
# =========================
st.set_page_config(
    page_title="Smart Academic Assistant",
    page_icon="🎓",
    layout="wide"
)
# =========================
# Text Cleaning
# =========================
def clean_text(text: str) -> str:
    """
    Clean user input text before classification.
    Important: We keep numbers because they may indicate workload,
    such as '3 exams' or '4 assignments'.
    """
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

    # =========================
# Build Dataset
# =========================
def build_dataset() -> pd.DataFrame:
    task_texts = [
        "Finish math assignment",
        "Complete programming project",
        "Write research paper",
        "Prepare presentation for class",
        "Submit lab report",
        "Read chapter 5",
        "Solve physics problems",
        "Work on group project",
        "Complete online quiz",
        "Review lecture notes",
        "Do my homework",
        "Finish homework",
        "Complete assignment tonight",
        "Study for class",
        "Do my project work",
        "Finish AI assignment",
        "Submit project",
        "Work on final report",
        "Prepare class notes",
        "Do the lab task",
        "Complete the worksheet",
        "Work on my coding task",
        "Start my university assignment",
        "Prepare the report draft",
        "I need to finish my homework",
        "I need to do my coursework",
        "Work on the submission",
        "Edit my project report",
        "Continue my assignment",
        "Complete the class task",
        "Review the lecture slides",
        "Summarize chapter 4",
        "Prepare the final slides",
        "Complete data mining homework",
        "Write the project documentation",
        "Finish the software design task",
        "Solve the tutorial questions",
        "Prepare the lab answer",
        "Update the project report",
        "Complete the research summary",
        "Finish 3 assignments today",
        "Complete 2 lab tasks",
        "Work on 4 homework questions",
        "Prepare the assignment file",
        "Study the lecture notes",
        "Do the required reading",
        "Complete the system diagram",
        "Write the methodology section",
        "Prepare the project introduction",
        "Review the technical report",
        "Fix project code",
        "Test the application",
        "Prepare screenshots for submission",
        "Finish report formatting",
        "Complete requirements document",
        "Work on presentation slides",
        "Prepare project explanation",
        "Complete the programming homework",
        "Finish AI project part",
        "Review NLP lecture",
        "Write the testing section",
        "Complete the model training task"
    ]

    exam_texts = [
        "Final exam tomorrow",
        "Midterm exam next week",
        "Calculus exam on Monday",
        "Physics test this Friday",
        "Chemistry final exam",
        "English exam preparation",
        "Programming exam practice",
        "Statistics test",
        "Biology exam review",
        "History final test",
        "Exam in 2 days",
        "Quiz tomorrow",
        "I have a test next week",
        "Study for the final exam",
        "Upcoming midterm exam",
        "My exam is very soon",
        "There is a quiz tomorrow",
        "I need to prepare for the test",
        "My final is next week",
        "The exam is after two days",
        "Exam coming up",
        "Prepare for midterm",
        "Test on Monday",
        "Quiz in three days",
        "Revision for exam",
        "I have 3 exams this week",
        "Two quizzes are coming soon",
        "Final test is close",
        "Prepare for the programming quiz",
        "Review for the statistics exam",
        "Study for tomorrow's test",
        "Exam review session today",
        "Math quiz next class",
        "Midterm revision plan",
        "I need to revise for the exam",
        "Final exam preparation",
        "There are 2 exams next week",
        "I have 4 quizzes this month",
        "Exam schedule is stressful",
        "Prepare for the oral exam",
        "Study for the practical test",
        "Computer science exam soon",
        "AI course exam tomorrow",
        "Review exam topics",
        "Practice past exam questions",
        "Upcoming final assessment",
        "Test preparation tonight",
        "Quiz preparation after class",
        "I must revise before the exam",
        "Exam deadline is close",
        "Machine learning exam tomorrow",
        "Data mining quiz next week",
        "NLP test is coming",
        "Final assessment in two days",
        "Midterm test preparation",
        "Prepare for lab exam",
        "Review for practical exam",
        "Study for database final",
        "Exam revision tonight",
        "Practice for AI quiz",
        "Prepare for software engineering test"
    ]

    reminder_texts = [
        "Submit assignment by 5pm",
        "Meeting with advisor",
        "Register for next semester",
        "Pay tuition fee",
        "Buy textbooks",
        "Deadline for project proposal",
        "Attend workshop",
        "Library books due",
        "Scholarship application deadline",
        "Group meeting at 3pm",
        "Do not forget the deadline",
        "Remember to submit the task",
        "Meeting tomorrow morning",
        "Project due tonight",
        "Assignment deadline today",
        "Reminder to attend the class meeting",
        "Don't forget to register",
        "Submit before deadline",
        "Workshop tomorrow",
        "Pay fees today",
        "Library return reminder",
        "Advisor meeting today",
        "Deadline is tonight",
        "Meeting reminder",
        "Due date reminder",
        "Office hours tomorrow",
        "Book advising appointment",
        "Upload the file before midnight",
        "Send the report to the group",
        "Check the university portal",
        "Remember the submission deadline",
        "Attend the online session",
        "Join the group call at 7pm",
        "Check email from instructor",
        "Submit the form today",
        "Presentation slot at 10am",
        "Meet the team after class",
        "Reminder to print the report",
        "Update project file before deadline",
        "Return library books tomorrow",
        "Pay registration fee",
        "Check assignment feedback",
        "Book exam seat",
        "Upload project screenshots",
        "Send slides to the instructor",
        "Deadline reminder for the proposal",
        "Attend academic workshop",
        "Advisor appointment at 2pm",
        "Submit 2 forms tonight",
        "Reminder for class attendance",
        "Do not miss office hours",
        "Submit attendance form",
        "Send email to professor",
        "Check Blackboard announcement",
        "Join Zoom meeting",
        "Upload final report",
        "Submit GitHub link",
        "Prepare file before deadline",
        "Reminder to attend presentation",
        "Pay university fees"
    ]

    other_texts = [
        "Hello how are you",
        "What time is lunch",
        "Weather is nice today",
        "Call mom later",
        "Watch movie tonight",
        "Gym session at 6pm",
        "Buy groceries",
        "Weekend plans",
        "Check social media",
        "Listen to music",
        "Hangout with friends",
        "Go out with friends",
        "Meet my friends",
        "Chill with friends",
        "Spend time with friends",
        "Let's go shopping",
        "I want to relax today",
        "Watch a series tonight",
        "Go for coffee",
        "I am bored today",
        "Need to call my friend",
        "Plan a trip",
        "Play games tonight",
        "Take a walk outside",
        "Scroll through Instagram",
        "Cook dinner tonight",
        "Clean my room",
        "Go to the mall",
        "Order food",
        "Watch football match",
        "Visit my family",
        "Go to the salon",
        "Buy new shoes",
        "Take a nap",
        "Listen to a podcast",
        "Meet cousins tonight",
        "Plan weekend activity",
        "Go for a walk",
        "Watch YouTube videos",
        "Relax after class",
        "Call my sister",
        "Go to the gym",
        "Prepare lunch",
        "Check WhatsApp messages",
        "Go to a restaurant",
        "Spend time at home",
        "Take photos",
        "Do skincare routine",
        "Watch a documentary",
        "Clean my desk",
        "Buy coffee",
        "Go shopping with friends",
        "Watch TikTok videos",
        "Plan a birthday party",
        "Go to the park",
        "Cook breakfast",
        "Call my family",
        "Meet my cousin",
        "Go to dinner",
        "Watch Netflix"
    ]

    df = pd.DataFrame({
        "text": task_texts + exam_texts + reminder_texts + other_texts,
        "label": (
            ["Task"] * len(task_texts)
            + ["Exam"] * len(exam_texts)
            + ["Reminder"] * len(reminder_texts)
            + ["Other"] * len(other_texts)
        )
    })

    df["clean_text"] = df["text"].apply(clean_text)
    return df

    # =========================
# Numeric Workload Extraction
# =========================
def extract_numeric_workload(lines):
    """
    Extract numbers from phrases such as:
    - 3 exams
    - 4 assignments
    - 2 quizzes
    These numbers are used by the stress engine.
    """
    extra_tasks = 0
    extra_exams = 0

    for line in lines:
        text = line.lower()

        task_matches = re.findall(
            r"(\d+)\s+(tasks|assignments|homeworks|labs|reports|projects)",
            text
        )

        exam_matches = re.findall(
            r"(\d+)\s+(exams|quizzes|tests|midterms|finals)",
            text
        )

        for num, _ in task_matches:
            extra_tasks += int(num)

        for num, _ in exam_matches:
            extra_exams += int(num)

    return extra_tasks, extra_exams


# =========================
# Train and Compare Models
# =========================
@st.cache_resource
def train_and_compare_models():
    """
    Train and compare multiple ML models:
    1. LinearSVC
    2. Logistic Regression
    3. Complement Naive Bayes

    The best model is selected based on Macro F1-score.
    """
    df = build_dataset()

    X = df["clean_text"]
    y = df["label"]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    candidate_models = {
        "LinearSVC": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LinearSVC(class_weight="balanced", C=1.0))
        ]),

        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
        ]),

        "Complement Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("clf", ComplementNB())
        ])
    }

    comparison_rows = []

    # Cross-validation comparison
    for model_name, pipeline in candidate_models.items():
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=[
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro"
            ]
        )

        comparison_rows.append({
            "Model": model_name,
            "Accuracy Mean": scores["test_accuracy"].mean(),
            "Accuracy Std": scores["test_accuracy"].std(),
            "Precision Mean": scores["test_precision_macro"].mean(),
            "Recall Mean": scores["test_recall_macro"].mean(),
            "F1 Mean": scores["test_f1_macro"].mean(),
            "F1 Std": scores["test_f1_macro"].std()
        })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df = comparison_df.sort_values("F1 Mean", ascending=False)

    best_model_name = comparison_df.iloc[0]["Model"]
    best_pipeline = candidate_models[best_model_name]

    # Train/test split for confusion matrix and detailed report
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)

    labels = ["Task", "Exam", "Reminder", "Other"]

    metrics = {
        "best_model_name": best_model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels),
        "labels": labels,
        "cv_f1_mean": comparison_df.iloc[0]["F1 Mean"],
        "cv_f1_std": comparison_df.iloc[0]["F1 Std"],
    }

    # Train best model on full dataset for final application use
    best_pipeline.fit(X, y)

    return best_pipeline, metrics, df, comparison_df

    # =========================
# Rule-Assisted Label Hints
# =========================
def rule_based_label_hint(text: str):
    """
    This layer helps reduce obvious classification mistakes.
    It does not replace ML, but supports clear keyword-based cases.
    """
    t = clean_text(text)

    exam_keywords = [
        "exam", "midterm", "final", "quiz", "test", "assessment",
        "revision", "revise", "past exam"
    ]

    reminder_keywords = [
        "deadline", "due", "meeting", "appointment", "register",
        "registration", "pay", "fees", "tuition", "workshop",
        "library", "do not forget", "remember", "reminder",
        "upload", "send", "portal", "office hours", "attendance"
    ]

    task_keywords = [
        "assignment", "homework", "project", "report", "presentation",
        "lab", "worksheet", "coding", "coursework", "slides",
        "chapter", "lecture notes", "diagram", "methodology",
        "implementation", "documentation", "requirements",
        "finish", "complete", "work on", "write", "prepare", "solve"
    ]

    other_keywords = [
        "movie", "gym", "groceries", "friends", "shopping", "coffee",
        "restaurant", "music", "instagram", "tiktok", "netflix",
        "mom", "family", "cousin", "walk", "nap", "sleep",
        "salon", "football", "youtube", "cook", "clean"
    ]

    if any(keyword in t for keyword in exam_keywords):
        return "Exam"

    if any(keyword in t for keyword in reminder_keywords):
        return "Reminder"

    if any(keyword in t for keyword in task_keywords):
        return "Task"

    if any(keyword in t for keyword in other_keywords):
        return "Other"

    return None


# =========================
# Prediction Function
# =========================
def predict_text(text: str, model) -> str:
    """
    Predict user input category using:
    1. ML model prediction
    2. Rule-assisted correction for obvious cases
    """
    cleaned = clean_text(text)
    model_prediction = model.predict([cleaned])[0]

    hint = rule_based_label_hint(text)

    if hint is not None:
        return hint

    return model_prediction


# =========================
# Count Class Predictions
# =========================
def count_classes(predictions):
    return {
        "Task": sum(1 for p in predictions if p == "Task"),
        "Exam": sum(1 for p in predictions if p == "Exam"),
        "Reminder": sum(1 for p in predictions if p == "Reminder"),
        "Other": sum(1 for p in predictions if p == "Other")
    }
    # =========================
# Stress Calculation
# =========================
def calculate_stress(
    task_count,
    exam_count,
    reminder_count,
    days_to_exam,
    numeric_tasks,
    numeric_exams
):
    """
    Rule-based stress estimation.

    The stress level depends on:
    - Predicted task count
    - Predicted exam count
    - Reminder count
    - Days to exam
    - Numeric workload signals such as '3 exams'
    """
    adjusted_tasks = task_count + numeric_tasks
    adjusted_exams = exam_count + numeric_exams

    if adjusted_exams >= 2 and days_to_exam <= 7:
        return "High"

    if adjusted_exams > 0 and days_to_exam <= 3:
        return "High"

    if adjusted_tasks >= 5:
        return "High"

    if adjusted_tasks >= 3 or adjusted_exams > 0 or reminder_count >= 3:
        return "Medium"

    return "Low"


# =========================
# Stress Rules Engine
# =========================
def stress_rules_engine(
    stress_level,
    days_to_exam,
    task_count,
    exam_count,
    reminder_count,
    numeric_tasks,
    numeric_exams
):
    alerts = []
    suggestions = []

    total_tasks = task_count + numeric_tasks
    total_exams = exam_count + numeric_exams

    if total_exams > 0 and days_to_exam <= 3:
        alerts.append("⚠️ Exam proximity risk detected.")
        suggestions.append("Start revising immediately and focus on the most important topics.")

    if total_exams >= 2:
        alerts.append("📝 Multiple exams detected.")
        suggestions.append("Create a revision schedule and separate topics by priority.")

    if total_tasks >= 5:
        alerts.append("📚 High workload detected.")
        suggestions.append("Break large tasks into smaller steps and finish urgent tasks first.")

    if reminder_count >= 3:
        alerts.append("⏰ Several reminders or deadlines detected.")
        suggestions.append("Add the deadlines to a calendar and set reminders.")

    if stress_level == "High":
        alerts.append("🚨 High academic stress level.")
        suggestions.append("Take short breaks, reduce overload, and avoid last-minute work.")

    elif stress_level == "Medium":
        alerts.append("⚠️ Moderate academic stress level.")
        suggestions.append("Organize your priorities and plan your time carefully.")

    if not alerts:
        suggestions.append("✅ No major risk detected. Keep following your current study plan.")

    return alerts, suggestions
    # =========================
# Train / Load Best Model
# =========================
model, metrics, df, comparison_df = train_and_compare_models()


# =========================
# App Header
# =========================
st.title("🎓 Smart Academic Assistant")

st.markdown(
    """
An AI-based academic assistant that classifies student input into **Task, Exam, Reminder, or Other**
and uses a transparent rule-based engine to estimate academic stress level❤️.


"""
)

st.info(
    f"""
    ✅ Best selected model: **{metrics['best_model_name']}**  
   
    """
)


# =========================
# Main Layout
# =========================
left_col, right_col = st.columns([2, 1])

with left_col:
    st.subheader("Student Input")

    user_input = st.text_area(
        "Enter your tasks or exam-related text, one item per line:",
        height=190,
        placeholder=(
            "Finish AI assignment\n"
            "Final exam tomorrow\n"
            "Submit assignment by 5pm\n"
            "I have 3 exams this week"
        )
    )

    days_to_exam = st.slider(
        "Days to Exam",
        min_value=0,
        max_value=30,
        value=5
    )

    analyze_clicked = st.button(
        "Analyze",
        use_container_width=True
    )

with right_col:
    st.subheader("Best Model Performance")

    st.metric("Accuracy", f"{metrics['accuracy']:.2f}")
    st.metric("Precision", f"{metrics['precision']:.2f}")
    st.metric("Recall", f"{metrics['recall']:.2f}")
    st.metric("F1 Score", f"{metrics['f1']:.2f}")
    st.metric("CV F1 Mean", f"{metrics['cv_f1_mean']:.2f}")
    st.metric("CV F1 Std", f"{metrics['cv_f1_std']:.2f}")

    with st.expander("Dataset Information"):
        st.write(f"Total examples: **{len(df)}**")
        st.write("Class distribution:")
        class_counts = df["label"].value_counts().rename_axis("Class").reset_index(name="Count")
        st.dataframe(class_counts, use_container_width=True, hide_index=True)

    with st.expander("Quick Test Input"):
        st.code(
            "Finish AI assignment\nFinal exam tomorrow\nSubmit assignment by 5pm\nWatch movie tonight",
            language="text"
        )


# =========================
# Model Comparison Section
# =========================
st.divider()

st.subheader("📌 Model Comparison")

st.markdown(
    """
The system compares multiple classifiers using 5-fold cross-validation.
The final model is selected based on **Macro F1-score**, which is suitable for multi-class classification.
"""
)

st.dataframe(
    comparison_df.style.format({
        "Accuracy Mean": "{:.2f}",
        "Accuracy Std": "{:.2f}",
        "Precision Mean": "{:.2f}",
        "Recall Mean": "{:.2f}",
        "F1 Mean": "{:.2f}",
        "F1 Std": "{:.2f}"
    }),
    use_container_width=True
)


# =========================
# Confusion Matrix Section
# =========================
with st.expander("📊 Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(7, 5))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=metrics["confusion_matrix"],
        display_labels=metrics["labels"]
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    plt.title("Confusion Matrix - Best Model")
    st.pyplot(fig)


# =========================
# Analysis Section
# =========================
if analyze_clicked:
    start_time = time.time()

    lines = [
        line.strip()
        for line in user_input.split("\n")
        if line.strip()
    ]

    if not lines:
        st.warning("Please enter at least one valid input line.")

    else:
        predictions = [
            predict_text(text, model)
            for text in lines
        ]

        counts = count_classes(predictions)

        numeric_tasks, numeric_exams = extract_numeric_workload(lines)

        stress_level = calculate_stress(
            counts["Task"],
            counts["Exam"],
            counts["Reminder"],
            days_to_exam,
            numeric_tasks,
            numeric_exams
        )

        alerts, suggestions = stress_rules_engine(
            stress_level,
            days_to_exam,
            counts["Task"],
            counts["Exam"],
            counts["Reminder"],
            numeric_tasks,
            numeric_exams
        )

        response_time = time.time() - start_time

        st.divider()

        result_col1, result_col2 = st.columns([2, 1])

        with result_col1:
            st.subheader("📊 Predicted Labels")

            results_df = pd.DataFrame({
                "Input Text": lines,
                "Predicted Label": predictions
            })

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

        with result_col2:
            st.subheader("🧠 Stress Summary")

            st.write(f"**Task Count:** {counts['Task']}")
            st.write(f"**Exam Count:** {counts['Exam']}")
            st.write(f"**Reminder Count:** {counts['Reminder']}")
            st.write(f"**Other Count:** {counts['Other']}")
            st.write(f"**Numeric Task Signals:** {numeric_tasks}")
            st.write(f"**Numeric Exam Signals:** {numeric_exams}")
            st.write(f"**Stress Level:** {stress_level}")

        st.subheader("⚡ Response Time")
        st.metric("Seconds", f"{response_time:.3f}")

        st.subheader("🚨 Alerts")

        if alerts:
            for alert in alerts:
                st.warning(alert)
        else:
            st.info("No alerts generated.")

        st.subheader("💡 Suggestions")

        for suggestion in suggestions:
            st.success(suggestion)

        with st.expander("Detailed Classification Report"):
            st.text(metrics["classification_report"])


# =========================
# Footer
# =========================
st.divider()

st.caption(
    "Smart Academic Assistant | TF-IDF + Model Comparison + Rule-Based Stress Estimation | PNU 2026"
)