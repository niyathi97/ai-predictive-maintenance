import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Page config
st.set_page_config(page_title="AI Predictive Maintenance", layout="wide")

st.title("🔧 AI Predictive Maintenance System")
st.markdown("### 🚀 Smart Failure Prediction using Machine Learning")

# Upload file
uploaded_file = st.file_uploader("📂 Upload Sensor Dataset", type=["csv", "txt"])

if uploaded_file:
    df = pd.read_csv(uploaded_file, sep=" ", header=None)
    df = df.dropna(axis=1)

    # Column names
    columns = ["engine_id", "cycle"]
    columns += [f"setting_{i}" for i in range(1, 4)]
    columns += [f"sensor_{i}" for i in range(1, 22)]
    df.columns = columns

    st.subheader("📊 Raw Data Preview")
    st.dataframe(df.head(), use_container_width=True)

    # ---------------- RUL ----------------
    max_cycle = df.groupby("engine_id")["cycle"].max().reset_index()
    max_cycle.columns = ["engine_id", "max_cycle"]
    df = df.merge(max_cycle, on="engine_id")

    df["RUL"] = df["max_cycle"] - df["cycle"]
    df["failure"] = df["RUL"].apply(lambda x: 1 if x <= 30 else 0)

    df = df.drop("max_cycle", axis=1)

    # ---------------- FEATURES ----------------
    feature_cols = [col for col in df.columns if "sensor" in col or "setting" in col]

    X = df[feature_cols]
    y = df["failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ---------------- MODEL ----------------
    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # ---------------- DASHBOARD ----------------
    col1, col2, col3 = st.columns(3)

    col1.metric("📊 Accuracy", f"{acc:.2f}")
    col2.metric("🧠 Total Samples", len(df))
    col3.metric("⚠️ Failure Cases", int(df["failure"].sum()))

    st.divider()

    # ---------------- PREDICTION ----------------
    st.subheader("🔍 Interactive Failure Prediction")

    # Slider to explore different samples
    index = st.slider("Select Sample Index", 0, len(X_test)-1, 0)

    sample = X_test.iloc[index]
    prediction = model.predict([sample])[0]

    # Show sample data
    with st.expander("🔎 View Selected Sensor Data"):
        st.write(sample)

    # Alert box
    if prediction == 1:
        st.error("🚨 High Risk: Machine likely to FAIL soon!")
    else:
        st.success("✅ Machine is operating normally")

    st.divider()

    # ---------------- VISUALIZATION ----------------
    col4, col5 = st.columns(2)

    # Sensor trend
    with col4:
        st.subheader("📈 Sensor Trend (Engine 1)")
        engine_1 = df[df["engine_id"] == 1]

        fig, ax = plt.subplots()
        ax.plot(engine_1["cycle"], engine_1["sensor_1"])
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Sensor 1")
        ax.set_title("Sensor Behavior Over Time")

        st.pyplot(fig)

    # Failure distribution
    with col5:
        st.subheader("📊 Failure Distribution")

        fig3, ax3 = plt.subplots()
        sns.countplot(x="failure", data=df, ax=ax3)
        ax3.set_title("Failure vs Normal")

        st.pyplot(fig3)

    st.divider()

    # ---------------- FEATURE IMPORTANCE ----------------
    st.subheader("🌳 Top Features Influencing Failure")

    importances = model.feature_importances_

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    fig2, ax2 = plt.subplots(figsize=(8,5))
    sns.barplot(x="importance", y="feature", data=importance_df.head(10), ax=ax2)

    st.pyplot(fig2)

    st.success("✅ System Running Successfully!")

else:
    st.info("👆 Upload dataset to begin")