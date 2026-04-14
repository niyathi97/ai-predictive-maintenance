🔧 AI-Powered Predictive Maintenance System

🚀 A machine learning-based system that predicts equipment failures using simulated IoT sensor data and provides real-time insights through an interactive Streamlit dashboard.

📌 Project Overview

Predictive Maintenance is a data-driven approach used to predict when a machine is likely to fail so that maintenance can be performed proactively.

This project simulates an industrial environment where sensor data is analyzed using machine learning to detect potential failures before they occur.

 🎯 Objectives

* Predict machine failures using sensor data
* Reduce downtime and maintenance costs
* Build an end-to-end ML pipeline
* Develop an interactive dashboard using Streamlit

 🧠 Technologies Used

* Python 🐍
* Pandas & NumPy
* Scikit-learn
* Matplotlib & Seaborn
* Streamlit (UI Dashboard)



 📊 Dataset

* NASA Turbofan Engine Dataset (C-MAPSS)
* Contains:

  * Engine cycles
  * Operational settings
  * 21 sensor readings
* Simulates real-world machine degradation

⚙️ Project Workflow

1. Data Loading & Cleaning
2. Feature Engineering
3. Remaining Useful Life (RUL) Calculation
4. Failure Label Creation
5. Model Training (Random Forest)
6. Model Evaluation
7. Real-time Prediction
8. Visualization & Dashboard

 🤖 Machine Learning Model

* **Random Forest Classifier**
* Handles tabular sensor data efficiently
* Captures non-linear relationships

 📈 Features

* 📊 Data visualization (sensor trends, distributions)
* 🤖 ML-based failure prediction
* 🚨 Alert system for high-risk machines
* 🎚 Interactive sample selection
* 🌳 Feature importance analysis


 🖥️ Streamlit Dashboard

 Key Functionalities:

* Upload dataset
* View raw data
* Train model automatically
* Check accuracy
* Predict failures interactively
* Visualize trends and insights

 📂 Project Structure

ai_predictive_maintenance/
│
├── app.py                # Streamlit UI
├── main.py               # ML pipeline
├── requirements.txt      # Dependencies
├── README.md             # Documentation
│
├── data/                 # Dataset (ignored in Git)
├── models/               # Saved models
├── outputs/              # Results


🧩 Key Learnings

* Data preprocessing for time-series sensor data
* Feature engineering techniques
* Machine learning model building & evaluation
* Building interactive dashboards with Streamlit
* End-to-end ML project development

🚀 Future Improvements

* Deploy on cloud (Streamlit Cloud / AWS)
* Add real-time IoT data integration
* Use deep learning (LSTM)
* Improve UI/UX design
* Add anomaly detection

🙏 Acknowledgment

This project is part of my AI learning journey and hands-on practice in building industry-oriented solutions.

 📬 Contact

Feel free to connect with me for collaboration or feedback!

⭐ If you like this project, give it a star!
