# CampaignIQ: Marketing Campaign Response Prediction System

**Course:** AI-211 — Artificial Intelligence and Machine Learning (Fall 2026)  
**Instructor:** Dr. Asad Mahmood  
**Institution:** Faculty of Computer Science and Engineering (FCSE), GIK Institute  
**Selected Track:** Machine Learning (ML)

## Group Members
- **Taskeen Siraj** — Reg. No.: 2025849 (Section: C2)
- **Mahjabeen Arif** — Reg. No.: 2025366 (Section: C1)

## Overview
**CampaignIQ** is a supervised machine learning project that predicts whether a bank customer will subscribe to a term deposit (`Yes` or `No`) during a marketing campaign. Using historical customer demographics and prior campaign records, the system compares three core classification models taught in AI-211 while handling class imbalance and preventing data leakage.

## Dataset Setup
We use the public **UCI Bank Marketing Dataset**:
- **Source:** [UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **Instructions:** Download `bank-additional-full.csv` (or `bank-full.csv`) and place it inside the `data/` folder before running the scripts.
- *Note on Data Leakage:* The post-contact `duration` attribute is dropped prior to training because call duration is not known before contacting a customer.

## Methodology & Models
1. **Preprocessing:** Handling `unknown` entries, one-hot encoding categorical features, stratified train-test splitting, and feature scaling (fit strictly on training data).
2. **Models Compared:**
   - **Logistic Regression** (Interpretable Baseline)
   - **Decision Tree Classifier** (Tuned `max_depth` to prevent overfitting)
   - **Random Forest Classifier** (Ensemble method)
3. **Evaluation Metrics:** Confusion Matrix, Precision, Recall, F1-Score, ROC-AUC, and Feature Importance analysis (accounting for class imbalance via class weights).

## Project Structure
```text
AI211_CampignIQ/
├── data/                  # Place downloaded UCI CSV file here
├── src/
│   ├── preprocess.py      # Data cleaning, encoding, stratified split & scaling
│   ├── train_models.py    # Logistic Regression, Decision Tree & Random Forest training
│   ├── evaluate.py        # Metrics, confusion matrices, ROC & feature importance plots
│   └── predict_demo.py    # Interactive prediction demo for new customer inputs
├── outputs/               # Saved evaluation tables and comparison plots
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
└── report.pdf             # Final 5-page IEEE technical report
```

## How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/TaskeenSiraj-cell/AI211_CampignIQ.git](https://github.com/TaskeenSiraj-cell/AI211_CampignIQ.git)
   cd AI211_CampignIQ
   ```
2. Install required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Run training and evaluation:
   ```bash
   python src/train_models.py
   python src/evaluate.py
   ```
4. Run the interactive prediction demo:
   ```bash
   python src/predict_demo.py
   ```