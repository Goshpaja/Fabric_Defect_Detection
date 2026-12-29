# Fabric Defect Detection Using Machine Learning

## Project Overview
This project focuses on automatically identifying defects in fabric images using Machine Learning techniques. The system classifies fabric images into two categories: Defect and No Defect.

## Objectives
- Detect defects in fabric images.
- Extract meaningful image features using HOG and colour features.
- Train and compare multiple Machine Learning algorithms.
- Identify the best-performing classification model.
- Develop an interactive Streamlit application.

## Technologies Used
- Python
- NumPy
- OpenCV
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Dataset
The dataset contains fabric images belonging to two classes:
- Defect
- No Defect

## Methodology
1. Dataset collection and exploration.
2. Image preprocessing and resizing.
3. HOG and colour feature extraction.
4. Feature scaling.
5. Train-test splitting.
6. Model training:
   - Logistic Regression
   - KNN
   - SVM
   - Random Forest
7. Hyperparameter tuning.
8. Model evaluation.
9. Streamlit application development.

## Results
The tuned KNN model achieved 82% test accuracy.

Evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Project Structure
- Fabric_Defect_Detection.ipynb
- app.py
- fabric_knn_model.pkl
- fabric_scaler.pkl
- requirements.txt
- README.md

## How to Run

Clone the repository:

    git clone https://github.com/Goshpaja/Fabric_Defect_Detection.git

Install dependencies:

    pip install -r requirements.txt

Run the application:

    streamlit run app.py

## Conclusion
This project demonstrates the application of traditional Machine Learning algorithms and image feature extraction techniques for fabric defect classification. The tuned KNN model achieved the best accuracy of 82% among the evaluated models.
