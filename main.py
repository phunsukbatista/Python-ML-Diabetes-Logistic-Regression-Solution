import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Function 1: Load and preprocess data
def load_and_preprocess(filename='diabetes_data.csv'):
    df = pd.read_csv(filename)
    X = df[['Age', 'BMI', 'BloodPressure']]
    y = df['Diabetic']
    return train_test_split(X, y, test_size=0.2, random_state=1)

# Function 2: Train logistic regression model
def train_model(X_train, y_train):
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return model

# Function 3: Evaluate the model
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print("Evaluation Results:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Non-Diabetic', 'Diabetic']))

# Function 4: Predict for a new patient
def predict_new(model, age, bmi, bp):
    sample = pd.DataFrame({'Age': [age], 'BMI': [bmi], 'BloodPressure': [bp]})
    prediction = model.predict(sample)[0]
    result = "is diabetic" if prediction == 1 else "is not diabetic"
    print(f"Patient (Age={age}, BMI={bmi}, BP={bp}) {result}.\n")

# Function 5: Full workflow execution
def run_pipeline():
    X_train, X_test, y_train, y_test = load_and_preprocess()
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    predict_new(model, 45, 32.5, 88)
    predict_new(model, 25, 22.1, 72)

# Run the full pipeline
if __name__ == '__main__':
    run_pipeline()
