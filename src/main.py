import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import(accuracy_score,precision_score,f1_score,confusion_matrix,recall_score,classification_report)

###------Load dataset--------
df=pd.read_csv("../data/diabetes.csv")

###----data exploration------
print("------first 5 rows------")
print(df.head())

print("---shape---")
print(df.shape)

print("----------columns---------")
print(df.columns)

##----check invalid zeros-------
columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("---------Invalid Zeros----------")
for column in columns:
    print(column,":",(df[column]==0).sum())

##----replace zeros with median--------

for column in columns:
    median=df[column].median()
    df[column]=df[column].replace(0,median)

##-----checking cleaning--------
print("------after cleaning-------")
for column in columns:
    print(column,":",(df[column]==0).sum())

##------ separate features and target------
X=df.drop("Outcome",axis=1)
Y=df["Outcome"]
print(X.shape)
print(Y.shape)

##-------train-test-split--------
X_train,X_test,Y_train,Y_test=train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)
print(X_train.shape)
print(X_test.shape)

##----Feature Scaling-------
scaler=StandardScaler()

X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

##--------Model creation--------
model=LogisticRegression()

###-------Model training------
model.fit(X_train,Y_train)

###-----updated params--------
print(model.coef_)
print(model.intercept_)

##------predict data---------
Y_pred=model.predict(X_test)
print(Y_pred[:10])
print(Y_test.values[:10])

##-------probabilities-------
Y_prob=model.predict_proba(X_test)
print(Y_prob[:5])

###-----actual vs predicted----
comparison = pd.DataFrame({
    "Actual": Y_test.values,
    "Predicted": Y_pred
})

print("\n========== ACTUAL VS PREDICTED ==========\n")
print(comparison.head(10))

###-----model evaluation--------
accuracy=accuracy_score(Y_test,Y_pred)
precision=precision_score(Y_test,Y_pred)
recall=recall_score(Y_test,Y_pred)
f1=f1_score(Y_test,Y_pred)
cm=confusion_matrix(Y_test,Y_pred)
print("\n========== MODEL EVALUATION ==========\n")

print(f"Accuracy  : {accuracy*100:.2f}%")
print(f"Precision : {precision*100:.2f}%")
print(f"Recall    : {recall*100:.2f}%")
print(f"F1 Score  : {f1*100:.2f}%")

print("\n========== CONFUSION MATRIX ==========\n")
print(cm)

print("\n========== CLASSIFICATION REPORT ==========\n")
print(classification_report(Y_test, Y_pred))

#####-------prediction for evry new record---------
def predict_diabetes(
        
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree_function,
        age
):
    new_patient=[[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree_function,
        age
    ]]

    new_patient_scaler=scaler.transform(new_patient)
    prediction=model.predict(new_patient_scaler)
    probability=model.predict_proba(new_patient_scaler)
    print("\n===========================================")
    print("          DIABETES PREDICTION")
    print("===========================================")

    print(f"Pregnancies                : {pregnancies}")
    print(f"Glucose                    : {glucose}")
    print(f"Blood Pressure             : {blood_pressure}")
    print(f"Skin Thickness             : {skin_thickness}")
    print(f"Insulin                    : {insulin}")
    print(f"BMI                        : {bmi}")
    print(f"Diabetes Pedigree Function : {diabetes_pedigree_function}")
    print(f"Age                        : {age}")

    print("\nPrediction")

    if(prediction==0):
        print("Result: No Diabetes")
    else:
        print("Result: Diabetes")
    
    print(f"\nProbability of No Diabetes : {probability[0][0]*100:.2f}%")
    print(f"Probability of Diabetes    : {probability[0][1]*100:.2f}%")
    
# =====================================================
# STEP 17 : TEST THE MODEL
# =====================================================

print("\n\n========== PATIENT 1 ==========")

predict_diabetes(
    pregnancies=2,
    glucose=120,
    blood_pressure=70,
    skin_thickness=25,
    insulin=80,
    bmi=28.5,
    diabetes_pedigree_function=0.35,
    age=30
)

print("\n\n========== PATIENT 2 ==========")

predict_diabetes(
    pregnancies=8,
    glucose=190,
    blood_pressure=95,
    skin_thickness=35,
    insulin=220,
    bmi=40.1,
    diabetes_pedigree_function=1.20,
    age=52
)