import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
mydata=pd.read_csv("heart.csv")
x=mydata[["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]]
y=mydata["target"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)             
model=knn.KNeighborsClassifier(n_neighbors=3)
model.fit(x_train, y_train)
getage = int(input("Enter age: "))
getsex = int(input("enter the sex" + " (0 for male, 1 for female): "))
getcp = int(input("Enter chest pain type (0-3): "))
gettrestbps = int(input("Enter resting blood pressure: "))
getchol = int(input("Enter serum cholesterol: "))
getfbs = int(input("Enter fasting blood sugar (0 or 1): "))
getrestecg = int(input("Enter resting electrocardiographic results (0-2): "))
getthalach = int(input("Enter maximum heart rate achieved: "))
getexang = int(input("Enter exercise induced angina (0 or 1): "))
getoldpeak = float(input("Enter old peak: "))
getslope = int(input("Enter slope of the peak (0-2): "))
getca = int(input("Enter number of ca vessels (0-3): "))
getthal = int(input("Enter thalassemia (0-3): "))
input_data = [[getage, getsex, getcp, gettrestbps, getchol, getfbs, getrestecg, getthalach, getexang, getoldpeak, getslope, getca, getthal]]
prediction = model.predict(input_data)
print("The predicted target value is:", prediction[0])
