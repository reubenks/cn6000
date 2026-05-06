import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score
import joblib



# load my dataset
df = pd.read_csv("data/Student_Performance_interactions.csv")

# set target variable

df["at_risk"] = (df["final_score"] < 50)


# features

x = df[["previous_score", "math_prev_score", "science_prev_score", "language_prev_score", "attendance_percentage", "homework_completion_rate"]]

# stores target variable
y = df["at_risk"]

# split my data into 80/20 80 = training and 20 = testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 100) # change random state

# save test set file to use for dashboard
df2 = x_test.copy()
df2["student_id"] = df.loc[x_test.index, "student_id"]
df2.to_csv("data/testing.csv", index = False)

# scaling
scale = MinMaxScaler()
x_train2 = scale.fit_transform(x_train)
x_test2 = scale.transform(x_test)

# train model
LogReg = LogisticRegression(class_weight="balanced", max_iter=1000)
LogReg.fit(x_train2, y_train)

# eval metrics
# makes prediction with test data
prediction1 = LogReg.predict(x_test2)
prediction2 = LogReg.predict_log_proba(x_test2)[:, 1]

# stores the prediction in a variable
accuracy = accuracy_score(y_test, prediction1)
auc_roc = roc_auc_score(y_test, prediction2)

# shows user the metrics
print("accuracy: ", accuracy*100)
print("auc-roc:", auc_roc)





# evalution metrics for model
# f1 = f1_score(y_test, prediction1)
# precision = precision_score(y_test, prediction1)
# recall = recall_score(y_test, prediction1)


# print("f1: ", f1*100)
# print("precision: ", precision*100)
# print("recall: ", recall*100)

# save model

joblib.dump(LogReg, "model/LogReg.pkl")
joblib.dump(scale, "model/scale.pkl")