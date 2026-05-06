# EDA HEATMAP
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# load the dataset
df = pd.read_csv("data/Student_Performance_interactions.csv")

# drop columns i dont want
df = df.drop(columns=["pass_fail","daily_study_hours",
                      "sleep_hours","screen_time_hours",
                      "physical_activity_minutes","motivation_score",
                      "exam_anxiety_score","parent_education_level",
                      "study_environment"])

print(df.isnull().sum()) # checks if theres any missing values

# creates heatmap and only selects colums that have numbers and shows the number inside the box and changes the colour to something more readable
sns.heatmap(df.select_dtypes(include="number").corr(), annot=True, cmap='coolwarm') 
plt.show()