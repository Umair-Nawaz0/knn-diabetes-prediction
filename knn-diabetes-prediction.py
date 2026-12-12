# %% [186]
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import type_of_target
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import recall_score
from sklearn.metrics import precision_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# %% [187]
df = pd.read_csv("data/diabetes.csv")

# %% [188]
y = df["Outcome"]
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
new_df = pd.DataFrame(scaled_data , columns=df.columns)
new_df

# %% [189]
new_df.isnull().sum()

# %% [190]
# Hence Dataset is clean
corr = new_df.corr()
corr

# %% [191]
fig = px.imshow(
    corr,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1 , zmax=1,
    labels=dict(color="Correlation")
)

# %% [192]
fig.show()

# %% [193]
X = new_df
X.drop("Outcome",axis=1,inplace=True)

# %% [194]
X

# %% [195]
y

# %% [196]
# Hence you can see in above corelation we have two columns having less
# effect of 0.07 so we can drop them later first check reuslts of it

# for cross validation
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# %% [197]
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# %% [198]
y_pred = model.predict(X_test)

# %% [199]
temp = np.array(y_test)
print(temp)

# %% [200]
y_pred

# %% [202]
accuracy = accuracy_score(y_test,y_pred)
f1 = f1_score(y_test,y_pred)
recall = recall_score(y_test,y_pred)
precision = precision_score(y_test,y_pred)
print("Accuracy = ",accuracy)
print("F1_score = ",f1)
print("Recall = ",recall)
print("Precision = ",precision)

# %% [203]
Cnf_matrix = confusion_matrix(y_test,y_pred)
Cnf_matrix

# %% [204]
csf_report = classification_report(y_test,y_pred)
csf_report

# %% [206]
# ok now wedrop those two lomuns whichahave leess effect on it then see result again
#is it improve or not
X.drop(columns=["BloodPressure","SkinThickness"],inplace=True)

# %% [207]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# %% [208]
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# %% [209]
y_pred = model.predict(X_test)

# %% [210]
temp = np.array(y_test)
print(temp)

# %% [211]
y_pred

# %% [212]
accuracy = accuracy_score(y_test,y_pred)
f1 = f1_score(y_test,y_pred)
recall = recall_score(y_test,y_pred)
precision = precision_score(y_test,y_pred)
print("Accuracy = ",accuracy)
print("F1_score = ",f1)
print("Recall = ",recall)
print("Precision = ",precision)

# %% [markdown]
# # Hence our result is somehow imporved fronm previous one

# %% [215]
Cnf_matrix = confusion_matrix(y_test,y_pred)
Cnf_matrix

# %% [216]
csf_report = classification_report(y_test,y_pred)
csf_report

# %% [markdown]
# # Now we can change bvalue of n_neibours then test our result is that will improve or not

# %% [217]
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# %% [218]
y_pred = model.predict(X_test)

# %% [219]
temp = np.array(y_test)
print(temp)

# %% [220]
y_pred

# %% [221]
accuracy = accuracy_score(y_test,y_pred)
f1 = f1_score(y_test,y_pred)
recall = recall_score(y_test,y_pred)
precision = precision_score(y_test,y_pred)
print("Accuracy = ",accuracy)
print("F1_score = ",f1)
print("Recall = ",recall)
print("Precision = ",precision)

# %% [223]
model = KNeighborsClassifier(n_neighbors=7)
model.fit(X_train, y_train)

# %% [224]
y_pred = model.predict(X_test)

# %% [225]
temp = np.array(y_test)
print(temp)

# %% [markdown]
# y_pred

# %% [markdown]
# # Hence inboth incrasing and decreasing value ok n_neighbours we are not geeting too much good results so we will consider the above solution n_neighbours=5

# %% [ ]
