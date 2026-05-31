import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
from sklearn.model_selection import train_test_split ,GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import matplotlib.pyplot as plt
from imblearn.over_sampling import  SMOTE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score , classification_report

#loading data.
df=pd.read_csv('/content/asthma_disease_data.csv')

#explore data.
df.head()
#We display the top 5 rows of the dataset

df.shape
#Dataset has 2392 rows and 29 columns

#If we have duplicate rows, we delete them.
df.drop_duplicates(inplace=True)

#We check if there is a null.
df.isnull().sum()
#Every column has 0 there is no null,all 2392 rows have complete information for every feature (column) in the dataset

#Drop data we don't need for forecasting.
df = df.drop(['PatientID', 'DoctorInCharge'], axis=1)
df.shape
#We have 27 columns instead of 29 after remove PatientID and DoctorInCharge columns because they are not useful

#Displays the frequency of each category in the 'Diagnosis' column.
sns.countplot(x='Diagnosis', data=df)
#The bar heights will represent how many patients fall into each category of the Diagnosis column
#large number of them do not suffer from asthma

#Splitting the Features and Target.
X = df.drop(['Diagnosis'], axis=1)
y = df['Diagnosis']

#Display values ​​y.
y.value_counts()
#The dataset is imbalanced, becase 2268 of instances belonging to the 0 class compared to a small minority (124) in the 1 class.

#Display a pie chart showing the percentage of each category in the variable y.
#Where we see it's unbalanced.
y.value_counts().plot.pie(autopct='%.2f')
#Unbalanced data can lead to biased model predictions, where the model might favor the majority class.

#SMOTE is used to balance the class distribution by oversampling in the minority class.
from imblearn.over_sampling import SMOTE
SMOTE = SMOTE(sampling_strategy='minority')             #SMOTE application to increase samples for the (lower category in y).
X_resampled, y_resampled = SMOTE.fit_resample(X, y)     #resample the data to create new samples for the minority class.
print(X_resampled.shape)                                #x after resampling.
print(y_resampled.shape)                                #y after resampling.
print(y_resampled.value_counts())                       #Verify that the data is balanced.
#There is balanced distribution ,it is equal numbers of instances for both classes in the x,y variable

#Ensure that the distribution of class y is balanced resulting from the oversampling process after applying SMOTE.
y_resampled.value_counts().plot.pie(autopct='%.2f')
#From the graph we see distribution of class y is balanced

#Train Test Split.
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2 ,random_state=42)

#LogisticRegression.
model_LR = LogisticRegression()



#Define hyperparameters to try
parameter={'C': [0.1, 1, 5, 1, 10], 'solver':['liblinear','sage'] }

#just we try it
#parameter = {
 #   'C': [0.1, 1, 10, 100],  # Regularization strength
 #  'solver': ['liblinear', 'saga', 'sag', 'newton-cg'],  # Optimization algorithms
 # 'penalty': ['l1', 'l2', 'elasticnet'],  # Type of regularization to apply
 # 'max_iter': [100, 200, 300],  # Maximum number of iterations
#}

#Set up GridSearchCV.
classifier=GridSearchCV(model_LR,parameter,cv=5)

#Train the model.
classifier.fit(X_train,y_train)

#Get the best parameters.
best_parameter=classifier.best_params_
print(best_parameter)
#C is a regularization parameter, It controls the trade-off between achieving a low error on training data and minimizing model complexity to avoid overfitting.
#lower of C value applies stronger regularization.
#solver specifies the algorithm used to optimize the model.
#'liblinear' is an efficient algorithm for small datasets and performs well with binary logistic regression.

#Get the highest accuracy.
highest_accuracy=classifier.best_score_
print(highest_accuracy)
# This score of accuracy is a benchmark from the best parameters {'C': 1, 'solver': 'liblinear'}.

#Predict using the trained model.
y_pred_LRP=classifier.predict(X_test)

#Evaluating the model.
accuracy = accuracy_score(y_test, y_pred_LRP)
print(f'model Accuracy: {accuracy:.4f}')
print(f'Asthma Classification Report:\n{classification_report(y_test, y_pred_LRP)}')
#model Accuracy is 0.8524 this indicates that the model correctly classified 85.24% of the instances in the test set.
#Precision:
#The result of class zero is (0.86): it means all cases in which it was predicted that there would be "no asthma", 86% of which were correct.
#The result of class one is (0.84): it means all cases in which the presence of "asthma" was predicted, 84% of which were correct.
#Macro/Weighted Avg (0.85): An average precision score across both classes.
#Recall:
#The class zero result is (0.84): this means that out of all the actual cases of "no asthma", 84% of them were correctly identified.
#The result of class one is (0.87): this means that out of all the actual cases of asthma, 87% of them were correctly identified.
#Macro/Weighted Avg (0.85): An average recall score across both classes.
#F1-Score:
#The result of Class Zero and Class One is (0.85) for each class: This indicates balanced performance.
#Macro/Weighted Avg (0.85): Averages of F1-scores for both classes.
#Balanced Performance: The precision, recall, and F1-scores for each class are close, which suggests the model is balanced and consistent across both classes.
#Good Performance: F1-score of 0.85 in both classes suggests that the model is able to identify cases of "asthma" and "no asthma" cases without preference.


f1 = f1_score(y_test, y_pred_LRP, average='binary')
recall = recall_score(y_test, y_pred_LRP, average='binary')
print("F1 Score:", f1)
print("Precision Score:", precision_score(y_test,y_pred_LRP))
print("Recall:", recall)
#F1-score of 0.85434 indicates that the model achieves a good balance between precision and recall,
#and the model is able to predict cases of "asthma" and "no asthma" cases.
#Precision Score of 0.8433 indicates that among all the instances the model classified as "asthma," around 84.33% were correct.
#Recall of 0.8656 means that of all actual asthma cases, 86.56% were correctly identified by the model

#RandomForestClassifier.
rfc_model = RandomForestClassifier(random_state=48)

#fitting the data to our model.
rfc_model.fit(X_train, y_train)
#Random Forest builds decision trees and merges them to improve classification performance.

#Define the parameters to try
parameters = {
    'n_estimators': [50, 100, 200],  # Number of trees in the forest
    'max_depth': [None, 10, 20, 30],  # Maximum depth of the tree
    'min_samples_split': [2, 5, 10],  # Minimum number of samples required to split an internal node
    'max_features': ['auto', 'sqrt'],  # Number of features to consider when looking for the best split
}


#Set up GridSearchCV.
classifier_r = GridSearchCV(rfc_model, parameters, cv=5)

#Train the model.
classifier_r.fit(X_train, y_train)

#Get the best parameters.
best_parameter = classifier_r.best_params_
print("Best parameters:", best_parameter)
#The output represents the best parameters identified for the RandomForestClassifier after tuning.
#Setting max_depth to None means that the trees in the forest will expand until all leaves are pure or until they contain fewer than min_samples_split samples.
#max_features:'sqrt'means that at each split, the model will use the square root of the total number of features.
#min_samples_split: 2 the value of 2 is the default and allows the model to split nodes as long as there are at least two samples.
#n_estimators: 100 is the number of trees in the forest,it is provide a balance between accuracy and computation cost.

#Get the highest accuracy.
highest_accuracy = classifier_r.best_score_
print("Highest accuracy:", highest_accuracy)
#The model correctly classified 95.09% of the validation samples.
#This high accuracy implies the model has learned the patterns in the data well and is likely to generalize effectively.

#Predict using the trained model.
y_pred_RFP = classifier_r.predict(X_test)

#Evaluating the model.
accuracy = accuracy_score(y_test, y_pred_RFP)
print(f'model Accuracy: {accuracy:.4f}')
print(f'Asthma Classification Report:\n{classification_report(y_test, y_pred_RFP)}')
#Model Accuracy: 0.9626: The model correctly classified 96.26% of the test samples, indicating strong overall performance.
#This high accuracy shows that the model effectively identifies both asthma and non-asthma cases on  data.
#Precision:
#The result of class zero is(0.96): Of the instances predicted as “no asthma,” 96% were correctly classified.
#The result of class one is(0.96): Similarly, of the instances predicted as “asthma,” 96% were accurate.
#High precision across both classes indicates a low rate of false positives.
#Recall:
#The result of class zero is(0.96): The model correctly identified 96% of all actual “no asthma” cases.
#The result of class one is(0.96): The model also identified 96% of all actual “asthma” cases.
#High recall shows the model has a low rate of false negatives, meaning it reliably detects actual asthma cases.
#F1-Score:
#F1-Score of 0.96 for both classes shows that the model balances precision and recall effectively,
#making it equally adept at identifying true positives and minimizing false positives.
#Averages:
#Macro Avg and Weighted Avg (0.96): These averages summarize the model’s balanced performance across all classes.

f1 = f1_score(y_test, y_pred_RFP)
recall= recall_score(y_test, y_pred_RFP)
print("Precision Score:", precision_score(y_test,y_pred_RFP))
print("F1 Score:", f1)
print("Recall:", recall)
#Precision = 0.9626 (or 96.26%) indicates that 96.26% of the model's "asthma" predictions were indeed correct.
#F1 = 0.9626 confirms that the model is effective at achieving both high precision and recall,
#ensuring reliable performance without favoring one metric over the other.
#Recall = 0.9626 means the model identified 96.26% of all actual asthma cases correctly.
