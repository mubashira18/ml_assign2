# Install required packages before running:
# pip install pandas numpy matplotlib seaborn scikit-learn

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef)
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve
from sklearn.metrics import auc
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# In[5]:

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
df_main = pd.read_csv(os.path.join(
    BASE_DIR, 'UCI Breast Cancer Wisconsin', 'data.csv'))

df_main.head()

# In[8]:


df_main.info()
df_main.describe()
df_main.shape

# In[9]:


df_main['diagnosis'].value_counts()

# In[13]:


df_main['diagnosis'].value_counts().plot(kind='bar')
plt.xlabel('Diagnosis')
plt.ylabel('Count')
plt.title('Distribution of Diagnosis')
plt.show()

# In[18]:


df_main.isnull().sum().sum()

# In[20]:


df_main.duplicated().sum()

# In[21]:


df_main.columns

# In[22]:


df_main.hist(figsize=(20, 20))
plt.tight_layout()
plt.show()

# In[24]:


corr = df_main.corr(numeric_only=True)
plt.figure(figsize=(12, 10))
plt.imshow(corr)
plt.colorbar()
plt.title('Feature Correlation Matrix')
plt.show()

# In[25]:


df = df_main.copy()

# In[26]:


df[['id', 'Unnamed: 32']].head()

# In[27]:


df.drop(['id', 'Unnamed: 32'], axis=1, inplace=True)

# In[28]:


df.head()

# In[29]:


df.shape
df.columns

# In[33]:


X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

# In[34]:


y.head()

# In[35]:


y = y.map({'B': 0, 'M': 1})
y.head()

# In[36]:


y.value_counts()

# In[37]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)

# In[38]:


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# In[41]:


log_reg = LogisticRegression(random_state=42)

log_reg.fit(X_train_scaled, y_train)

# In[43]:


y_pred = log_reg.predict(X_test_scaled)
y_pred

# In[45]:


y_prob = log_reg.predict_proba(X_test_scaled)[:, 1]
y_prob

# In[46]:


cm = confusion_matrix(y_test, y_pred)

print(cm)

# In[50]:


# auc = roc_auc_score(y_test, y_prob)
# print("AUC:", auc)
auc_score = roc_auc_score(y_test, y_prob)
print("AUC:", auc_score)

# In[52]:
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

roc_auc = auc(fpr, tpr)   # now this correctly calls the sklearn function
print("ROC AUC:", roc_auc)

# In[52]:
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

roc_auc = auc(fpr, tpr)
print("ROC AUC:", roc_auc)

# In[51]:


plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.show()

# In[53]:


fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.show()

# In[48]:


print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1-Score:", f1_score(y_test, y_pred))
print("Matthews Correlation Coefficient:", matthews_corrcoef(y_test, y_pred))

# In[49]:


train_pred = log_reg.predict(X_train_scaled)
test_pred = log_reg.predict(X_test_scaled)

print("Training accuracy:",
      accuracy_score(y_train, train_pred))

print("Test accuracy:",
      accuracy_score(y_test, test_pred))

# In[55]:


X_train.head()

# In[56]:


X_test.head()

# In[57]:


dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

# In[58]:


y_pred_dt = dt.predict(X_test)
y_prob_dt = dt.predict_proba(X_test)[:, 1]

# In[59]:


cm_dt = confusion_matrix(y_test, y_pred_dt)
print(cm_dt)

# In[62]:


dt_results = {
    "Accuracy": accuracy_score(y_test, y_pred_dt),
    "AUC": roc_auc_score(y_test, y_prob_dt),
    "Precision": precision_score(y_test, y_pred_dt),
    "Recall": recall_score(y_test, y_pred_dt),
    "F1": f1_score(y_test, y_pred_dt),
    "MCC": matthews_corrcoef(y_test, y_pred_dt)
}

dt_results

# In[61]:


train_pred_dt = dt.predict(X_train)
test_pred_dt = dt.predict(X_test)
print("Training accuracy:", accuracy_score(y_train, train_pred_dt))
print("Test accuracy:", accuracy_score(y_test, test_pred_dt))

# In[63]:


knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_scaled, y_train)

# In[64]:


y_pred_knn = knn.predict(X_test_scaled)
y_prob_knn = knn.predict_proba(X_test_scaled)[:, 1]

# In[66]:


cm_knn = confusion_matrix(y_test, y_pred_knn)
print(cm_knn)

# In[67]:


print("Accuracy:", accuracy_score(y_test, y_pred_knn))
print("AUC:", roc_auc_score(y_test, y_prob_knn))
print("Precision:", precision_score(y_test, y_pred_knn))
print("Recall:", recall_score(y_test, y_pred_knn))
print("F1-Score:", f1_score(y_test, y_pred_knn))
print("MCC:", matthews_corrcoef(y_test, y_pred_knn))

# In[68]:


train_pred_knn = knn.predict(X_train_scaled)

print("Training accuracy:", accuracy_score(y_train, train_pred_knn))
print("Test accuracy:", accuracy_score(y_test, y_pred_knn))

# In[70]:


fpr_dt, tpr_dt, thresholds_dt = roc_curve(y_test, y_prob_dt)
auc_dt = roc_auc_score(y_test, y_prob_dt)

plt.plot(fpr_dt, tpr_dt)
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve - Decision Tree (AUC = {auc_dt:.3f})")
plt.show()

# In[71]:


fpr_knn, tpr_knn, thresholds_knn = roc_curve(y_test, y_prob_knn)
auc_knn = roc_auc_score(y_test, y_prob_knn)

plt.plot(fpr_knn, tpr_knn)
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve - kNN (AUC = {auc_knn:.3f})")
plt.show()

# In[72]:


gnb = GaussianNB()

gnb.fit(X_train, y_train)

# In[73]:


y_pred_nb = gnb.predict(X_test)
y_prob_nb = gnb.predict_proba(X_test)[:, 1]

# In[74]:


print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print("AUC:", roc_auc_score(y_test, y_prob_nb))
print("Precision:", precision_score(y_test, y_pred_nb))
print("Recall:", recall_score(y_test, y_pred_nb))
print("F1-Score:", f1_score(y_test, y_pred_nb))
print("MCC:", matthews_corrcoef(y_test, y_pred_nb))

# In[75]:


fpr_nb, tpr_nb, _ = roc_curve(y_test, y_prob_nb)

plt.plot(fpr_nb, tpr_nb)
plt.plot([0, 1], [0, 1], '--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Gaussian Naive Bayes")
plt.show()

# In[76]:


rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

# In[77]:


n_estimators = 100

# In[78]:


y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

# In[79]:


print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("AUC:", roc_auc_score(y_test, y_prob_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall:", recall_score(y_test, y_pred_rf))
print("F1-Score:", f1_score(y_test, y_pred_rf))
print("MCC:", matthews_corrcoef(y_test, y_pred_rf))

# In[80]:


print(confusion_matrix(y_test, y_pred_rf))

# In[81]:


fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

plt.plot(fpr_rf, tpr_rf)
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(
    f"ROC Curve - Random Forest (AUC = {roc_auc_score(y_test, y_prob_rf):.3f})")
plt.show()

# In[82]:


results = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Accuracy": accuracy_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_prob),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "MCC": matthews_corrcoef(y_test, y_pred)
    },
    {
        "Model": "Decision Tree",
        "Accuracy": accuracy_score(y_test, y_pred_dt),
        "AUC": roc_auc_score(y_test, y_prob_dt),
        "Precision": precision_score(y_test, y_pred_dt),
        "Recall": recall_score(y_test, y_pred_dt),
        "F1": f1_score(y_test, y_pred_dt),
        "MCC": matthews_corrcoef(y_test, y_pred_dt)
    },
    {
        "Model": "kNN",
        "Accuracy": accuracy_score(y_test, y_pred_knn),
        "AUC": roc_auc_score(y_test, y_prob_knn),
        "Precision": precision_score(y_test, y_pred_knn),
        "Recall": recall_score(y_test, y_pred_knn),
        "F1": f1_score(y_test, y_pred_knn),
        "MCC": matthews_corrcoef(y_test, y_pred_knn)
    },
    {
        "Model": "Gaussian Naive Bayes",
        "Accuracy": accuracy_score(y_test, y_pred_nb),
        "AUC": roc_auc_score(y_test, y_prob_nb),
        "Precision": precision_score(y_test, y_pred_nb),
        "Recall": recall_score(y_test, y_pred_nb),
        "F1": f1_score(y_test, y_pred_nb),
        "MCC": matthews_corrcoef(y_test, y_pred_nb)
    },
    {
        "Model": "Random Forest",
        "Accuracy": accuracy_score(y_test, y_pred_rf),
        "AUC": roc_auc_score(y_test, y_prob_rf),
        "Precision": precision_score(y_test, y_pred_rf),
        "Recall": recall_score(y_test, y_pred_rf),
        "F1": f1_score(y_test, y_pred_rf),
        "MCC": matthews_corrcoef(y_test, y_pred_rf)
    }
])

results

# In[83]:


results.round(4)

# In[84]:


results.style.format({
    "Accuracy": "{:.2%}",
    "AUC": "{:.4f}",
    "Precision": "{:.2%}",
    "Recall": "{:.2%}",
    "F1": "{:.2%}",
    "MCC": "{:.4f}"
})

# In[85]:


fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob)
fpr_dt, tpr_dt, _ = roc_curve(y_test, y_prob_dt)
fpr_knn, tpr_knn, _ = roc_curve(y_test, y_prob_knn)
fpr_nb, tpr_nb, _ = roc_curve(y_test, y_prob_nb)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

# Calculate AUC
auc_lr = roc_auc_score(y_test, y_prob)
auc_dt = roc_auc_score(y_test, y_prob_dt)
auc_knn = roc_auc_score(y_test, y_prob_knn)
auc_nb = roc_auc_score(y_test, y_prob_nb)
auc_rf = roc_auc_score(y_test, y_prob_rf)

# Plot all ROC curves
plt.figure(figsize=(8, 6))

plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc_lr:.4f})")
plt.plot(fpr_dt, tpr_dt, label=f"Decision Tree (AUC = {auc_dt:.4f})")
plt.plot(fpr_knn, tpr_knn, label=f"kNN (AUC = {auc_knn:.4f})")
plt.plot(fpr_nb, tpr_nb, label=f"Gaussian Naive Bayes (AUC = {auc_nb:.4f})")
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc_rf:.4f})")

# Random classifier baseline
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(True)
plt.show()

# Logistic Regression achieved the highest AUC (0.9960), indicating excellent discrimination, while Random Forest achieved the highest accuracy (97.37%), F1-score (96.30%), and MCC (0.9442) on the test set.

# # parameter tuning

# In[87]:


n_estimators = 100

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10, 15],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}

# In[88]:


rf_grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

# In[89]:


cv = 5
scoring = "roc_auc"
print("Best parameters:")
print(rf_grid.best_params_)

print("Best CV AUC:")
print(rf_grid.best_score_)

# In[90]:


best_rf = rf_grid.best_estimator_
y_pred_rf_tuned = best_rf.predict(X_test)
y_prob_rf_tuned = best_rf.predict_proba(X_test)[:, 1]
print("Accuracy:", accuracy_score(y_test, y_pred_rf_tuned))
print("AUC:", roc_auc_score(y_test, y_prob_rf_tuned))
print("Precision:", precision_score(y_test, y_pred_rf_tuned))
print("Recall:", recall_score(y_test, y_pred_rf_tuned))
print("F1-Score:", f1_score(y_test, y_pred_rf_tuned))
print("MCC:", matthews_corrcoef(y_test, y_pred_rf_tuned))
print(confusion_matrix(y_test, y_pred_rf_tuned))

# In[92]:


comparison = pd.DataFrame([
    {
        "Model": "Random Forest (Baseline)",
        "Accuracy": accuracy_score(y_test, y_pred_rf),
        "AUC": roc_auc_score(y_test, y_prob_rf),
        "Precision": precision_score(y_test, y_pred_rf),
        "Recall": recall_score(y_test, y_pred_rf),
        "F1": f1_score(y_test, y_pred_rf),
        "MCC": matthews_corrcoef(y_test, y_pred_rf)
    },
    {
        "Model": "Random Forest (Tuned)",
        "Accuracy": accuracy_score(y_test, y_pred_rf_tuned),
        "AUC": roc_auc_score(y_test, y_prob_rf_tuned),
        "Precision": precision_score(y_test, y_pred_rf_tuned),
        "Recall": recall_score(y_test, y_pred_rf_tuned),
        "F1": f1_score(y_test, y_pred_rf_tuned),
        "MCC": matthews_corrcoef(y_test, y_pred_rf_tuned)
    }
])

comparison.round(4)
comparison.style.format({
    "Accuracy": "{:.2%}",
    "AUC": "{:.4f}",
    "Precision": "{:.2%}",
    "Recall": "{:.2%}",
    "F1": "{:.2%}",
    "MCC": "{:.4f}"
})

# # analyzing feature importance and model interpretability

# In[93]:


rf_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf.feature_importances_
})

rf_importance = rf_importance.sort_values(
    "Importance",
    ascending=False
)

rf_importance.head(10)

# In[94]:


top_rf = rf_importance.head(10).sort_values("Importance")

plt.figure(figsize=(8, 5))
plt.barh(top_rf["Feature"], top_rf["Importance"])

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 10 Feature Importances - Random Forest")
plt.show()

# In[95]:


logreg_coef = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": log_reg.coef_[0]
})

logreg_coef["Absolute_Coefficient"] = (
    logreg_coef["Coefficient"].abs()
)

logreg_coef = logreg_coef.sort_values(
    "Absolute_Coefficient",
    ascending=False
)

logreg_coef.head(10)

# In[96]:


top_lr = logreg_coef.head(10).sort_values("Coefficient")

plt.figure(figsize=(8, 5))
plt.barh(top_lr["Feature"], top_lr["Coefficient"])

plt.axvline(0, linestyle="--")
plt.xlabel("Coefficient")
plt.ylabel("Feature")
plt.title("Top Logistic Regression Coefficients")

plt.show()

# In[97]:


rf_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf.feature_importances_
})

rf_importance = rf_importance.sort_values(
    "Importance",
    ascending=False
)

rf_importance.head(10)

# In[98]:


top_rf = rf_importance.head(10).sort_values("Importance")

plt.figure(figsize=(8, 5))
plt.barh(top_rf["Feature"], top_rf["Importance"])

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 10 Feature Importances - Random Forest")

plt.show()

# Random Forest feature_importances_:
#
# How useful was a feature for reducing impurity across the collection of trees?
#
# Logistic Regression coefficient:
#
# How does a one-unit increase in the standardized feature affect the model's linear log-odds, holding other features constant?
# All five models learned meaningful patterns.
# Random Forest is currently best overall by Accuracy, F1 and MCC.
# Logistic Regression has the best AUC.
# The ROC curves are strong.
# Your confusion matrices show relatively few errors.
# Feature-importance analysis is giving sensible, non-random patterns.
# The tuned Random Forest didn't improve overall test performance, so keeping the baseline is reasonable.

# In[99]:


svm = SVC(
    kernel="rbf",
    probability=True,
    random_state=42
)

svm.fit(X_train_scaled, y_train)

# In[100]:


y_pred_svm = svm.predict(X_test_scaled)
y_prob_svm = svm.predict_proba(X_test_scaled)[:, 1]

# In[101]:


print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print("AUC:", roc_auc_score(y_test, y_prob_svm))
print("Precision:", precision_score(y_test, y_pred_svm))
print("Recall:", recall_score(y_test, y_pred_svm))
print("F1-Score:", f1_score(y_test, y_pred_svm))
print("MCC:", matthews_corrcoef(y_test, y_pred_svm))

# In[102]:


print(confusion_matrix(y_test, y_pred_svm))

# In[103]:


fpr_svm, tpr_svm, _ = roc_curve(y_test, y_prob_svm)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr_svm,
    tpr_svm,
    label=f"SVM (AUC = {roc_auc_score(y_test, y_prob_svm):.4f})"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - SVM")
plt.legend()
plt.grid(True)
plt.show()

# In[ ]:
