import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Load Bank Marketing dataset (download from UCI and save as 'bank.csv')
df = pd.read_csv('bank.csv', sep=';')

# Preprocessing: encode categorical variables
for col in df.select_dtypes('object'):
    df[col] = pd.factorize(df[col])[0]

# Define features and target
X = df.drop('y', axis=1)
y = df['y']  # Purchase (yes/no) as target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# Build Decision Tree
dtree = DecisionTreeClassifier(max_depth=5, random_state=1)
dtree.fit(X_train, y_train)

# Predict and Evaluate
y_pred = dtree.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Visualize the tree
plt.figure(figsize=(16,8))
plot_tree(dtree, feature_names=X.columns, class_names=['No','Yes'], filled=True, fontsize=8)
plt.title('Decision Tree Classifier - Bank Marketing')
plt.show()