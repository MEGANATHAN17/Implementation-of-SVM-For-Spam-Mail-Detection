# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required Python libraries and create a sample dataset containing spam and ham messages.
2. Convert the text messages into numerical features using TF-IDF vectorization.
3. Split the dataset into training and testing sets, then train an SVM classifier.
4. Predict the category of test messages and display the accuracy and classification report.

## Program:
```
Program to implement the SVM For Spam Mail Detection..
Developed by: MEGANATHAN R
RegisterNumber:  212224230156

```

```

# Step 1: Import libraries
import pandas as pd
from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Step 2: Upload dataset
uploaded = files.upload()
df = pd.read_csv(next(iter(uploaded)), encoding="latin-1")

# Step 3: Clean column names
df.columns = df.columns.str.strip()

print("Available Columns:")
print(df.columns.tolist())

# Step 4: Identify message and category columns
if 'Message' in df.columns and 'Category' in df.columns:
    message_col = 'Message'
    category_col = 'Category'

elif 'v1' in df.columns and 'v2' in df.columns:
    category_col = 'v1'
    message_col = 'v2'

elif 'label' in df.columns and 'text' in df.columns:
    category_col = 'label'
    message_col = 'text'

else:
    raise ValueError("Message and Category columns not found. Check your CSV columns.")

# Step 5: Select required columns
df = df[[message_col, category_col]]
df.columns = ['Message', 'Category']

# Step 6: Remove missing values
df = df.dropna()

# Step 7: Separate input and output
X = df['Message'].astype(str)
y = df['Category'].astype(str)

# Step 8: Convert text into numerical features
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

# Step 9: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.25,
    random_state=42, stratify=y
)

# Step 10: Create and train SVM model
model = SVC(kernel="linear")
model.fit(X_train, y_train)

# Step 11: Predict test data
y_pred = model.predict(X_test)

# Step 12: Display results
print("\nSVM FOR SPAM MAIL DETECTION")
print("--------------------------------")
print("Total messages:", len(df))
print("Training messages:", X_train.shape[0])
print("Testing messages:", X_test.shape[0])
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Step 13: Test new messages
new_messages = [
    "Congratulations you won a free cash prize",
    "Please send the class notes today"
]

new_tfidf = vectorizer.transform(new_messages)
predictions = model.predict(new_tfidf)

print("\nNew Message Predictions:")

for message, prediction in zip(new_messages, predictions):
    print(message, "-->", prediction.upper())


```


## Output:

<img width="588" height="577" alt="image" src="https://github.com/user-attachments/assets/e7d439c0-395f-4447-8424-f9a3e19878f2" />


## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
