from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
df = pd.read_csv('spam_or_not_spam.csv')
df_train_not_spam = df.iloc[0:1750]
df_test_not_spam = df.iloc[1750:2500]
df_train_spam = df.iloc[2500:2850]
df_test_spam = df.iloc[2850:3000]
pipe = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression()
)


df_train = pd.concat([df_train_not_spam, df_train_spam])


df_test = pd.concat([df_test_not_spam, df_test_spam])

X_train = df_train["email"].fillna("")
y_train = df_train["label"]

X_test = df_test["email"].fillna("")
y_test = df_test["label"]

pipe.fit(X_train, y_train)
predictions = pipe.predict(X_test)

tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()

print()
print("results on testing data")
print("spam caught:", tp, "| spam missed:", fn)
print("not spam wrongly labeled spam:", fp, "| not spam correctly passed:", tn)
print("accuracy:", round(accuracy_score(y_test, predictions), 3))
print("precision:", round(precision_score(y_test, predictions), 3))
print("recall:", round(recall_score(y_test, predictions), 3))
print(pipe.predict(["individual testing"]))
