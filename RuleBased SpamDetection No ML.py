import pandas as pd
import numpy as np
import re
from collections import Counter

df = pd.read_csv("spam_or_not_spam.csv.zip")


"""
print(df.iloc[0])
print(df.iloc[1749])
print(df.iloc[1750])
print(df.iloc[2499])
print(df.iloc[2500])
print(df.iloc[2999])


"""




# gives first %70 of not spam data to train
df_train_not_spam = df.iloc[0:1750]
#gives last %30 of not spam data to test
df_test_not_spam = df.iloc[1750:2500]
# gives first %70 of spam data to train
df_train_spam = df.iloc[2500:2850]
#gives last %30 of spam data to test
df_test_spam = df.iloc[2850:3000]

# joins all emails of each dataframe into one block of text (dropna skips the one empty email)
text_train_not_spam = " ".join(df_train_not_spam["email"].dropna())
text_test_not_spam = " ".join(df_test_not_spam["email"].dropna())
text_train_spam = " ".join(df_train_spam["email"].dropna())
text_test_spam = " ".join(df_test_spam["email"].dropna())

# common filler words that appear in every email and say nothing about spam
# ("you" and "your" are left out on purpose because they show up a lot more in spam)
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "doing", "don", "down", "during",
    "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now",
    "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "s", "same", "she", "should", "so", "some", "such",
    "t", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would",
    "number",  # the dataset replaces every number with NUMBER
}

texts = {
    "train not spam": text_train_not_spam,
    "test not spam": text_test_not_spam,
    "train spam": text_train_spam,
    "test spam": text_test_spam,
}

top_words = {}

for name, text in texts.items():
    # Lowercase and keep only letters, digits, and spaces
    words = re.findall(r"[a-z0-9]+", text.lower())
    # removes the stopwords so only meaningful words get counted
    words = [word for word in words if word not in STOPWORDS]

    counts = Counter(words)
    top_words[name] = counts.most_common(25)
    print(name, top_words[name])   # top 25 words with their counts

# words in the top 25 of both training sets don't help tell spam apart, so they get dropped
words_train_spam = {word for word, count in top_words["train spam"]}
words_train_not_spam = {word for word, count in top_words["train not spam"]}
shared_words = words_train_spam & words_train_not_spam

spam_words = [(word, count) for word, count in top_words["train spam"] if word not in shared_words]
not_spam_words = [(word, count) for word, count in top_words["train not spam"] if word not in shared_words]

print()
print("dropped (in both)", sorted(shared_words))
print("spam words", spam_words)
print("not spam words", not_spam_words)

spam_word_set = {word for word, count in spam_words}

def is_spam(email):
    # an email is labeled spam if it contains 5 or more different spam words
    words = set(re.findall(r"[a-z0-9]+", email.lower()))
    return len(words & spam_word_set) >= 5

# tests the rule on the training data
df_train = pd.concat([df_train_not_spam, df_train_spam]).dropna(subset=["email"])
predictions = df_train["email"].apply(is_spam).astype(int)
labels = df_train["label"]

true_positives = ((predictions == 1) & (labels == 1)).sum()   # spam caught
false_positives = ((predictions == 1) & (labels == 0)).sum()  # not spam wrongly labeled spam
false_negatives = ((predictions == 0) & (labels == 1)).sum()  # spam missed
true_negatives = ((predictions == 0) & (labels == 0)).sum()   # not spam correctly passed

accuracy = (true_positives + true_negatives) / len(df_train)
precision = true_positives / (true_positives + false_positives)  # of emails labeled spam, how many really are
recall = true_positives / (true_positives + false_negatives)     # of real spam, how much got caught

print()
print("results on training data")
print("spam caught:", true_positives, "| spam missed:", false_negatives)
print("not spam wrongly labeled spam:", false_positives, "| not spam correctly passed:", true_negatives)
print("accuracy:", round(accuracy, 3))
print("precision:", round(precision, 3))
print("recall:", round(recall, 3))