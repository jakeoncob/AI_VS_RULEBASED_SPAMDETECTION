import pandas as pd
import numpy as np

df = pd.read_csv("spam_or_not_spam.csv.zip")








# gives first %70 of not spam data to train
df_train_not_spam = df.iloc[0:1749]
#gives last %30 of not spam data to test
df_test_not_spam = df.iloc[1749:2499]
# gives first %70 of spam data to train
df_train_spam = df.iloc[2500:2850]
#gives last %30 of not spam data to test
df_test_spam = df.iloc[2850:3000]

