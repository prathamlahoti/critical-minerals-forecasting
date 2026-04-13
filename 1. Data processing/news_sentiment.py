import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from nltk.tokenize import word_tokenize
from textblob import TextBlob

df = pd.read_excel('china daily.xlsx') # the scarped news data
df['date'] = pd.to_datetime(df['date'])
duplicates = df.duplicated() # remove duplication
df_cleaned = df.drop_duplicates().reset_index(drop=True)

# word frequency analysis
def load_stopwords(stopwords_file):
    with open(stopwords_file, 'r') as f:
        stopwords = set(f.read().splitlines())
    return stopwords

def calculate_frequency(text, stopwords):
    tokens = word_tokenize(text)
    filtered_tokens = [word for word in tokens if word.lower() not in stopwords and word.isalpha()]
    frequency = Counter(filtered_tokens)
    return frequency

custom_stopwords = load_stopwords('stopwords.txt')
title_freq = calculate_frequency(' '.join(df_cleaned['title'].dropna().tolist()), custom_stopwords)
title_wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(title_freq) # generate wordcloud graph
plt.figure(figsize=(8, 8))
plt.imshow(title_wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Title Word Cloud')
plt.show()

# sentiment scores
df_cleaned['title-polar'] = 0
for i in range(len(df_cleaned)):
    blob = TextBlob(df_cleaned['title'].iloc[i]) 
    df_cleaned['title-polar'].iloc[i] = blob.sentiment.polarity

# take the daily average of the sentiment scores
df_cleaned = df_cleaned.sort_values(by='date').reset_index(drop=True)
df_cleaned['adjusted_time'] = df_cleaned['date'].dt.date
df_cleaned['adjusted_time'] = pd.to_datetime(df_cleaned['adjusted_time'])
mask = (df_cleaned['date'].dt.hour >= 15) & (df_cleaned['date'].dt.minute >= 0)
for i in range(len(df_cleaned)):
    if mask[i]:
        first_date = df_cleaned.iloc[i]['adjusted_time']
        first_different_date_index = df_cleaned[i:][(df_cleaned['adjusted_time'] != first_date)].index[0]
        df_cleaned['adjusted_time'].iloc[i] = df_cleaned['adjusted_time'][first_different_date_index]