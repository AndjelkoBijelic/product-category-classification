# Učitavanje potrebnih biblioteka
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

# Učitavanje skupa podataka
file_path = 'messages.csv'  
df = pd.read_csv(file_path)

# Prikaz prvih nekoliko redova
print("Prvih 5 redova:")
display(df.head())

# Analiza nedostajućih vrednosti
print("Nedostajuće vrednosti po kolonama:")
print(df.isnull().sum())

# Proučavanje kategorija
print("Jedinstvene vrednosti u koloni 'category':")
print(df['category'].unique())

# Preporuke za čišćenje podataka
# Ukloni redove sa NaN vrednostima
df_clean = df.dropna(subset=['message', 'category'])

# Standardizacija kategorija
df_clean['category'] = df_clean['category'].str.lower()

# Ako postoje druge varijante za 'spam' i 'ham', ujedini ih
df_clean['category'] = df_clean['category'].replace({
    'spam': 'spam',
    'ham': 'ham',
    # dodaj ostale varijante ako ih ima
})

# Provera
print("Unikatne vrednosti u kategoriji nakon čišćenja:")
print(df_clean['category'].value_counts())

# Podela na X i y
from sklearn.model_selection import train_test_split
X = df_clean['message']
y = df_clean['category']

# Podela na trening i test skup
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Broj trening poruka: {len(X_train)}")
print(f"Broj test poruka: {len(X_test)}")
