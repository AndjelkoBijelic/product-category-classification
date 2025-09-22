import pandas as pd  # za učitavanje i obradu podataka
from sklearn.feature_extraction.text import TfidfVectorizer  # za pretvaranje teksta u brojeve
from sklearn.linear_model import LogisticRegression  # klasifikacioni model
from sklearn.model_selection import train_test_split  # za razdvajanje podataka na trening i test skup
import pickle  # za čuvanje modela i vektorizatora

# Učitavanje podataka iz CSV fajla
df = pd.read_csv('messages.csv')

# Prikaz prvih nekoliko redova da proverimo strukturu podataka
print("Prvih 5 redova podataka:")
print(df.head())

# Provera nedostajućih vrednosti
print("\nNedostajuće vrednosti u podacima:")
print(df.isnull().sum())

# Uklanjanje redova sa praznim vrednostima
df.dropna(inplace=True)

# Učitavanje podataka - kategorije u mala slova radi uniformnosti
df["category"] = df["category"].str.lower()

# Standardizacija kategorija - treba biti samo 'spam' ili 'ham'
df["category"].replace({'spam': 'spam', 'ham': 'ham' }, inplace=True)

# Provera unikatnih kategorija
print("\nUnikatne kategorije:", df['category'].unique())

# Definisanje ulaznih i izlaznih podataka
X = df['message']
y = df['category']

# Pretvaranje teksta u numeričke podatke pomoću TfidfVectorizer
vectorizer = TfidfVectorizer()
X_vect = vectorizer.fit_transform(X)

# Podešavanje i treniranje modela
model = LogisticRegression(max_iter=1000)
model.fit(X_vect, y)

with open('spam_model.pkl', 'wb') as f:
    pickle.dump(model, f)
    
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("\nModel i vektorizator su uspešno treningovani i sačuvani.")

# Funkcija za predikciju na osnovu unete poruke
def predict_message(text):
    
    with open('vectorizer.pkl', 'rb') as f:
        loaded_vectorizer = pickle.load(f)
    with open('spam_model.pkl', 'rb') as f:
        loaded_model = pickle.load(f)
        
    # Pretvori tekst u vektorske predstavnike
    text_vect = loaded_vectorizer.transform([text])

    # Predvidi kategoriju
    prediction = loaded_model.predict(text_vect)

    return prediction[0]

# Interaktivni deo: unos poruka i predikcija
print("\nUnesite poruku ili 'quit' za izlaz:")

while True:
    user_input = input("Poruka: ")
    if user_input.lower() == 'quit':
        print("Program zavrsava.")
        break
    
    pred = predict_message(user_input)
    print(f"Poruka je: {pred}")
