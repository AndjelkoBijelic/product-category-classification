import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.linear_model import LogisticRegression
# 'pandas' nam pomaže da radimo sa tabelama, baš kao u Excelu, ali kroz Python kod;
# 'TfidfVectorizer' je alatka koja tekst pretvara u brojeve – seti se, računaru je sve broj!
# 'LogisticRegression' je algoritam za učenje – on će naučiti kako da razlikuje pozitivne recenzije od negativnih


# Load the labeled dataset
df = pd.read_csv("reviews_labeled_cleaned.csv")

# X je kolona sa tekstom recenzije – to je ono što će model da koristi kao ulaz.
# y je kolona sa oznakom sentimenta („positive” ili „negative”) – to je „odgovor” koji model treba da nauči da predviđa.
# Separate features and labels
X = df['review'] 
y = df['sentiment']

# Prvo pravimo svoj „vektorizator” (vectorizer) – zamisli ga kao mašinu koja rečenice „prevodi” u niz brojeva.
# fit_transform(X) znači: „Nauči koje reči postoje u celom skupu recenzija i 
# za svaku recenziju izračunaj koliko su te reči važne.” Rezultat (X_tfidf) je velika tabela brojeva – 
# svaka recenzija je sada niz cifara, spreman za algoritam
# Vectorize all input reviews 
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

# Pomoću model.fit(...) zapravo „školujemo” model: pokazujemo mu sve recenzije i njihove oznake. 
# On pokušava da „provali” pravila na osnovu kojih se razlikuju pozitivne i negativne recenzije. 
# To je proces „učenja” iz podataka!
# Train the logistic regression model on the full dataset 
model = LogisticRegression() 
model.fit(X_tfidf, y)

# Ova poruka je kao signal – gotovo je! 
# Model je spreman i sada možeš da ga pitaš šta misli o svakoj novoj recenziji.
print("\nModel is ready.")

# Loop for user input
print("\nModel is ready. Enter a review to classify its sentiment.") 
print("Type 'exit' to quit.\n")

# - Ova while True: petlja pokreće beskonačni ciklus – možeš da uneseš onoliko recenzija koliko želiš.
# -input() ti omogućava da uneseš bilo koji tekst iz konzole. Svaki put kada uneseš recenziju i pritisneš Enter, kod ide dalje.
# - Ako uneseš exit, petlja se zaustavlja i program završava sa radom.
while True:
    user_input = input("Enter a review: ")
    if user_input.lower() == 'exit':
        print("Exiting sentiment classifier.")
        break
    
# Transform user input to match TF–IDF vector format
# 1. Prvo, vectorizer.transform([user_input]) pretvara tvoj tekst u isti onaj numerički (TF–IDF) oblik kakav su imali podaci na kojima je model treniran. 
# (Ključno: model i tvoj unos govore istim jezikom – brojevima!)
# 2. Zatim, model.predict(user_tfidf)[0] koristi model da napravi predikciju – 
# procenjuje da li je recenzija pozitivna ili negativna. Dobijamo odmah jednu od dve moguće etikete.
    user_tfidf = vectorizer.transform([user_input])
    prediction = model.predict(user_tfidf)[0]

# Ovde vidiš rezultat na ekranu! 
# Model ti odmah kaže svoj sud na osnovu svega što je naučio tokom treninga    
    print(f"Predicted sentiment: {prediction}\n")
    
# Zakljucak:
# ovaj test model testira navedeni model(df = pd.read_csv("reviews_labeled_cleaned.csv")),
# ali moze i iz drugih modela da se testira kao npr.revews_unlabeled.csv,
# tako sto pokrenemo ovaj model i pojavi se (dole)Enter a review:,
# i u polje ubacimo reci iz modela revews_unlabeled.csv,
# pritisnemo Enter na tastaturi i kompjuter proceni dali je recenica pozitivna ili negativna.
