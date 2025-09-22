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