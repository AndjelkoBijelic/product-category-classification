# Prvo uvozimo pandas za rad sa tabelarnim podacima i TfidfVectorizer za pretvaranje teksta u brojeve; 
# imamo tri različita algoritma: 
# Logistic Regression, Naive Bayes i Decision Tree.
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier

# Load labeled dataset 
# Učitavamo svoj dataset (reviews_labeled_cleaned.csv).
# X su tekstualne recenzije (ulazni podaci).
# y su oznake sentimenta (cilj koji model treba da nauči: „positive” ili „negative”).
df = pd.read_csv("reviews_labeled_cleaned.csv")
X = df['review'] # ulazni podaci
y = df['sentiment'] # izlazni podaci

# Convert text to TF-IDF 
# Pripremamo tekstualne podatke tako što ih vektorizujemo (pretvaramo tekst u brojeve).
# fit_transform(X) kreira numeričku matricu spremnu za algoritme.
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

# Train different algorithms on the same data
# Pravimo rečnik models sa tri različita algoritma, svaki pod svojim imenom.
# Zašto ovo radimo u rečniku? Zato što kasnije možemo lako da prolazimo kroz sve modele u petlji, bez ponavljanja koda!
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Decision Tree": DecisionTreeClassifier()
}
# Pravimo prazan rečnik trained_models za naše istrenirane modele.
# U for petlji prolazimo kroz sve algoritme iz models.
# Svaki model treniramo istim podacima: fit(X_tfidf, y).
# Model stavljamo u trained_models pod odgovarajućim imenom.
trained_models = {}
for name, model in models.items():
    model.fit(X_tfidf, y)
    trained_models[name] = model
 
# Na kraju samo javljamo korisniku da su svi modeli spremni!
# print("\nModels are trained.")

# Interactive testing
# Ove poruke su za korisnika, da zna da može slobodno da unosi recenzije i 
# da upiše exit kad želi da završi.
print("\nModels are trained. Type a review to classify it.")
print("Type 'exit' to stop.\n")

# Ovde krećemo sa beskonačnom petljom (while True:). Kod stalno traži da unesemo novu recenziju.
# Ako upišemo „exit”, petlja se prekida i program se završava
while True:
    user_input = input("Enter a review: ")
    if user_input.lower() == 'exit':
        print("Exiting.")
        break

# Svaka recenzija se najpre pretvori u numerički vektor (TF–IDF). 
# To znači da je u istom obliku kao podaci na kojima su modeli trenirani. 
# Bez ove transformacije, modeli ne bi prepoznali nove podatke.    
    user_tfidf = vectorizer.transform([user_input])

#Ova petlja je srce koda. Za svaki model koji smo trenirali (Logistic Regression, Naive Bayes, Decision Tree):
# - šaljemo TF–IDF vektor;
# - model „razmišlja” i daje svoju predikciju („positive” ili „negative”);
# - rezultat štampamo pored imena modela.    
    for name, model in trained_models.items():
        prediction = model.predict(user_tfidf)[0]
        print(f"{name} → {prediction}")

# Crta ("-" * 40) je tu da vizualno odvoji rezultate svake recenzije – da ne bude konfuzije 
    print("-" * 40)
    
# Evo recenzija kojima ćemo ispitati kako funkcionišu naši modeli(ove dole reci unosimo i proveravamo):

# Simple, fast, but feels cheap.
# I hate how it looks but it performs well.