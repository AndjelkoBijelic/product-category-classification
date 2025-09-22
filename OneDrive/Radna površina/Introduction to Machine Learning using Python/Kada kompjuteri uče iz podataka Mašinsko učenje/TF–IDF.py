from sklearn.feature_extraction.text import TfidfVectorizer 
  
# Mini dataset of sample reviews
corpus = [
    "I love this product",
    "This product is not good",
    "Absolutely fantastic experience",
    "Terrible, I hate it",
    "Not great, not terrible"
]
 
# Create and fit the TF–IDF vectorizer(Kreirajte i prilagodite TF-IDF vektorizator)
# Ovde pravimo TF–IDF vektorizator koji će izračunavati važnost svake reči u odnosu na sve recenzije.
# fit_transform znači:
# - prvo se uči koje sve reči postoje u korpusu (pravi se rečnik);
# - a zatim se svaka recenzija pretvara u vektor brojeva (TF–IDF vrednosti za svaku reč).
tfidf_vectorizer = TfidfVectorizer()
X_tfidf = tfidf_vectorizer.fit_transform(corpus)
 
# Show feature names(Prikaži nazive značajki)
# Prikazujemo sve reči koje naš model zna – ovo su kolone u našoj TF–IDF matrici.
print("Vocabulary:", tfidf_vectorizer.get_feature_names_out())
 
# Convert to array and print(Pretvori u niz i ispiši)
# Na kraju, štampamo celu matricu.
print("\nTF–IDF Matrix:\n", X_tfidf.toarray())
 