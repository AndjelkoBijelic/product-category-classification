from sklearn.feature_extraction.text import CountVectorizer

# Mini dataset of sample reviews(Mini skup uzoraka recenzija)
corpus = [
    "I love this product",
    "This product is not good",
    "Absolutely fantastic experience",
    "Terrible, I hate it",
    "Not great, not terrible"
]

# Create and fit the vectorizer(Izradite i prilagodite vektorizator)
# CountVectorizer
# Ovo je BoW alat iz scikit-learn-a koji prati sve reči i pravi rečnik (vokabular). On automatski:
# -pronađe sve različite reči u korpusu;
# -napravi rečnik (vokabular);
# -za svaku recenziju napravi vektor sa brojevima koji pokazuju koliko puta se koja reč pojavila.
bow_vectorizer = CountVectorizer()
X_bow = bow_vectorizer.fit_transform(corpus)

# Show feature names (vocabulary)(Prikaži nazive značajki (vokabular))
# Metoda 'get_feature_names_out()' prikazuje koje su reči ušle u rečnik.
print("Vocabulary:", bow_vectorizer.get_feature_names_out())
 
# Convert sparse matrix to array for readability(Pretvori rijetku matricu u niz radi čitljivosti)
# X_bow.toarray() daje preglednu matricu (tzv. document-term matricu) – red je recenzija, 
# kolona je reč iz rečnika, a broj označava koliko puta je reč prisutna u toj recenziji. 
print("\nBoW Matrix (Document-Term Matrix):\n", X_bow.toarray())