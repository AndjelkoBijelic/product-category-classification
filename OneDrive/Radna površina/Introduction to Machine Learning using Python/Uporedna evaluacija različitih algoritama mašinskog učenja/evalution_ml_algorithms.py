from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import pandas as pd
 
# Load dataset
df = pd.read_csv("reviews_labeled_cleaned.csv")
X = df["review"]# ulazni podaci
y = df["sentiment"]# izlazni podaci
 
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
 
# TF-IDF vectorization
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 1.nastavak

# Initialize models(ovde imamo vise modela (cetri modela) kojecemo uporediti,koji je bolji)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Decision Tree": DecisionTreeClassifier(),
    "Support Vector Machine": LinearSVC()
}
 
# Train, predict, and evaluate
for name, model in models.items():
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
    print(f"\n{name} - Classification Report:")
    print(classification_report(y_test, y_pred))

"""
Prođimo zajedno još jednom šta se ovde dešava. 

Učitavanje podataka
Prvo, podaci sa recenzijama i etiketama se učitavaju iz CSV fajla u pandas DataFrame.
Napomena: I u R-u ste koristili sličan princip sa csv – samo što je ovde rad sa DataFrameovima još fleksibilniji.

Podela na trening i test skup
Koristimo funkciju train_test_split iz scikit-learna da nasumično podelimo podatke.
test_size=0.2 znači da će 20% ići za test, a ostatak za trening – klasičan odnos u ML-u.
random_state=42 garantuje ponovljivost – svaki put ćete dobiti istu podelu.
stratify=y osigurava da proporcija klasa ostane ista u oba skupa (veoma važno kod neuravnoteženih podataka).

Vektorizacija (pretvaranje teksta u brojeve)
Pomoću TfidfVectorizera, svaki tekst recenzije postaje niz brojeva, gde svaki broj predstavlja važnost određene reči u toj recenziji (uzimajući u obzir ceo korpus).
fit_transform se koristi na trening skupu – model uči vokabular i računa TF–IDF vrednosti.
transform na test skupu – koristi naučeni vokabular, tako da poređenje ostaje fer.

objasnjenje za 1.nastavak:
Šta se ovde dešava, korak po korak? 

Definisanje modela
U rečniku models nabrajamo četiri popularna algoritma.

Logistička regresija (klasična baza za tekst klasifikaciju)
Naivni Bayes (često najbolji za tekst, radi brzo)
Decision Tree (stablo odlučivanja, lako se tumači)
SVM (često odličan za manje skupove i kompleksne odnose)

Trening i evaluacija
Svim modelima dajemo isti trening skup (vektorisan tekst, iste oznake).
Svi testirani na istom test skupu – tako nema favorizovanja!
Za svaki model ispisujemo classification report, koji prikazuje accuracy, precision, recall i F1 za svaku klasu.

"""