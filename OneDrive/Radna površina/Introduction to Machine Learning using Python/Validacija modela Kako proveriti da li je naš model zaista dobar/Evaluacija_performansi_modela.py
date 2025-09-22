from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("reviews_labeled_cleaned.csv")

X = df["review"]
y = df["sentiment"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
 
# TF-IDF vectorization
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train logistic regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Predict on test set
y_pred = model.predict(X_test_tfidf)

# Evaluate
# ovoje ukljuceno sve gore na pocetku(from sklearn.metrics import accuracy_score, classification_report, confusion_matrix)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# kasniji dodatak(objasnjenje dole)
cm = confusion_matrix(y_test, y_pred, labels=["negative", "positive"])

disp  = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot()
plt.show()

"""
Ključne stvari koje treba da razumemo

test_size=0.2: 20% podataka ide za test, ostalo za trening – kao i u R-u, ali sada možemo lako da promenimo proporciju.
random_state=42: Uvek dobijamo istu podelu ako pokrećemo kod više puta – to je važno za ponovljivost rezultata.
stratify=y: Vodi računa o tome da pozitivne i negativne recenzije budu ravnomerno raspoređene – da ne bismo slučajno imali pristrasan test skup.
TF-IDF vektorizacija: Sada radimo na trening skupu (fit_transform), a za test skup samo transformišemo (ne učimo nove reči iz test skupa!).
Treniramo model samo na trening skupu, test podatke model ne sme da vidi pre nego što pređemo na proveravanje performansi.
Evaluacija: Računamo i prikazujemo performanse modela korišćenjem različitih metrika:
dobijamo tačnost (accuracy) – procenat tačnih predikcija;
detaljan izveštaj o klasifikaciji (classification report) – koji uključuje preciznost (precision), odziv (recall), i f1-score;
matrica konfuzije (confusion matrix) prikazuje stvarne vs. predviđene vrednosti po klasama (mnogo dublje nego što smo išli u R-u).

Dodatak kodu:
Evo šta smo dodali u naš postojeći kod (onaj u kome smo već obavili evaluaciju performansi modela).

Uključili smo sledeće elemente(gore na vrhu):
ConfusionMatrixDisplay – klasa koja omogućava prikaz matrice na grafiku;
matplotlib.pyplot – nama dobro poznata biblioteka za sve što crtamo u Pythonu.

Kreirali smo matricu zabune korišćenjem funkcije confusion_matrix, ali umesto da je direktno prikažemo unutar terminala, sačuvali smo je unutar promenljive cm.
Kreirali smo objekat tipa ConfusionMatrixDisplay za prikaz matrice i njemu prosledili matricu u numeričkom obliku i nazive klasa koje će biti prikazane na grafiku.
Nacrtali smo grafik sa matricom zabune, pozivanjem metoda plot() i show().

Objasnjenje za grafikon:

Na grafiku, naša matrica zabune ima jasno obeležene ose i pojedinačne redove i kolone.

Redovi su stvarne klase (odgovori iz test skupa).
Kolone su predviđene klase (odgovori modela).
Boje pokazuju koliko često se svaka kombinacija javlja – što tamnije, to ređe; što svetlije, to češće.

Objasnjenje za grafikon:
Evo kako možemo da protumačimo ono što vidimo na slici u kontekstu brojanja pozitivnih i negativnih recenzija.

Gornji red (negative):
1091 puta je model tačno pogodio negativne recenzije;
27 puta je model pogrešno označio negativnu recenziju kao pozitivnu;
ukupno negativnih recenzija: 1091 + 27 = 1118.

Donji red (positive):
72 puta je model pogrešno označio pozitivnu recenziju kao negativnu;
1092 puta je model tačno pogodio pozitivnu recenziju;
ukupno pozitivnih recenzija: 72 + 1092 = 1164.

rucno izracunavanje preciznosti:
U našem modelu za negativnu klasu, izračunavanje preciznosti korišćenjem matrice zabune bi izgledalo ovako:

model je 1091 puta tačno rekao negativno;
ukupno je 1091 + 72 = 1163 puta dao predikciju negativno;
preciznost = 1091 / 1163 ≈ 0,94.

Proces izračunavanja odziva za negativnu klasu korišćenjem matrice zabune u našem slučaju bi izgledao ovako:

model je 1091 puta tačno rekao negativno;
stvarno negativnih: 1091 (tačno predviđenih) + 27 (pogrešno označenih kao pozitivne) = 1118;
odziv = 1091 / 1118 ≈ 0,98
"""