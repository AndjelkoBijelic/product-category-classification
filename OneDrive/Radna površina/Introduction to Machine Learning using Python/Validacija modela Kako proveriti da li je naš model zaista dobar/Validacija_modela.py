import pandas as pd
from sklearn.model_selection import train_test_split

# Load labeled dataset
df = pd.read_csv("reviews_labeled_cleaned.csv")

# # Separate features (X) and labels (y)
X = df["review"] 
y = df["sentiment"]

# Split the data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# Display sizes of the resulting sets
print("Training set size:", len(X_train))
print("Test set size:", len(X_test))

# Display class distribution in the training and test sets
print("Training set class distribution:")
print(y_train.value_counts())
print("Test set class distribution:")
print(y_test.value_counts())

"""
# Šta je ovde važno?

1
test_size=0.2
Šta ovo znači?
Kažemo Pythonu: Uzmi 20% svih podataka za testiranje, a ostalih 80% koristi za treniranje modela.
Zašto 0,2?
Najčešće se koristi između 0,2 i 0,3 za test set. To je dovoljno da se model proveri, a opet ostaje dovoljno podataka za učenje.
Šta ako stavim 0,5?
Pola podataka za test, pola za trening. Model ima manje podataka za učenje, pa može lošije da nauči.
Eksperiment:
Probaj različite vrednosti i vidi kako se menjaju veličine setova!

1
random_state=42
Šta ovo znači?
To se odnosi na seed za generator slučajnih brojeva.
Kada delimo podatke slučajno, svako pokretanje koda može dati drugu podelu.
Zašto 42?
Svaki put kada pokreneš kod, podela će biti ista. To je važno zbog ponovljivosti – svi polaznici kursa (ili članovi tima) dobijaju isti rezultat i mogu lako da porede rezultate.
Možemo li da stavimo bilo koji broj?
Da, bilo koji broj je u redu – bitno je samo da, ako hoćeš istu podelu, koristiš isti broj svaki put.

1
stratify=y
Šta ovo znači?
Ovo obezbeđuje da raspodela klasa (npr. broj pozitivnih i negativnih recenzija) bude ista i u trening i u test setu, kao što je bila u originalnom skupu.
Zašto je to važno?
Ako u test setu slučajno ostane samo par primera jedne klase, testiranje neće biti pošteno (recimo, model nauči samo pozitivne primere, a negativnih skoro da ni nema za test).
Šta ako izostavimo stratify?
Može da se desi da dobijemo iskrivljenu podelu – u jednom setu mnogo više pozitivnih, u drugom mnogo više negativnih.
To može pogrešno prikazati koliko model zaista zna.
Eksperiment:
Probaj da izostaviš stratify=y i uporedi raspodelu klasa u setovima!
"""