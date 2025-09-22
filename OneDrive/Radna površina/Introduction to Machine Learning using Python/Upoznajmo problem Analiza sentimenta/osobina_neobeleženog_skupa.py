import pandas as pd
  
df = pd.read_csv("reviews_labeled.csv")
 
# 1. Print the shape of the dataset (number of rows and columns)(Ispišite oblik skupa podataka (broj redova i kolona)) 
print("Dataset shape (rows, columns):", df.shape)
 
# 2. Check for missing (NaN) values in each column(Provjerite nedostajuće (NaN) vrijednosti u svakom stupcu)
print("\nMissing values per column:\n", df.isna().sum())

# 3. Display distribution of 'sentiment' values (count) (Prikaz distribucije vrijednosti 'raspoloženja' (broj))
print("\nDistribution of 'sentiment' values:\n", df['sentiment'].value_counts())
 
# 4. Display sentiment distribution as percentages (Prikaži distribuciju sentimenta kao postotke)
print("\nSentiment distribution (percentage):\n", df['sentiment'].value_counts(normalize=True) * 100)# prikaz u postotcima(%)radimo tako sto mnozimo sa 100