import pandas as pd
 
# Step 1: Load the labeled dataset (Korak 1: Učitajte označeni skup podataka)
df = pd.read_csv("reviews_labeled.csv")
 
# Step 2: Drop rows with missing values (Korak 2: Izbacite retke s nedostajućim vrijednostima)
df = df.dropna()
 
# Step 3: Standardize sentiment column to lowercase (Step 3: Standardize sentiment column to lowercase)
df['sentiment'] = df['sentiment'].str.strip().str.lower()# str.lower()- ona pretvara u mala 

# Optional: Check unique values to confirm (Neobavezno: Provjerite jedinstvene vrijednosti za potvrdu)
print("Unique sentiment values after standardization:", df['sentiment'].unique())
 
# Step 4: Save the cleaned dataset (Korak 4: Spremite očišćeni skup podataka)
df.to_csv("reviews_labeled_cleaned.csv", index=False)# ova nareba pravi novi fajl(reviews_labeled_cleaned.csv)