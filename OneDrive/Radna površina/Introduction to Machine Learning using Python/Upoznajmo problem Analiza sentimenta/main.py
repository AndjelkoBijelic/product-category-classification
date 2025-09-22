import pandas as pd 
   
# Load the unlabeled dataset(Učitajte neoznačeni skup podataka)
df = pd.read_csv("reviews_unlabeled.csv")
  
# 1. Print dataset shape (rows and columns) (Ispis oblika skupa podataka (redovi i kolone))
print("Dataset shape (rows, columns):", df.shape) 
   
# 2. Check for missing values(Provjerite vrijednosti koje nedostaju)
print("\nMissing values per column:") 
print(df.isna().sum())
 
# 3. Preview a few example reviews (Pregledajte nekoliko primjera recenzija)
print("\nSample reviews:") 
print(df['review'].sample(5, random_state=42))
 
# 4. Calculate average review length in number of words(Izračunajte prosječnu duljinu recenzije u broju riječi)
df['review_length'] = df['review'].astype(str).apply(lambda x: len(x.split())) # review_length(nova kolon)
average_length = df['review_length'].mean() 
print(f"\nAverage review length (in words): {average_length:.2f}")