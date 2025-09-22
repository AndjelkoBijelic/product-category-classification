import pandas as pd

# Define simple keyword lists( Definirajte jednostavne popise ključnih riječi)
# liste reči: ovde pravimo dve liste reči, koje predstavljaju pozitivan i negativan sentiment;
positive_words = ["great", "excellent", "amazing", "love", "perfect", "good", "fantastic", "happy", "recommend"]
negative_words = ["bad", "terrible", "worst", "broken", "poor", "disappointed", "awful", "hate", "slow"]

def classify_sentiment(text): # funkcija classify_sentiment(text)
    text = str(text).lower()# prvi korak je da sav tekst pretvoriš u mala slova (lower()), da ne propustiš reči zbog velikih slova,
    pos_hits = sum(word in text for word in positive_words) # ova linija broji koliko se bilo koja od pozitivnih reči iz liste nalazi u recenziji,
    neg_hits = sum(word in text for word in negative_words) # isto se radi i za negativne reči,
    
# na kraju, jednostavna logika: ako je broj pozitivnih reči veći ili jednak od broja negativnih – recenzija je positive; u suprotnom je negative.    
    if pos_hits >= neg_hits:
        return "positive"
    else:
        return "negative"
    
# Load labeled dataset(Učitaj označeni skup podataka)
df = pd.read_csv("reviews_labeled_cleaned.csv")

# Apply the classifier(Primijenite klasifikator),ova opcija vraca negativne ili pozitivne
# Ova linija prolazi kroz sve recenzije i na svaku primenjuje našu funkciju, 
# pa tako automatski popunjava novu kolonu predviđenim sentimentom('predicted_sentiment')
df['predicted_sentiment'] = df['review'].apply(classify_sentiment)

# Save the results to a new CSV file(Spremi rezultate u novu CSV datoteku)
# Sada imamo poseban fajl u kom pored svakog originalnog sentimenta stoji i presuda našeg sistema – 
# spremna za poređenje sa pravom vrednošću iz kolone sentiment
df.to_csv("reviews_with_predicted_sentiment.csv", index=False)

# Display sample output in the terminal (only selected columns)(Prikaži primjer izlaza u terminalu (samo odabrani stupci))
print(df[['review', 'sentiment', 'predicted_sentiment']].head(20))   