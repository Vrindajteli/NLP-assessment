# ===============================================
# NewsBot – Headline Classifier for InfoStream
# ===============================================

# Import Libraries
import json
import pandas as pd
import spacy

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------------------------
# 1. Load Dataset from JSON File
# -----------------------------------------------

data = []

with open(r"D:\TOPS_DS\News_Category_Dataset_v3.json", "r") as file:
    for line in file:
        data.append(json.loads(line))

df = pd.DataFrame(data)

# Keep only headline and category
df = df[['headline', 'category']]

print("Total records:", len(df))


# -----------------------------------------------
# 2. Keep Required Categories
# -----------------------------------------------

categories = ["TECH", "ENTERTAINMENT", "POLITICS", "BUSINESS"]

df = df[df['category'].isin(categories)]

print("Filtered Categories:")
print(df['category'].value_counts())


# -----------------------------------------------
# 3. Load spaCy Model
# -----------------------------------------------

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])


# -----------------------------------------------
# 4. Text Preprocessing Function
# -----------------------------------------------

def preprocess(text):

    doc = nlp(text.lower())

    tokens = []

    for token in doc:

        if token.is_stop:
            continue

        if token.is_punct:
            continue

        tokens.append(token.lemma_)

    return " ".join(tokens)


# -----------------------------------------------
# 5. Apply Preprocessing
# -----------------------------------------------

print("\nPreprocessing headlines...")

df['clean_headline'] = df['headline'].apply(preprocess)

print("Preprocessing complete.")


# -----------------------------------------------
# 6. Convert Text to Numeric Vectors
# -----------------------------------------------

vectorizer = CountVectorizer(
    ngram_range=(1,2),     # unigrams + bigrams
    max_features=5000      # limit vocabulary
)

X = vectorizer.fit_transform(df['clean_headline'])
y = df['category']


# -----------------------------------------------
# 7. Train-Test Split (Balanced)
# -----------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -----------------------------------------------
# 8. Train Logistic Regression Model
# -----------------------------------------------

print("\nTraining model...")

model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

print("Model training complete.")


# -----------------------------------------------
# 9. Model Evaluation
# -----------------------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy*100,2), "%")


# -----------------------------------------------
# 10. Prediction Function
# -----------------------------------------------

def predict_category(text):

    clean_text = preprocess(text)

    vector = vectorizer.transform([clean_text])

    prediction = model.predict(vector)[0]

    return prediction


# -----------------------------------------------
# 11. Chatbot Interface
# -----------------------------------------------

def chatbot():

    print("\n==============================")
    print(" Welcome to NewsBot")
    print("==============================")

    print("Type a news headline to classify.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:

        user_input = input("Enter headline: ")

        if user_input.lower() in ["quit", "exit"]:

            print("Goodbye!")
            break

        prediction = predict_category(user_input)

        print("Predicted Category:", prediction)
        print()


# -----------------------------------------------
# 12. Run Chatbot
# -----------------------------------------------

if __name__ == "__main__":

    chatbot()
