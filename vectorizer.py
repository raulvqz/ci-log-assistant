from sklearn.feature_extraction.text import TfidfVectorizer
from dataset import train, test

vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(train["log"])
X_test = vectorizer.transform(test["log"])

y_train = train["category"]
y_test = test["category"]


if __name__ == "__main__":

    print("Dimensiones de entrenamiento:")
    print(X_train.shape)

    print("\nDimensiones de prueba:")
    print(X_test.shape)

    print("\nVocabulario:")
    print(vectorizer.get_feature_names_out())

    print("\nPrimer log:")
    print(train["log"].iloc[0])

    print("\nVector del primer log:")
    print(X_train[0].toarray())