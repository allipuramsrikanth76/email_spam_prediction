import pickle


# Load the trained model
try:
    with open('spam_classifier_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    print("Model imported successfully")
    print(type(model))
except Exception as e:
    print("Error loading model:", e)


try:
    with open('spam_classifier_vectorizer.pkl', 'rb') as vectorizer_file:
        vectorizer= pickle.load(vectorizer_file)
    print("Model Loaded successfully")
    print(type(model))
except Exception as e:
    print("Error loading the model:", e)

def predict_spam(message):
    # Transform the input messag using the loaded vectorizer
    message_vector = vectorizer.transform([message])

    # predict using the loaded model
    prediction = model.predict(message_vector)

    # Return the result
    if prediction[0] == 1:
        return "The message is SPAM"
    else:
        return "The message is HAM"


message = input("Enter a message to classify: ")
result = predict_spam(message)
print(result)


