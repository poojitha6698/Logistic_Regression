from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def evaluate_model(y_test, y_pred):

    print("Accuracy Score:")
    print(accuracy_score(y_test, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("Classification Report:")
    print(classification_report(y_test, y_pred))