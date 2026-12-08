class Baseline:
    def __init__(self):
        self.majority_class = None

    def fit(self, X_train, y_train):

        self.majority_class = y_train.value_counts().idxmax()
        return self

    def predict(self, X_test):
        return [self.majority_class] * len(X_test)

    def score(self, X_test, y_test):

        y_pred = self.predict(X_test)

        correct_pred = 0
        for i in range(len(y_test)):
            if y_pred[i] == y_test[i]:
                correct_pred += 1
        return correct_pred / len(y_test)
