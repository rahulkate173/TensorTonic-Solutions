import math
import numpy as np 
def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)

    n_samples = X_train.shape[0]
    n_test = X_test.shape[0]
    classes = np.unique(y_train)

    log_posteriors = np.zeros((n_test,len(classes)))
    for idx , c in enumerate(classes):
        X_c = X_train[y_train==c]
        prior = X_c.shape[0] / n_samples
        mean = np.mean(X_c,axis=0)
        var = np.var(X_c,axis=0)+1e-9
        log_likelihood = -0.2 * np.log(2 * np.pi * var) - ((X_test-mean)**2) / (2*var)
        log_posteriors[:,idx] = np.log(prior) + np.sum(log_likelihood,axis=1)

    best_class_indices = np.argmax(log_posteriors,axis=1)
    predictions = classes[best_class_indices]
    return predictions.tolist()