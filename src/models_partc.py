import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import *
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score


import utils

# PLEASE USE THE GIVEN FUNCTION NAME, DO NOT CHANGE IT
# USE THIS RANDOM STATE FOR ALL OF THE PREDICTIVE MODELS
# THE TESTS WILL NEVER PASS
RANDOM_STATE = 545510477

#input: X_train, Y_train and X_test
#output: Y_pred
def logistic_regression_pred(X_train, Y_train, X_test):
	#TODO: train a logistic regression classifier using X_train and Y_train. Use this to predict labels of X_test
	#use default params for the classifier	
	clf = LogisticRegression(random_state=RANDOM_STATE)
	clf.fit(X_train, Y_train)
	Y_pred = clf.predict(X_test)
	return Y_pred

#input: X_train, Y_train and X_test
#output: Y_pred
def svm_pred(X_train, Y_train, X_test):
	#TODO:train a SVM classifier using X_train and Y_train. Use this to predict labels of X_test
	#use default params for the classifier
	clf = LinearSVC(random_state=RANDOM_STATE)
	clf.fit(X_train, Y_train)
	Y_pred = clf.predict(X_test)
	return Y_pred

#input: X_train, Y_train and X_test
#output: Y_pred
def decisionTree_pred(X_train, Y_train, X_test):
	#TODO:train a logistic regression classifier using X_train and Y_train. Use this to predict labels of X_test
	#IMPORTANT: use max_depth as 5. Else your test cases might fail.
	clf = DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)
	clf.fit(X_train, Y_train)
	Y_pred = clf.predict(X_test)
	return Y_pred


#input: Y_pred,Y_true
#output: accuracy, auc, precision, recall, f1-score
def classification_metrics(Y_pred, Y_true):
	#TODO: Calculate the above mentioned metrics
	#NOTE: It is important to provide the output in the same order
	Y_true = np.asarray(Y_true).astype(int)
	Y_pred = np.asarray(Y_pred)
	
	try:
		auc = roc_auc_score(Y_true, Y_pred)
	except Exception:
		auc = 0.0

	if Y_pred.dtype.kind in {"f"} and not np.array_equal(np.unique(Y_pred), [0, 1]):
		Y_hat = (Y_pred >= 0.5).astype(int)
	else:
		Y_hat = Y_pred.astype(int)

	acc = accuracy_score(Y_true, Y_hat)
	precision = precision_score(Y_true, Y_hat, zero_division=0)
	recall = recall_score(Y_true, Y_hat, zero_division=0)
	f1score = f1_score(Y_true, Y_hat, zero_division=0)

	return acc, auc, precision, recall, f1score

#input: Name of classifier, predicted labels, actual labels
def display_metrics(classifierName,Y_pred,Y_true):
	print("______________________________________________")
	print(("Classifier: "+classifierName))
	acc, auc_, precision, recall, f1score = classification_metrics(Y_pred,Y_true)
	print(("Accuracy: "+str(acc)))
	print(("AUC: "+str(auc_)))
	print(("Precision: "+str(precision)))
	print(("Recall: "+str(recall)))
	print(("F1-score: "+str(f1score)))
	print("______________________________________________")
	print("")

def main():
	X_train, Y_train = utils.get_data_from_svmlight("../deliverables/features_svmlight.train")
	X_test, Y_test = utils.get_data_from_svmlight("../data/features_svmlight.validate")

	display_metrics("Logistic Regression",logistic_regression_pred(X_train,Y_train,X_test),Y_test)
	display_metrics("SVM",svm_pred(X_train,Y_train,X_test),Y_test)
	display_metrics("Decision Tree",decisionTree_pred(X_train,Y_train,X_test),Y_test)

if __name__ == "__main__":
	main()
	
