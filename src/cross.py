import models_partc
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np
from numpy import mean
from sklearn.linear_model import LogisticRegression
import utils

# USE THE GIVEN FUNCTION NAME, DO NOT CHANGE IT

# USE THIS RANDOM STATE FOR ALL OF YOUR CROSS VALIDATION TESTS, OR THE TESTS WILL NEVER PASS
RANDOM_STATE = 545510477

#input: training data and corresponding labels
#output: accuracy, auc
def get_acc_auc_kfold(X,Y,k=5):
	#TODO:First get the train indices and test indices for each iteration
	#Then train the classifier accordingly
	#Report the mean accuracy and mean auc of all the folds
	Y = np.asarray(Y).astype(int)
	kf = KFold(n_splits=k, shuffle=False)
	accs, aucs = [], []
	
	for tr_idx, te_idx in kf.split(X): 
		X_tr, X_te = X[tr_idx], X[te_idx]
		y_tr, y_te = Y[tr_idx], Y[te_idx]
		
		clf = LogisticRegression()
		clf.fit(X_tr, y_tr)

		y_pred = clf.predict(X_te)
		accs.append(accuracy_score(y_te, y_pred))
		aucs.append(roc_auc_score(y_te, y_pred)) 
		
	mean_acc = float(np.mean(accs)) if accs else 0.0
	mean_auc = float(np.mean(aucs)) if aucs else 0.0	
	return mean_acc, mean_auc

#input: training data and corresponding labels
#output: accuracy, auc
def get_acc_auc_randomisedCV(X,Y,iterNo=5,test_percent=0.2):
	#TODO: First get the train indices and test indices for each iteration
	#Then train the classifier accordingly
	#Report the mean accuracy and mean auc of all the iterations
	Y = np.asarray(Y).astype(int)
	rs = ShuffleSplit(n_splits=iterNo, test_size=test_percent, random_state=RANDOM_STATE)
	accs, aucs = [], []
	
	for tr_idx, te_idx in rs.split(X):
		X_tr, X_te = X[tr_idx], X[te_idx]
		y_tr, y_te = Y[tr_idx], Y[te_idx]
		
		clf = LogisticRegression()
		clf.fit(X_tr, y_tr)
		
		y_pred = clf.predict(X_te)
		accs.append(accuracy_score(y_te, y_pred))
		aucs.append(roc_auc_score(y_te, y_pred))
			
	mean_acc = float(np.mean(accs)) if accs else 0.0
	mean_auc = float(np.mean(aucs)) if aucs else 0.0
	return mean_acc, mean_auc


def main():
	X,Y = utils.get_data_from_svmlight("../deliverables/features_svmlight.train")
	print("Classifier: Logistic Regression__________")
	acc_k,auc_k = get_acc_auc_kfold(X,Y)
	print(("Average Accuracy in KFold CV: "+str(acc_k)))
	print(("Average AUC in KFold CV: "+str(auc_k)))
	acc_r,auc_r = get_acc_auc_randomisedCV(X,Y)
	print(("Average Accuracy in Randomised CV: "+str(acc_r)))
	print(("Average AUC in Randomised CV: "+str(auc_r)))

if __name__ == "__main__":
	main()

