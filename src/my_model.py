import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.datasets import load_svmlight_file
from sklearn.linear_model import LogisticRegression
import utils

#Note: You can reuse code that you wrote in etl.py and models.py and cross.py over here. It might help.
# PLEASE USE THE GIVEN FUNCTION NAME, DO NOT CHANGE IT

'''
You may generate your own features over here.
Note that for the test data, all events are already filtered such that they fall in the observation window of their respective patients. Thus, if you were to generate features similar to those you constructed in code/etl.py for the test data, all you have to do is aggregate events for each patient.
IMPORTANT: Store your test data features in a file called "test_features.txt" where each line has the
patient_id followed by a space and the corresponding feature in sparse format.
Eg of a line:
60 971:1.000000 988:1.000000 1648:1.000000 1717:1.000000 2798:0.364078 3005:0.367953 3049:0.013514
Here, 60 is the patient id and 971:1.000000 988:1.000000 1648:1.000000 1717:1.000000 2798:0.364078 3005:0.367953 3049:0.013514 is the feature for the patient with id 60.

Save the file as "test_features.txt" and save it inside the folder deliverables

input:
output: X_train,Y_train,X_test
'''
RANDOM_STATE = 545510477


def _aggregate(df: pd.DataFrame) -> pd.DataFrame:

    d = df.copy()
    d = d.dropna(subset=["value"])
    d["prefix"] = d["event_id"].astype(str).str[:3].str.upper()  # 'DIA','DRU','LAB'
    d["prefix4"] = d["event_id"].astype(str).str[:4].str.upper()

    sum_mask = d["prefix4"].isin(["DIAG", "DRUG"]) | d["prefix"].isin(["DIA", "DRU"])
    sum_part = (
        d[sum_mask]
        .groupby(["patient_id", "event_id"])["value"]
        .sum()
        .reset_index(name="agg_value")
    )

    lab_mask = d["prefix"].eq("LAB") | d["prefix4"].eq("LABS")  # just in case
    lab_part = (
        d[lab_mask]
        .groupby(["patient_id", "event_id"])
        .size()
        .reset_index(name="agg_value")
    )

    agg = pd.concat([sum_part, lab_part], ignore_index=True)
    return agg


def my_features():

    train_svml_path = "../deliverables/features_svmlight.train"
    X_train, Y_train = load_svmlight_file(train_svml_path)
    Y_train = Y_train.astype(int)
    train_dim = X_train.shape[1]


    fmap_train = pd.read_csv("../data/train/event_feature_map.csv")
    fmap_train.columns = [c.strip().lower().replace(" ", "_") for c in fmap_train.columns]
    fmap_train = fmap_train[["idx", "event_id"]].drop_duplicates("event_id")
    fmap_train = fmap_train.rename(columns={"idx": "feature_id"})

    tr_filt = pd.read_csv("../deliverables/etl_filtered_events.csv")
    tr_filt.columns = [c.strip().lower().replace(" ", "_") for c in tr_filt.columns]

    tr_agg = _aggregate(tr_filt)  
    tr_agg_mapped = tr_agg.merge(fmap_train, on="event_id", how="inner")

    train_feat_max = (
        tr_agg_mapped.groupby("feature_id")["agg_value"].max().rename("train_feat_max")
    )

    te = pd.read_csv("../data/test/events.csv")
    te.columns = [c.strip().lower().replace(" ", "_") for c in te.columns]
    if "value" not in te.columns:
        te["value"] = np.nan
    te = te.dropna(subset=["value"]).copy()

    te_agg = _aggregate(te)  

    
    fmap_test = pd.read_csv("../data/test/event_feature_map.csv")
    fmap_test.columns = [c.strip().lower().replace(" ", "_") for c in fmap_test.columns]
    fmap_test = fmap_test[["idx", "event_id"]].drop_duplicates("event_id")
    fmap_test = fmap_test.rename(columns={"idx": "feature_id"})

    te_for_file = te_agg.merge(fmap_test, on="event_id", how="inner")[
        ["patient_id", "feature_id", "agg_value"]
    ]
    te_for_file = (
        te_for_file.groupby(["patient_id", "feature_id"])["agg_value"]
        .sum()
        .reset_index()
    )

    test_feat_max_for_file = (
        te_for_file.groupby("feature_id")["agg_value"].max().rename("file_feat_max")
    )
    te_for_file = te_for_file.merge(
        test_feat_max_for_file, on="feature_id", how="left"
    )
    te_for_file["feature_value"] = (
        te_for_file["agg_value"] / te_for_file["file_feat_max"].replace(0, np.nan)
    ).fillna(0.0)

    os.makedirs("../deliverables", exist_ok=True)
    out_txt = "../deliverables/test_features.txt"

    lines = []
    for pid, grp in te_for_file.groupby("patient_id"):
        grp_sorted = grp.sort_values("feature_id")
        feats = [
            f"{int(fid)}:{float(val):.6f}"
            for fid, val in zip(grp_sorted["feature_id"], grp_sorted["feature_value"])
            if float(val) != 0.0
        ]
        line = " ".join([str(int(pid))] + feats)
        lines.append(line)

    lines = [ln + "\n" for ln in sorted(lines, key=lambda s: int(s.split()[0]))]
    with open(out_txt, "w") as f:
        f.writelines(lines)

    te_for_pred = te_agg.merge(fmap_train, on="event_id", how="inner")[
        ["patient_id", "feature_id", "agg_value"]
    ]
    te_for_pred = (
        te_for_pred.groupby(["patient_id", "feature_id"])["agg_value"]
        .sum()
        .reset_index()
    )
    te_for_pred = te_for_pred.merge(
        train_feat_max, on="feature_id", how="left"
    )
    te_for_pred = te_for_pred[te_for_pred["train_feat_max"].notna()].copy()
    te_for_pred["feature_value"] = (
        te_for_pred["agg_value"] / te_for_pred["train_feat_max"].replace(0, np.nan)
    ).fillna(0.0)

    pids_sorted = [int(ln.split()[0]) for ln in lines]
    pid_to_row = {pid: i for i, pid in enumerate(pids_sorted)}

    rows, cols, vals = [], [], []
    for _, r in te_for_pred.iterrows():
        pid = int(r["patient_id"])
        if pid not in pid_to_row:
            continue
        fid = int(r["feature_id"])
        if fid < 0 or fid >= train_dim:
            continue
        rows.append(pid_to_row[pid])
        cols.append(fid)
        vals.append(float(r["feature_value"]))

    X_test = csr_matrix((vals, (rows, cols)), shape=(len(pids_sorted), train_dim), dtype=float)

    return X_train, Y_train, X_test


def my_classifier_predictions(X_train, Y_train, X_test):
    clf = LogisticRegression(
        solver="liblinear",
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train, Y_train)
    y_pred = clf.predict(X_test)
    return y_pred




def main():
	X_train, Y_train, X_test = my_features()
	Y_pred = my_classifier_predictions(X_train,Y_train,X_test)
	utils.generate_submission("../deliverables/test_features.txt",Y_pred)

if __name__ == "__main__":
    main()

	