# code copied and adapted from Scidocs repo https://github.com/allenai/scidocs/blob/master/scidocs/classification.py
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import LinearSVC


np.random.seed(1)

def load_embeddings_from_jsonl(embeddings_path):
    """Load embeddings from a jsonl file.
    The file must have one embedding per line in JSON format.
    It must have two keys per line: `paper_id` and `embedding`

    Arguments:
        embeddings_path -- path to the embeddings file

    Returns:
        embeddings -- a dictionary where each key is the paper id
                                   and the value is a numpy array 
    """
    embeddings = {}
    with open(embeddings_path, 'r') as f:
        for line in tqdm(f, desc='reading embeddings from file...'):
            line_json = json.loads(line)
            embeddings[line_json['paper_id']] = np.array(line_json['embedding'])
    return embeddings

def get_mag_mesh_metrics(data_paths, embeddings_path=None, val_or_test='test', n_jobs=1):
    """Run MAG and MeSH tasks.

    Arguments:
        data_paths {scidocs.paths.DataPaths} -- A DataPaths objects that points to 
                                                all of the SciDocs files

    Keyword Arguments:
        embeddings_path {str} -- Path to the embeddings jsonl (default: {None})
        val_or_test {str} -- Whether to return metrics on validation set (to tune hyperparams)
                             or the test set (what's reported in SPECTER paper)

    Returns:
        metrics {dict} -- F1 score for both tasks.
    """
    assert val_or_test in ('val', 'test'), "The val_or_test parameter must be one of 'val' or 'test'"
    
    print('Loading MAG/MeSH embeddings...')
    embeddings = load_embeddings_from_jsonl(embeddings_path)

    print('Running the MAG task...')
    X, y = get_X_y_for_classification(embeddings, data_paths['train_mag'], data_paths['val_mag'], data_paths['test_mag'])
    mag_f1 = classify(X['train'], y['train'], X[val_or_test], y[val_or_test], n_jobs=n_jobs)
    
    print('Running the MeSH task...')
    X, y = get_X_y_for_classification(embeddings, data_paths['train_mesh'], data_paths['val_mesh'], data_paths['test_mesh'])
    mesh_f1 = classify(X['train'], y['train'], X[val_or_test], y[val_or_test], n_jobs=n_jobs)

    return {'mag': {'f1': mag_f1}, 'mesh': {'f1': mesh_f1}}


def classify(X_train, y_train, X_test, y_test, n_jobs=1):
    """
    Simple classification methods using sklearn framework.
    Selection of C happens inside of X_train, y_train via
    cross-validation. 
    
    Arguments:
        X_train, y_train -- training data
        X_test, y_test -- test data to evaluate on (can also be validation data)

    Returns: 
        F1 on X_test, y_test (out of 100), rounded to two decimal places
    """
    print(f"classes: {len(np.unique(y_train))}")
    estimator = LinearSVC(loss='squared_hinge', random_state=42, dual=False)
    Cs = np.logspace(-4, 2, 7)
    svm = GridSearchCV(estimator=estimator, cv=3, param_grid={'C': Cs}, verbose=1, n_jobs=n_jobs)
    svm.fit(X_train, y_train)
    preds = svm.predict(X_test)
    return np.round(100 * f1_score(y_test, preds, average='macro'), 2)


def get_X_y_for_classification(embeddings, train_path, val_path, test_path):
    """
    Given the directory with train/test/val files for mesh classification
        and embeddings, return data as X, y pair
        
    Arguments:
        embeddings: embedding dict
        mesh_dir: directory where the mesh ids/labels are stored
        dim: dimensionality of embeddings

    Returns:
        X, y: dictionaries of training X and training y
              with keys: 'train', 'val', 'test'
    """
    dim = len(next(iter(embeddings.values())))
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)
    X = defaultdict(list)
    y = defaultdict(list)
    for dataset_name, dataset in zip(['train', 'val', 'test'], [train, val, test]):
        missing = sum(1 for s2id, _ in dataset.values if s2id not in embeddings)
        print(f"{dataset_name}: {missing}/{len(dataset)} papers missing embeddings")
        for s2id, class_label in dataset.values:
            if s2id not in embeddings:
                X[dataset_name].append(np.zeros(dim))
            else:
                X[dataset_name].append(embeddings[s2id])
            y[dataset_name].append(class_label)
        X[dataset_name] = np.array(X[dataset_name])
        y[dataset_name] = np.array(y[dataset_name])
    return X, y


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings-path", default="data/embeddings/specter.jsonl")
    parser.add_argument("--n-jobs", type=int, default=12)
    args = parser.parse_args()

    data_paths = {
        "train_mag": "data/scidocs/mag/train.csv",
        "val_mag": "data/scidocs/mag/val.csv",
        "test_mag": "data/scidocs/mag/test.csv",
        "train_mesh": "data/scidocs/mesh/train.csv",
        "val_mesh": "data/scidocs/mesh/val.csv",
        "test_mesh": "data/scidocs/mesh/test.csv"
    }
    results = get_mag_mesh_metrics(data_paths=data_paths, embeddings_path=args.embeddings_path, n_jobs=args.n_jobs)
    print(results)

if __name__ == "__main__":
    run()
