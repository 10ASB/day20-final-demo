"""Export the Day 20 MVTec image-level report to stdout as JSON."""
import json
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

data = np.load('mvtec_model.npz', allow_pickle=False)
truth, scores = data['truth'], data['scores']
labels = scores > data['threshold']
print(json.dumps({
    'dataset': 'MVTec AD glass bottle',
    'test_size': len(scores),
    'threshold': float(data['threshold']),
    'matrix_good_first': confusion_matrix(truth, labels).tolist(),
    'roc_auc': float(roc_auc_score(truth, scores)),
    'metrics': classification_report(truth, labels, target_names=['Good','Anomaly'],
                                     output_dict=True, zero_division=0)
}, indent=2))
