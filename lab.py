"""Export the Day 20 MVTec image-level report to stdout as JSON."""
import json
from scipy.stats import binomtest
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

data = np.load('mvtec_model.npz', allow_pickle=False)
truth, scores = data['truth'], data['scores']
labels = scores > data['threshold']
def interval(correct, total):
    bounds = binomtest(int(correct), int(total)).proportion_ci(.95, method='exact')
    return [float(bounds.low), float(bounds.high)]


tn, fp, fn, tp = confusion_matrix(truth, labels, labels=[False, True]).ravel()
print(json.dumps({
    'exact_95_percent_intervals': {
        'accuracy': interval(tn+tp, len(truth)),
        'anomaly_recall': interval(tp, tp+fn),
        'specificity': interval(tn, tn+fp)
    },
    'scope': 'Binomial intervals assume independent examples. Camera and product changes are outside this estimate.',
    'dataset': 'MVTec AD glass bottle',
    'test_size': len(scores),
    'threshold': float(data['threshold']),
    'matrix_good_first': confusion_matrix(truth, labels).tolist(),
    'roc_auc': float(roc_auc_score(truth, scores)),
    'metrics': classification_report(truth, labels, target_names=['Good','Anomaly'],
                                     output_dict=True, zero_division=0)
}, indent=2))
