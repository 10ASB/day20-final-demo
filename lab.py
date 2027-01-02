"""Export the Day 20 MVTec image-level report to stdout as JSON."""
import json
from scipy.stats import binomtest
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

data = np.load('mvtec_model.npz', allow_pickle=False)
truth, scores = data['truth'], data['scores']
threshold = data['threshold'].item()
if not np.isfinite(threshold) or not np.isfinite(scores).all():
    raise ValueError('Nonfinite scores or threshold in the saved model')
if truth.shape != (83,) or scores.shape != truth.shape or truth.dtype != np.bool_ or truth.sum() != 63:
    raise ValueError('Expected the official test split with 20 good and 63 anomalous images')
labels = scores > threshold
def interval(correct, total):
    bounds = binomtest(int(correct), int(total)).proportion_ci(.95, method='exact')
    return [float(bounds.low), float(bounds.high)]


counts = {'good': 20, 'broken_large': 20, 'broken_small': 22, 'contamination': 21}
expected = {f'test/{group}/{i:03d}.png' for group, count in counts.items() for i in range(count)}
names = data['names'].tolist()
if data['names'].shape != (83,) or set(names) != expected:
    raise ValueError('Expected every official test image exactly once')
groups = np.array([name.split('/')[1] for name in names])
if not np.array_equal(groups != 'good', truth):
    raise ValueError('Saved paths disagree with the ground truth')
breakdown = {}
for name, count in counts.items():
    if name == 'good':
        continue
    detected = labels[groups == name]
    if len(detected) != count:
        raise ValueError(f'Unexpected support for {name}')
    hits = int(detected.sum())
    breakdown[name] = {'support': count, 'detected': hits, 'missed': count-hits,
                       'recall': hits/count, 'recall_ci95': interval(hits, count)}


tn, fp, fn, tp = confusion_matrix(truth, labels, labels=[False, True]).ravel()
# Rank by absolute distance to the decision boundary. Positive margins flag anomalies.
margins = scores - threshold
review = [{'path': names[i], 'margin': float(margins[i]),
           'actual_anomaly': bool(truth[i]), 'predicted_anomaly': bool(labels[i])}
          for i in np.argsort(np.abs(margins), kind='stable')]
# Average precision uses all score thresholds. Its no-skill reference is prevalence.
from sklearn.metrics import average_precision_score
print(json.dumps({
    'anomaly_average_precision': float(average_precision_score(truth, scores)),
    'anomaly_prevalence': float(truth.mean()),
    'score_ranges': {
        group: {'min': float(scores[groups == group].min()),
                'max': float(scores[groups == group].max())}
        for group in counts
    },
    'closest_to_threshold': review[:5],
    'errors': [row for row in review if row['actual_anomaly'] != row['predicted_anomaly']],
    'exact_95_percent_intervals': {
        'accuracy': interval(tn+tp, len(truth)),
        'anomaly_recall': interval(tp, tp+fn),
        'specificity': interval(tn, tn+fp)
    },
    'scope': 'Binomial intervals assume independent examples. Camera and product changes are outside this estimate.',
    'dataset': 'MVTec AD glass bottle',
    'test_size': len(scores),
    'threshold': float(threshold),
    'defect_breakdown': breakdown,
    'matrix_good_first': confusion_matrix(truth, labels).tolist(),
    'roc_auc': float(roc_auc_score(truth, scores)),
    'metrics': classification_report(truth, labels, target_names=['Good','Anomaly'],
                                     output_dict=True, zero_division=0)
}, indent=2))
