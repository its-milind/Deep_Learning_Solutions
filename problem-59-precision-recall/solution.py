import numpy as np


def solve(y, pred):
    """Implement Precision Recall from the mathematical contract in README.md."""
    y = np.asarray(y)
    prediction = np.asarray(pred)
    tp = np.sum(( y == 1 ) & ( prediction == 1))
    fp = np.sum(( y == 0 ) & ( prediction == 1 ))
    tn = np.sum(( y == 0 ) & ( prediction == 0))
    fn = np.sum(( y == 1 ) & ( prediction == 0))
    
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    
    return (precision , recall)
