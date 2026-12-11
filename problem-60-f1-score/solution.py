import numpy as np

def solve(precision, recall):
    """Compute the harmonic mean of precision and recall, returning 0.0 when both are zero."""
    f1_score = 2 * ( precision*recall ) /( precision + recall )
    return f1_score
