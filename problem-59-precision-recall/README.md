# Precision Recall

Advanced | problemset | classical-ml | metrics

Compute precision and recall of binary predictions. Labels and predictions are 0/1 arrays of equal length; the positive class is `1`.

Implement `solve(y,pred)`.

**Returns.** Return a tuple `(precision, recall)`. Precision is $0.0$ if nothing was predicted positive, and recall is $0.0$ if there are no actual positives.

### Examples

**Example 1**

Input:

```python
solve([0, 1, 1, 0], [0, 1, 0, 1])
```

Output:

```text
(0.5, 0.5)
```

**Example 2**

Input:

```python
solve([1, 1, 0, 0], [0, 0, 0, 0])
```

Output:

```text
(0.0, 0.0)
```
