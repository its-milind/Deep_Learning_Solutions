# Linear Regression Prediction

Advanced | problemset | classical-ml | linear-regression

Compute the predictions of a linear model: $\hat y=Xw+b$, where `X` is an $n\times d$ matrix, `w` a length-$d$ weight vector and `b` a scalar bias.

Implement `solve(X, w, b)`.

**Returns.** Return a NumPy array of $n$ predictions.

### Examples

**Example 1**

Input:

```python
solve([[1.0, 2.0], [3.0, 4.0]], [1.0, 1.0], 0.0)
```

Output:

```text
[3.0, 7.0]
```

**Example 2**

Input:

```python
solve([[1.0], [2.0], [3.0]], [2.0], 1.0)
```

Output:

```text
[3.0, 5.0, 7.0]
```
