# bch
Implementation of Baker-Campbell-Hausdorff series in SymPy, following [0810.2656](https://arxiv.org/abs/0810.2656)

## Usage

This library implements two versions of the BCH series:

- `bch.bch(X, Y, n)`: Standard form `log(exp(X)*exp(Y))` up to `n` nested commutators.
- `bch.sbch(X, Y, n)`: Symmetric form `log(exp(X/2)*exp(Y)*exp(X/2))` up to `n` nested commutators.

The matrices `X` and `Y` can be provided with the following types:

- `sympy.Matrix`, which requires the elements of the matrices.
```python
import sympy as sp
import bch

sigma_x = sp.Matrix([[0, 1],[1,0]])
sigma_y = sp.Matrix([[0, -sp.I],[sp.I,0]])

Z = bch.bch(sigma_x, sigma_y, 5)
```
- `sympy.MatrixSymbol`, where only the dimension of the matrices must be specified
```python
import sympy as sp
import bch

X = sp.MatrixSymbol('X', 3, 3)
Y = sp.MatrixSymbol('Y', 3, 3)

Z = bch.bch(X, Y, 5)
```
- `sp.Symbol`, which should be created with the `commutative=False` assumption
```python
import sympy as sp
import bch

X = sp.Symbol('X', commutative=False)
Y = sp.MatrixSymbol('Y', commutative=False)

Z = bch.bch(X, Y, 5)
```

When using `sp.MatrixSymbol` or `sp.Symbol`, the result contains each nested commutator is stored in its own symbol, for better display. In order to retrieve the full expression using the original matrices `X` and `Y`, the function `bch.expand_commutators()` must be used.
```python
import sympy as sp
import bch

X = sp.Symbol('X', commutative=False)
Y = sp.MatrixSymbol('Y', commutative=False)

Z = expand_commutators(bch.bch(X, Y, 5))
```

The commutator symbols implement only a very limited set of simplifications (`[X,X] = 0`, `[X,0] = [0,X]=0`, `[X,I]=[I,X]=0`)