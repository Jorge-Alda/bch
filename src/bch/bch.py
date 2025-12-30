from sympy.matrices.expressions.matexpr import MatrixSymbol
import sympy as sp
import polars as pl
import os

comm = lambda x, y: x*y - y*x

class Commutator(sp.Symbol):
    def __new__(cls, A: sp.Expr, B: sp.Expr):
        if A == B or A.is_zero or B.is_zero:
            obj = sp.S(0)
        else:
            obj = sp.Symbol.__new__(cls, f'[{str(A)},{str(B)}]', commutative=False)
            obj.A = A
            obj.B = B
        return obj

class CommutatorM(sp.MatrixSymbol):
    def __new__(cls, A: sp.MatrixExpr, B: sp.MatrixExpr):
        if A.shape[0] != A.shape[1]:
            raise ValueError(f'The matrix {str(A)} is not square!')
        if B.shape[0] != B.shape[1]:
            raise ValueError(f'The matrix {str(B)} is not square!')
        if A.shape != B.shape:
            raise ValueError('Matrices with different shapes!')
        
        if A == B or A.is_ZeroMatrix or B.is_ZeroMatrix or A.is_Identity or B.is_Identity:
            obj = sp.ZeroMatrix(*A.shape)
        else:
            obj = sp.MatrixSymbol.__new__(cls, f'[{str(A)},{str(B)}]', *A.shape)
            obj.A = A
            obj.B = B
        return obj

    #@property
    #def A(self):
    #    return self._A

    #@property
    #def B(self):
    #    return self._B
    
    def doit(self, **hints):
        # Don't try to reconstruct, just return self
        return self

    def _eval_trace(self):
        return sp.S(0)

def bch(A: sp.Expr, B: sp.Expr, n: int) -> sp.Expr:
    '''
    log(exp(A) * exp(B))
    Baker-Campbell-Hausdorff expansion
    '''
    if n > 20:
        raise NotImplementedError("Only expansion up to order 20 is available")
    if isinstance(A, sp.Matrix) and isinstance(B, sp.Matrix):
        commutator = comm
    elif isinstance(A, sp.MatrixExpr) and isinstance(B, sp.MatrixExpr):
        commutator = CommutatorM
    elif isinstance(A, sp.Symbol) and isinstance(B, sp.Symbol) and not A.is_commutative and not B.is_commutative:
        commutator = Commutator
    else:
        raise TypeError(f'The two matrices must have the same type and be Matrix, MatrixSymbol or non-commutative Symbol.\nThe first matrix is of type {type(A)} and the second matrix is of type {type(B)}.')
    currdir = os.path.dirname(__file__)
    file = os.path.join(currdir, 'bchLyndon20.csv')
    df = pl.read_csv(file, schema_overrides={'den':pl.UInt128, 'i':pl.UInt32, 'j':pl.UInt32, 'k':pl.UInt32, 'dim': pl.UInt8}).filter(pl.col('dim') <= n)
    basis = [0, A, B]
    result = A + B
    for i in range(3, len(df)):
        basis.append(commutator(basis[df[i, 'j']], basis[df[i, 'k']]) )
        if df[i, 'num'] != 0:
            result += sp.Rational(df[i, 'num'], df[i, 'den']) * basis[-1]
    return result

def sbch(A: sp.Expr, B: sp.Expr, n: int) -> sp.Expr:
    '''
    log(exp(A/2) * exp(B) * exp(A/2))
    Symmetric Baker-Campbell-Hausdorff expansion
    '''
    if n > 20:
        raise NotImplementedError("Only expansion up to order 20 is available")
    elif n == 20:
        n = 19 # All even-order terms vanish
    if isinstance(A, sp.Matrix) and isinstance(B, sp.Matrix):
        commutator = comm
    elif isinstance(A, sp.MatrixSymbol) and isinstance(B, sp.MatrixSymbol):
        commutator = CommutatorM
    elif isinstance(A, sp.Symbol) and isinstance(B, sp.Symbol):
        commutator = Commutator
    else:
        raise TypeError(f'The two matrices must have the same type and be Matrix, MatrixSymbol or non-commutative Symbol.\nThe first matrix is of type {type(A)} and the second matrix is of type {type(B)}.')
    currdir = os.path.dirname(__file__)
    file = os.path.join(currdir, 'sbchLyndon19.csv')
    df = pl.read_csv(file, schema_overrides={'den':pl.UInt128, 'i':pl.UInt32, 'j':pl.UInt32, 'k':pl.UInt32, 'dim': pl.UInt8}).filter(pl.col('dim') <= n)
    basis = [0, A, B]
    result = A + B
    for i in range(3, len(df)):
        basis.append(commutator(basis[df[i, 'j']], basis[df[i, 'k']]) )
        if df[i, 'num'] != 0:
            result += sp.Rational(df[i, 'num'], df[i, 'den']) * basis[-1]
    return result

def expand_commutators(expr: sp.Expr) -> sp.Expr:
    if isinstance(expr, sp.MatAdd):
        return sp.MatAdd(*[expand_commutators(m) for m in expr.args]).expand()
    elif isinstance(expr, sp.Add):
        return sp.Add(*[expand_commutators(m) for m in expr.args]).expand()
    elif isinstance(expr, sp.MatMul):
        return sp.MatMul(*[expand_commutators(m) for m in expr.args]).expand()
    elif isinstance(expr, sp.Mul):
        return sp.Mul(*[expand_commutators(m) for m in expr.args]).expand()
    elif isinstance(expr, sp.MatPow):
        return sp.MatPow(expand_commutators(expr.args[0]), expr.args[1]).expand()
    elif isinstance(expr, sp.Pow):
        return sp.Pow(expand_commutators(expr.args[0]), expr.args[1]).expand()
    elif isinstance(expr, (Commutator, CommutatorM)):
        return sp.expand(expand_commutators(expr.A)*expand_commutators(expr.B) - expand_commutators(expr.B)*expand_commutators(expr.A))
    else:
        return expr.expand()