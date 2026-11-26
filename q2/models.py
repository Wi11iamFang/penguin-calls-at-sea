"""Seven fixed low-complexity estimators; all fits use distance-level weights."""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import brentq, least_squares, minimize, LinearConstraint
from scipy.interpolate import interp1d

METHODS = {
    'M0': 'Piecewise linear', 'M1': 'Exponential', 'M2': 'Power law',
    'M3': 'Low-df penalized spline', 'M4': 'Monotone constrained spline',
    'M5': 'Isotonic regression', 'M6': 'Centered isotonic adaptation',
}


def bernstein(z):
    z = np.asarray(z)
    return np.column_stack(((1-z)**3, 3*z*(1-z)**2, 3*z*z*(1-z), z**3))


def pool(x, y, centered=False):
    """PAVA blocks, with CIR interior ties pooled; equal design-point weights."""
    blocks = []
    for i, (xx, yy) in enumerate(zip(x, y)):
        blocks.append([float(xx), float(yy), 1, [i]])
        while len(blocks) > 1:
            a, b = blocks[-2:]
            violation = a[1] < b[1]
            tie = centered and a[1] == b[1] and -1 < a[1] < 1
            if not (violation or tie):
                break
            n = a[2] + b[2]
            blocks[-2:] = [[(a[0]*a[2]+b[0]*b[2])/n,
                            (a[1]*a[2]+b[1]*b[2])/n, n, a[3]+b[3]]]
    if not centered:
        fitted = np.empty(len(y))
        for _, yy, _, ids in blocks:
            fitted[ids] = yy
        return np.asarray(x), fitted
    xx = [b[0] for b in blocks]
    yy = [b[1] for b in blocks]
    if xx[0] > x[0]:
        xx.insert(0, x[0]); yy.insert(0, yy[0])
    if xx[-1] < x[-1]:
        xx.append(x[-1]); yy.append(yy[-1])
    return np.array(xx), np.array(yy)


@dataclass
class Curve:
    method: str
    x: np.ndarray
    y: np.ndarray
    params: dict = field(default_factory=dict)
    coordinate: str = 'distance'

    def __call__(self, d):
        d = np.atleast_1d(np.asarray(d, float))
        if self.method in ('M0', 'M5', 'M6'):
            x = np.log2(self.x) if self.coordinate == 'log2' else self.x
            v = np.log2(d) if self.coordinate == 'log2' else d
            fill = 'extrapolate' if self.method == 'M0' else np.nan
            return interp1d(x, self.y, bounds_error=False, fill_value=fill)(v)
        if self.method == 'M1':
            return self.params['A'] * np.exp(-self.params['b']*(d-4)/252)
        if self.method == 'M2':
            return self.params['A'] * (d/4)**(-self.params['b'])
        z = (d-self.x[0])/(self.x[-1]-self.x[0])
        return bernstein(z) @ np.array(self.params['coef'])


def fit(method, x, y, edf=3., coordinate='distance'):
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert len(x) >= 4 and np.all(np.diff(x) > 0) and np.isfinite(y).all()
    if method in ('M0', 'M5', 'M6'):
        xx = np.log2(x) if coordinate == 'log2' else x
        xx, yy = (xx, y) if method == 'M0' else pool(xx, y, method == 'M6')
        xx = 2**xx if coordinate == 'log2' else xx
        return Curve(method, xx, yy, coordinate=coordinate)
    if method in ('M1', 'M2'):
        def pred(p):
            return p[0]*(np.exp(-p[1]*(x-4)/252) if method == 'M1'
                         else (x/4)**(-p[1]))
        fits = [least_squares(lambda p: pred(p)-y, [np.clip(y[0], .01, .99), b],
                             bounds=([0, 0], [1, 100]),
                             ftol=1e-12, xtol=1e-12, gtol=1e-12)
                for b in (.01, .2, 1., 5., 20.)]
        good = [r for r in fits if r.success and np.isfinite(r.cost)]
        if not good:
            raise RuntimeError('All nonlinear least-squares starts failed')
        best = min(good, key=lambda r: r.cost)
        return Curve(method, x, y, {'A': float(best.x[0]), 'b': float(best.x[1]),
                                   'cost': float(best.cost), 'starts': len(fits)})
    B = bernstein((x-x[0])/(x[-1]-x[0]))
    D = np.diff(np.eye(4), n=2, axis=0)
    G, P = B.T@B, D.T@D
    def df(loglam):
        return np.trace(np.linalg.solve(G+np.exp(loglam)*P, G))
    lam = float(np.exp(brentq(lambda t: df(t)-edf, -25, 25)))
    H, rhs = G+lam*P, B.T@y
    coef = np.linalg.solve(H, rhs)
    if method == 'M4':
        constraint = LinearConstraint(np.diff(np.eye(4), axis=0), -np.inf, 0)
        r = minimize(lambda c: .5*c@H@c-c@rhs, np.full(4, y.mean()),
                     jac=lambda c: H@c-rhs, method='SLSQP',
                     bounds=[(-1, 1)]*4, constraints=[constraint],
                     options={'ftol': 1e-13, 'maxiter': 2000})
        if not r.success or np.max(np.diff(r.x)) > 1e-8:
            raise RuntimeError('Constrained spline: '+r.message)
        coef = r.x
    return Curve(method, x, y, {'coef': coef.tolist(), 'lambda': lam,
                              'unconstrained_edf': float(df(np.log(lam)))})


def continuous_range(x, y, threshold):
    """First failure of >= threshold. Linear interpolation on supplied knots.

    Pipeline evaluates smooth curves on a <=0.062 m grid including every knot.
    Plateaus are retained as intervals; equality qualifies, including its right edge.
    """
    x, y = np.asarray(x), np.asarray(y)
    if not np.isfinite(y).all():
        return dict(radius_m=np.nan, status='unsupported', plateau_intervals='')
    eq = np.isclose(y, threshold, atol=1e-12, rtol=0)
    plats = []
    adjacent = np.flatnonzero(eq[:-1] & eq[1:])
    if len(adjacent):
        for run in np.split(adjacent, np.where(np.diff(adjacent) > 1)[0]+1):
            plats.append((float(x[run[0]]), float(x[run[-1]+1])))
    common = dict(plateau_intervals=str(plats) if plats else '')
    bad = np.where(y < threshold-1e-12)[0]
    if len(bad) and bad[0] == 0:
        return dict(radius_m=np.nan, status='below_near', **common)
    if not len(bad):
        return dict(radius_m=float(x[-1]), status='right_censored', **common)
    j = bad[0]
    r = x[j-1]+(threshold-y[j-1])*(x[j]-x[j-1])/(y[j]-y[j-1])
    return dict(radius_m=float(r), status='crossing', **common)
