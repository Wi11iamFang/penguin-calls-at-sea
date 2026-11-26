"""Q2 fusion estimators, adapted from the reviewed fifth-edition formulas.

The original M0--M6 remain unchanged. All predictors fit distance-level summaries;
neither source recording IDs nor independent rows are invented.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares, minimize, LinearConstraint
from .models import METHODS, Curve, fit

FUSION_METHODS = {**METHODS, 'M7': 'Per-metric sigmoid',
    'IR_LOG': 'Isotonic with log2 interpolation',
    'SPLINE_LOG': 'Monotone spline on log2 distance',
    'BLEND': 'Equal spline-sigmoid mixture'}
ROLE_MODELS = {'mean': 'M7', 'all': 'M4'}
LOG_KNOTS = np.array([2.]*4+[5.]+[8.]*4)
LOG_BASIS = BSpline(LOG_KNOTS, np.eye(5), 3, extrapolate=False)


@dataclass
class ExtendedCurve:
    method: str
    x: np.ndarray
    y: np.ndarray
    params: dict = field(default_factory=dict)
    children: list = field(default_factory=list)
    coordinate: str = 'distance'

    def __call__(self, distance):
        d=np.atleast_1d(np.asarray(distance,float))
        if np.any(d<=0): raise ValueError('Distance must be positive')
        if self.method=='M7':
            p=self.params
            return p['a']/(1+np.exp(p['power']*(np.log(d)-p['log_midpoint'])))
        if self.method=='SPLINE_LOG':
            return LOG_BASIS(np.log2(d)) @ self.params['coef']
        if self.method=='BLEND':
            return .5*(self.children[0](d)+self.children[1](d))
        raise ValueError(self.method)


def fit_fusion(method,x,y,edf=3.):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if method in METHODS: return fit(method,x,y,edf=edf)
    if method=='IR_LOG': return fit('M5',x,y,coordinate='log2')
    if method=='M7':
        def value(p):return p[0]/(1+np.exp(p[2]*(np.log(x)-p[1])))
        # Same bounds/starts as the reviewed teammate implementation; no held y tuning.
        candidates=[least_squares(lambda p:value(p)-y,[.9,np.log(b),1.5],
                    bounds=([0,0,.05],[1,np.log(2048),6]),ftol=1e-10)
                    for b in [32,128,512]]
        good=[v for v in candidates if v.success and np.isfinite(v.cost)]
        if not good:raise RuntimeError('Every sigmoid start failed')
        best=min(good,key=lambda v:v.cost)
        a,lb,c=best.x
        return ExtendedCurve(method,x,y,dict(a=float(a),log_midpoint=float(lb),
            midpoint_m=float(np.exp(lb)),power=float(c),cost=float(best.cost),starts=3))
    if method=='SPLINE_LOG':
        B=LOG_BASIS(np.log2(x)); D=np.diff(np.eye(5),n=2,axis=0)
        H=B.T@B+.1*D.T@D; rhs=B.T@y
        opt=minimize(lambda z:(.5*z@H@z-z@rhs,H@z-rhs),np.full(5,y.mean()),
                     jac=True,method='SLSQP',bounds=[(-1,1)]*5,
                     constraints=LinearConstraint(np.diff(np.eye(5),axis=0),-np.inf,0),
                     options=dict(ftol=1e-13,maxiter=200))
        if not opt.success or np.diff(opt.x).max()>1e-8:raise RuntimeError(str(opt.message))
        return ExtendedCurve(method,x,y,dict(coef=opt.x.tolist(),penalty=.1,
                                           internal_knot_m=32,degree=3))
    if method=='BLEND':
        return ExtendedCurve(method,x,y,dict(weights=[.5,.5]),
            children=[fit_fusion(m,x,y) for m in ['SPLINE_LOG','M7']])
    raise ValueError(method)


def serialize(curve,model_id=None):
    return dict(model_id=model_id or curve.method,implementation=curve.method,
                x=curve.x.tolist(),y=curve.y.tolist(),params=curve.params,
                coordinate=curve.coordinate,
                children=[serialize(c) for c in getattr(curve,'children',[])])


def restore(record):
    method=record['implementation']
    args=(method,np.array(record['x']),np.array(record['y']),record['params'])
    if method in METHODS:return Curve(*args,coordinate=record['coordinate'])
    return ExtendedCurve(*args,children=[restore(c) for c in record['children']],
                         coordinate=record['coordinate'])


def predict_supported(curve,d):
    """Public Q4 interface: forbid all extrapolation beyond the fit's support."""
    d=np.asarray(d,float)
    if d.size==0 or not np.isfinite(d).all():
        raise ValueError('Distance queries must be nonempty and finite')
    if np.any((d<curve.x[0])|(d>curve.x[-1])):
        raise ValueError('Outside fitted distance support')
    return curve(d)
