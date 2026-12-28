"""Evidence version 2: evx.extra + second set of exact laws (lawx.py) + lookups of repeated value combinations in half A (lookf.py)."""
from scratch.donorlink.evx import extra,snapfix
from scratch.donorlink.lawx import lawx
from scratch.donorlink.lookf import look
import pandas as pd
def extra2(t,ref,x,A,skip=('cntlik','unseenpairs','fd')):
    """x: unique index, A: lookup rows (half A of the reference reals; must not contain rows of x)"""
    return pd.concat([extra(t,ref,x,skip=skip),lawx(t,ref,x),look(t,ref,A,x)],axis=1)
