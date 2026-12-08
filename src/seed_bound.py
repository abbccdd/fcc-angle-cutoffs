"""Seed homogeneous model only. No full-quadrature claim. Run from workspace root."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np


def coefficients(z, j):
    if z == 0 or z.real > 0 or j < 1:
        raise ValueError('requires Re(z)<=0, z!=0, j>=1')
    r = abs(z)
    return (-z.real/r)*(j/r), (z.imag/r)*(j/r)


def matrices(z, j):
    a,b = coefficients(z,j)
    A = np.array([[2*(a+1j*b),1],[1,0]],dtype=complex)
    U = np.array([[2j*b,1],[1,0]],dtype=complex)
    H = np.array([[1,-1j*b],[1j*b,1]],dtype=complex)
    return A,U,H


def log_bound(z,m,n):
    if m>n:
        return 0.0  # empty product
    a,b=coefficients(z,n)
    if abs(b)>=1:
        return math.inf
    total=0.
    for j in range(m,n+1):
        aj,bj=coefficients(z,j)
        total += math.asinh(aj/math.sqrt((1-bj)*(1+bj)))
    return math.atanh(abs(b))+total


def product(z,m,n):
    P=np.eye(2,dtype=complex)
    for j in range(m,n+1):
        P=matrices(z,j)[0]@P
    return P


def cutoff(z,cap=10.,limit=5000):
    """Illustrative bound on initial vector amplification, not full roundoff cutoff."""
    if cap<1 or limit<0:
        raise ValueError('invalid cap or limit')
    total=0.; last=0; lastlog=0.
    for j in range(1,limit+1):
        a,b=coefficients(z,j)
        if abs(b)>=1:
            break
        total+=math.asinh(a/math.sqrt((1-b)*(1+b)))
        v=math.atanh(abs(b))+total
        if v>math.log(cap):
            break
        last,lastlog=j,v
    return last,lastlog


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='results/seed.csv'); args=p.parse_args()
    R=10000.; out=[]
    for s in (10000.,1000.,100.,10.,1.,0.):
        z=complex(-s,math.sqrt((R-s)*(R+s)))
        n,lb=cutoff(z)
        actual=float(np.linalg.norm(product(z,1,n),2))
        assert math.log(actual)<=lb+1e-9
        out.append(dict(R=R,sigma=s,eta=z.imag,search_limit=5000,initial_amplification_cap=10,n=n,upper_bound=math.exp(lb),actual_norm=actual))
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for row in out: print(row)

if __name__=='__main__': main()
