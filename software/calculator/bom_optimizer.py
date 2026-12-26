#!/usr/bin/env python3
"""
MFB Filter Bank — BOM Optimizer
Finds minimum unique E12 cap / E96 resistor values for a filter bank.
"""

import math, random, sys

E12_BASE = [1.0,1.2,1.5,1.8,2.2,2.7,3.3,3.9,4.7,5.6,6.8,8.2]
E96_BASE = [
    1.00,1.02,1.05,1.07,1.10,1.13,1.15,1.18,1.21,1.24,1.27,1.30,
    1.33,1.37,1.40,1.43,1.47,1.50,1.54,1.58,1.62,1.65,1.69,1.74,
    1.78,1.82,1.87,1.91,1.96,2.00,2.05,2.10,2.15,2.21,2.26,2.32,
    2.37,2.43,2.49,2.55,2.61,2.67,2.74,2.80,2.87,2.94,3.01,3.09,
    3.16,3.24,3.32,3.40,3.48,3.57,3.65,3.74,3.83,3.92,4.02,4.12,
    4.22,4.32,4.42,4.53,4.64,4.75,4.87,4.99,5.11,5.23,5.36,5.49,
    5.62,5.76,5.90,6.04,6.19,6.34,6.49,6.65,6.81,6.98,7.15,7.32,
    7.50,7.68,7.87,8.06,8.25,8.45,8.66,8.87,9.09,9.31,9.53,9.76,
]

def _build(base,lo,hi):
    v=[]
    for e in range(lo,hi+1):
        for b in base: v.append(round(b*10**e,15))
    return sorted(v)

E12_CAPS = [c for c in _build(E12_BASE,-12,-4) if 100e-12<=c<=10e-6]
E96_RES  = [r for r in _build(E96_BASE,0,7)   if 100<=r<=1_000_000]
R_MIN,R_MAX=100,1_000_000

def _near(v,s): return min(s,key=lambda x:abs(x-v))

def fmt_c(c):
    if c<1e-9: return f"{c*1e12:.4g} pF"
    if c<1e-6: return f"{c*1e9:.4g} nF"
    return f"{c*1e6:.4g} uF"

def fmt_r(r):
    if r<1e3: return f"{r:.4g} Ohm"
    if r<1e6: return f"{r/1e3:.4g} kOhm"
    return f"{r/1e6:.4g} MOhm"

# ── LP MFB ──────────────────────────────────────────────────────────
def calc_lp(fc, c_fb, c_gnd, mx=1.0):
    a = math.sqrt(2)
    # C_gnd must be >= 4 * C_fb for real roots
    disc = (a * c_gnd)**2 - 8.0 * c_gnd * c_fb
    if disc < 0: return None
    d = 4.0 * math.pi * fc * c_gnd * c_fb
    if d == 0: return None
    
    ri = (a * c_gnd - math.sqrt(disc)) / d
    r3i = 1.0 / (4.0 * math.pi**2 * fc**2 * c_gnd * c_fb * ri)
    if not (R_MIN <= ri <= R_MAX): return None
    if not (R_MIN <= r3i <= R_MAX): return None
    
    R = _near(ri, E96_RES)   # R1 = R2 = R
    R3 = _near(r3i, E96_RES)
    
    try:
        w0 = 1.0 / math.sqrt(R * R3 * c_gnd * c_fb)
        fa = w0 / (2 * math.pi)
        dq = c_fb * (R + 2 * R3)
        Q = math.sqrt(R * R3 * c_gnd * c_fb) / dq
    except: return None
    
    err = (fa - fc) / fc * 100
    if abs(err) > mx: return None
    if abs(Q - 1/math.sqrt(2)) > 0.05: return None
    
    return dict(ftype="LPF", fc=fc, C1=c_fb, C2=c_gnd, C3=None,
                R1=R, R2=R, R3=R3, fc_act=fa, fc_err=err, Q=Q,
                unique_caps=frozenset([c_fb, c_gnd]),
                unique_res=frozenset([R, R3]))

# ── HP MFB ──────────────────────────────────────────────────────────
def calc_hp(fc,c,mx=1.5):
    q=1.0/math.sqrt(2)
    r1i=1.0/(2*math.pi*fc*c*3*q)
    r2i=(3*q)/(2*math.pi*fc*c)
    if not(R_MIN<=r1i<=R_MAX): return None
    if not(R_MIN<=r2i<=R_MAX): return None
    R1=_near(r1i,E96_RES); R2=_near(r2i,E96_RES)
    try:
        w0=1.0/(c*math.sqrt(R1*R2)); fa=w0/(2*math.pi)
        Q=(1/3)*math.sqrt(R2/R1)
    except: return None
    err=(fa-fc)/fc*100
    if abs(err)>mx: return None
    if abs(Q - 1/math.sqrt(2)) > 0.15: return None
    return dict(ftype="HPF",fc=fc,C1=c,C2=c,C3=c,
                R1=R1,R2=R2,R3=None,fc_act=fa,fc_err=err,Q=Q,
                unique_caps=frozenset([c]),
                unique_res=frozenset([R1,R2]))

SPECS=[(20,"HPF"),(300,"LPF"),(300,"HPF"),(1000,"LPF"),(1000,"HPF"),
       (4000,"LPF"),(4000,"HPF"),(10000,"LPF"),(10000,"HPF"),(20000,"LPF")]

def gen_impls(mx=2.0):
    out=[]
    for fc,ft in SPECS:
        impls=[]
        if ft=="HPF":
            for c in E12_CAPS:
                x=calc_hp(fc,c,mx)
                if x: impls.append(x)
        else:
            for c_gnd in E12_CAPS:
                for c_fb in E12_CAPS:
                    # c_gnd (C2) must be at least 4× c_fb (C1)
                    if c_gnd < 4 * c_fb or c_gnd > 100 * c_fb: continue
                    x = calc_lp(fc, c_fb, c_gnd, mx)
                    if x: impls.append(x)
        out.append(((fc,ft),impls))
    return out

def bom_count(sel):
    caps=set(); res=set()
    for im in sel:
        if im: caps|=im["unique_caps"]; res|=im["unique_res"]
    return len(caps),len(res),len(caps)+len(res)

def greedy(fi,order):
    sel=[None]*len(fi); bc=set(); br=set()
    for i in order:
        _,impls=fi[i]
        if not impls: continue
        best=min(impls,key=lambda m:len(m["unique_caps"]-bc)*3+len(m["unique_res"]-br)+abs(m["fc_err"])*0.05)
        sel[i]=best; bc|=best["unique_caps"]; br|=best["unique_res"]
    return sel

def local_search(fi,init,iters=6000):
    cur=list(init); _,_,ct=bom_count(cur)
    for _ in range(iters):
        i=random.randrange(len(cur))
        _,im=fi[i]
        if len(im)<=1: continue
        nw=random.choice(im)
        if nw is cur[i]: continue
        old=cur[i]; cur[i]=nw
        _,_,nt=bom_count(cur)
        if nt<ct: ct=nt
        else: cur[i]=old
    return cur

def optimize(fi):
    n=len(fi)
    bca=sorted(range(n),key=lambda i:len(fi[i][1]))
    orders=[bca,bca[::-1],list(range(n)),list(range(n-1,-1,-1)),bca[::2]+bca[1::2]]
    best=None; bt=1e9
    for o in orders:
        s=greedy(fi,o); _,_,t=bom_count(s)
        if t<bt: bt=t; best=s[:]
    random.seed(42)
    imp=local_search(fi,best)
    _,_,t2=bom_count(imp)
    if t2<bt: best=imp
    return best

W=66
def report(fi,sel,stream=sys.stdout):
    def p(*a,**k): print(*a,**k,file=stream)
    nc,nr,nt=bom_count(sel)
    caps=sorted({c for im in sel if im for c in im["unique_caps"]})
    res =sorted({r for im in sel if im for r in im["unique_res"]})
    p(); p("="*W)
    p("  MFB FILTER BANK — MINIMUM BOM SOLUTION")
    p("  E12 Caps  |  E96 Resistors  |  2nd-order Butterworth  |  Unity Gain")
    p("="*W)
    p()
    p(f"  Unique component values  : {nt}  ({nc} caps  +  {nr} resistors)")

    p(); p(f"  CAPACITORS  —  {nc} unique E12 values")
    p("  "+"-"*(W-2))
    p(f"  {'Value':>10}  {'Qty':>5}   Usage")
    p("  "+"-"*(W-2))
    for c in caps:
        qty=sum((3 if im["ftype"]=="HPF" else (1 if im["C1"]==c else 0)+(1 if im.get("C2")==c else 0))
                for im in sel if im and c in im["unique_caps"])
        users=[]
        for im in sel:
            if im and c in im["unique_caps"]:
                if im["ftype"]=="HPF": role="C1=C2=C3"
                elif im["C1"]==c==im["C2"]: role="C1+C2"
                elif im["C1"]==c: role="C1"
                else: role="C2"
                users.append(f"{im['ftype']} {im['fc']}Hz({role})")
        sh=" [SHARED]" if len(users)>1 else ""
        p(f"  {fmt_c(c):>10}  {qty:>5}x  {', '.join(users)}{sh}")

    p(); p(f"  RESISTORS  —  {nr} unique E96 values")
    p("  "+"-"*(W-2))
    p(f"  {'Value':>12}  {'Qty':>5}   Usage")
    p("  "+"-"*(W-2))
    for r in res:
        qty=0; users=[]
        for im in sel:
            if im and r in im["unique_res"]:
                roles=[]
                if im["ftype"]=="LPF":
                    if im["R1"]==r: roles.append("R1=R2"); qty+=2
                    if im["R3"]==r: roles.append("R3"); qty+=1
                else:
                    if im["R1"]==r: roles.append("R1"); qty+=1
                    if im["R2"]==r: roles.append("R2"); qty+=1
                users.append(f"{im['ftype']} {im['fc']}Hz({'/'.join(roles)})")
        sh=" [SHARED]" if len(users)>1 else ""
        p(f"  {fmt_r(r):>12}  {qty:>5}x  {', '.join(users[:4])}{'...' if len(users)>4 else ''}{sh}")

    p(); p("="*W); p("  FILTER DESIGNS"); p("="*W)
    for i,((fc,ft),_) in enumerate(fi):
        im=sel[i]; p()
        h=f"  +-- {ft}  {fc:>6} Hz  "
        p(h+"-"*max(0,W-len(h)+2))
        if im is None:
            p("  |   WARNING: No feasible implementation found!")
        elif ft=="LPF":
            p(f"  |   C1 = {fmt_c(im['C1']):<14} C2 = {fmt_c(im['C2'])}")
            p(f"  |   R1 = R2 = {fmt_r(im['R1'])}")
            p(f"  |   R3      = {fmt_r(im['R3'])}")
            p(f"  |   fc_act  = {im['fc_act']:.3f} Hz   err = {im['fc_err']:+.2f}%   Q = {im['Q']:.4f}")
        else:
            p(f"  |   C1=C2=C3 = {fmt_c(im['C1'])}")
            p(f"  |   R1 = {fmt_r(im['R1']):<16} R2 = {fmt_r(im['R2'])}")
            p(f"  |   fc_act  = {im['fc_act']:.3f} Hz   err = {im['fc_err']:+.2f}%   Q = {im['Q']:.4f}")
        p("  +"+"-"*(W-2))

    p(); p("="*W); p("  SHOPPING LIST"); p("  "+"-"*(W-2))
    p(f"  {'Qty':>5}  {'Type':<6}  {'Value':<14}  Series")
    p("  "+"-"*(W-2))
    for c in caps:
        qty=sum((3 if im["ftype"]=="HPF" else (1 if im["C1"]==c else 0)+(1 if im.get("C2")==c else 0))
                for im in sel if im and c in im["unique_caps"])
        p(f"  {qty:>5}x  {'CAP':<6}  {fmt_c(c):<14}  E12")
    for r in res:
        qty=0
        for im in sel:
            if im and r in im["unique_res"]:
                if im["ftype"]=="LPF":
                    if im["R1"]==r: qty+=2
                    if im["R3"]==r: qty+=1
                else:
                    if im["R1"]==r: qty+=1
                    if im["R2"]==r: qty+=1
        p(f"  {qty:>5}x  {'RES':<6}  {fmt_r(r):<14}  E96")
    p(); p("="*W)

def main():
    print("="*W)
    print("  MFB FILTER BANK — BOM OPTIMIZER")
    print("  E12 Caps | E96 Resistors | 2nd-order Butterworth (Unity Gain)")
    print("="*W)
    print()
    print("  Generating feasible implementations (fc error <= 2%) ...")
    fi=gen_impls()
    missing=False
    for (fc,ft),im in fi:
        tag=f"{len(im):>4} found" if im else "   WARNING: NONE"
        print(f"    {ft}  {fc:>6} Hz : {tag}")
        if not im: missing=True
    if missing:
        print("\n  Relaxing tolerance to 5% for filters with no result ...")
        fi2=[]
        for (fc,ft),im in fi:
            if not im:
                if ft=="HPF":
                    nim=[calc_hp(fc,c,5.0) for c in E12_CAPS]
                else:
                    nim=[calc_lp(fc,c1,c2,5.0) for c2 in E12_CAPS
                         for c1 in E12_CAPS if 4*c2<=c1<=100*c2]
                im=[x for x in nim if x]
                print(f"    {ft}  {fc:>6} Hz :   {len(im):>3} found (relaxed)")
            fi2.append(((fc,ft),im))
        fi=fi2
    print("\n  Optimizing BOM ...")
    sel=optimize(fi)
    nc,nr,nt=bom_count(sel)
    print(f"  Result: {nt} unique values  ({nc} caps + {nr} resistors)")
    report(fi,sel)
    path="filter_bank_bom.txt"
    with open(path,"w",encoding="utf-8") as f:
        report(fi,sel,stream=f)
    print(f"\n  Saved to: {path}")

if __name__=="__main__":
    main()
