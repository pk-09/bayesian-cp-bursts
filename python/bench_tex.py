import pickle, numpy as np, pandas as pd
B=pickle.load(open('bench_scored.pkl','rb')); df,st,mults=B['df'],B['st'],B['mults']
V=[('full','oracle','Full, matched'),('full','rule','Full, paper rule'),('nolag','oracle','No-lag, matched'),('nmf','oracle','TF-NMF, matched'),('bp','-','Band-pass')]
CN={'mixed':'Mixed bursts','close':'Close events','overlap':'Overlapping 12 + 22 Hz'}
L=[]
for c in ['mixed','close','overlap']:
    L.append(r'\multicolumn{9}{l}{\textit{%s}} \\'%CN[c])
    for m,s,n in V:
        r=df[(df.cond==c)&(df.method==m)&(df.sel==s)].iloc[0]
        L.append(f"{n} & {r.precision:.2f} & {r.recall:.2f} & {r.false_per_min:.1f} & {r.onset_abs:.0f} & {r.offset_abs:.0f} & {r.dur_err:.0f} & {100*r.split:.1f} & {100*r.merge:.1f} \\\\")
open('tabA1_rows.tex','w').write('\n'.join(L))
L=[]
for m,s,n in V:
    g=st[(st.method==m)&(st.sel==s)]
    a=g.groupby('amp').hit.mean(); d=g.groupby('durbin',observed=True).hit.mean(); f=g.groupby('fbin',observed=True).hit.mean()
    L.append(n+' & '+' & '.join(f'{v:.2f}' for v in list(a)+list(d)+list(f))+r' \\')
open('tabA2_rows.tex','w').write('\n'.join(L))
print(open('tabA1_rows.tex').read()); print(open('tabA2_rows.tex').read())
print({k:v for k,v in mults.items()})
for c in ['null_ap','null_nb','null_tr']:
    print(c, [(m, round(df[(df.cond==c)&(df.method==m)].false_per_min.iloc[0],1)) for m in ['full','nolag','nmf','bp']])
