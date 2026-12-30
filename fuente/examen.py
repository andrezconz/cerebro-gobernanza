# Examen con relaciones que tienen fuente (verificadas.csv). El modelo se entrena sin verlas. Uso: python3 examen.py
import sys;sys.path.insert(0,'.')
import csv,json
import modelo as M
from modelo import *
VR=list(csv.DictReader(open('verificadas.csv')));V=[(K.I[r['desde']],K.I[r['hacia']]) for r in VR]
fr={frozenset(v):r['frente'] for v,r in zip(V,VR)};ro={frozenset(v):r['ronda'] for v,r in zip(V,VR)}
VS={frozenset(v) for v in V};red={frozenset(e) for e in E}
E2=[e for e in E if frozenset(e) not in VS]
M.cit.clear();M.who.clear();M.EX=set(E2)
for a,b in E2: M.cit[a].add(b);M.who[b].append(a)
# la obra más reciente mira a la más antigua
P=sorted({(a,b) if b in O[a] else (b,a) for a,b in V});H=tuple(json.load(open('modelo.json'))['ajuste'])
I=sorted({a for a,_ in P});out={}
for rep in range(5):
  rng=np.random.default_rng(rep);ids=np.array(I);rng.shuffle(ids)
  for f in np.array_split(ids,5):
    fs=set(f.tolist());t=[i for i in range(n) if i not in fs];tE=[(a,b) for a,b in E2 if a not in fs]
    Q,y=sample(t,10,rng);Xa=rows_cv(Q,tE,rng)[0];m=fit(Xa,y,H,rep);lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(Xa,y)
    for i in f:
      c=[j for j in O[i] if frozenset((int(i),j)) not in VS and frozenset((int(i),j)) not in red];p=[b for a,b in P if a==i]
      R=rows([(i,j) for j in p+c],tE);S_={'XGBoost':m.predict_proba(R)[:,1],'simple':lr.predict_proba(R)[:,1],'conceptos':np.array([CC[i,j] for j in p+c]),'fama':R[:,7]}
      for k,s in S_.items():
        ng=s[len(p):]
        for u,j in enumerate(p): out.setdefault((k,int(i),j),[]).append(((ng<s[u]).mean()+.5*(ng==s[u]).mean(),(ng>s[u]).sum()+.5*(ng==s[u]).sum()<10))
rng=np.random.default_rng(0);res={}
for nm,cond in [('todas',lambda q:True),('ya estaban en la red',lambda q:q in red),('no estaban en la red',lambda q:q not in red),*[('ronda '+x,lambda q,x=x:ro[q]==x) for x in '12'],*[(x,lambda q,x=x:fr[q]==x) for x in ('filosofia','medieval','islam','economia','gobernanza','latam')]]:
  L=[p for p in P if cond(frozenset(p))];res[nm]={'n':len(L),'autores':len({p[0] for p in L})}
  for k in ('XGBoost','simple','conceptos','fama'):
    v={p:np.mean(out[(k,*p)],0) for p in L};g=collections.defaultdict(list)
    for p in L:g[p[0]].append(v[p])
    ks=list(g);b=[np.concatenate([g[ks[q]] for q in rng.integers(0,len(ks),len(ks))]).mean(0) for _ in range(2000)];m_=np.mean(list(v.values()),0);ci=np.percentile(b,[2.5,97.5],0)
    res[nm][k]=[round(float(x),3) for x in (*m_,ci[0][0],ci[1][0],ci[0][1],ci[1][1])]
  print(nm,res[nm])
dg=collections.defaultdict(list)
for p in P: dg[p[0]].append(np.mean(out[('XGBoost',*p)],0)-np.mean(out[('simple',*p)],0))
ks=list(dg);b=np.array([np.concatenate([dg[ks[q]] for q in rng.integers(0,len(ks),len(ks))]).mean(0) for _ in range(4000)])
res['diferencia']=[round(float(x),3) for x in (*np.mean([v for l in dg.values() for v in l],0),*np.percentile(b[:,0],[2.5,97.5]),*np.percentile(b[:,1],[2.5,97.5]))];print('XGBoost menos simple',res['diferencia'],'autores',len(ks))
nm_={i:A[i][1] for i in range(n)}
lo=sorted(P,key=lambda p:np.mean(out[('XGBoost',*p)],0)[0])[:12];print('peores',[(nm_[a],nm_[b],round(float(np.mean(out[('XGBoost',a,b)],0)[0]),2)) for a,b in lo])
json.dump(res,open('examen.json','w'),ensure_ascii=False,indent=1)
