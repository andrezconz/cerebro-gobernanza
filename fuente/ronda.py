# Elige las 40 parejas de la primera ronda de lectura. Uso: python3 ronda.py
import sys;sys.path.insert(0,'.')
import json
from modelo import *
rng=np.random.default_rng(20261229);H=tuple(json.load(open('modelo.json'))['ajuste'])
# probabilidad de relación, dada por un modelo que no vio al autor (5 partes)
ids=np.arange(n);rng.shuffle(ids);C=[]
for f in np.array_split(ids,5):
  fs=set(f.tolist());t=[i for i in range(n) if i not in fs];tE=[(a,b) for a,b in E if a not in fs]
  P,y=sample(t,10,rng);q=fit(rows_cv(P,tE,rng)[0],y,H)
  for i in f:
    c=[j for j in O[i] if ar[i]!=ar[j] and j not in cit[i] and (j,i) not in EX]
    if c: C+=[(int(i),int(j),float(s)) for j,s in zip(c,q.predict_proba(rows([(i,j) for j in c],tE))[:,1])]
G3=K.nx.Graph();G3.add_nodes_from(range(n));G3.add_edges_from(E)
norte={'Gr','Ro','Eu','NA'};use=set();out=[]
def sur(c): return rg[c[0]] not in norte or rg[c[1]] not in norte
def take(name,L,k):
  # al menos la mitad con alguien de fuera del norte, sin repetir autor ni pareja de áreas más de dos veces
  got=[];pa=collections.Counter()
  for need in (True,False):
    for c in L:
      if len(got)>=(k//2 if need else k):break
      if need and not sur(c): continue
      p=tuple(sorted((ar[c[0]],ar[c[1]])))
      if c[0] in use or c[1] in use or pa[p]>=2: continue
      use.update(c[:2]);pa[p]+=1;got.append(c)
  out.extend((name,*c) for c in got)
M=[c for c in C if len(S[c[0]]&S[c[1]])>=2]
take('poco probable y parecida',sorted([c for c in M if c[2]<.25],key=lambda c:-CC[c[0],c[1]]),12)
take('duda del modelo',sorted([c for c in M if abs(c[2]-.5)<.12],key=lambda c:abs(c[2]-.5)),12)
take('muy probable',sorted(M,key=lambda c:-c[2]),8)
az=[C[k] for k in rng.permutation(len(C))[:4000]];take('al azar',az,8)
rng.shuffle(out);R=[]
for k,(o,i,j,s) in enumerate(out): i,j,s=int(i),int(j),float(s);R.append(dict(n=k+1,a=A[j][0],b=A[i][0],origen=str(o),prob=round(s,3),parecido=round(float(CC[i,j]),3)))
json.dump(R,open('ronda1.json','w'),ensure_ascii=False,indent=1)
nm={r[0]:r[1] for r in A}
for r in R: print(r['origen'],'|',nm[r['a']],'—',nm[r['b']],r['prob'],r['parecido'])
print(len(R),sum(sur((I_[r['a']],I_[r['b']])) for r in R) if (I_:={r[0]:i for i,r in enumerate(A)}) else 0)
