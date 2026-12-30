# Puentes de Swanson: si A se une con B y B con C, pero nada une A con C, el par A-C es un puente por leer.
# Uso: python3 puentes.py -> puentes.json (prueba con las relaciones con fuente y lista de puentes)
import csv,json,math,collections,itertools
import numpy as np
import grupos as K
A,E,n,I,X=K.A,K.E,K.n,K.I,K.X
Y=[int(r[7]) for r in A];ar=[r[5] for r in A];rg=[r[4] for r in A];S=[set(r[9].split(',')) for r in A]
CC=np.asarray(X@X.T)
VR=[(I[r['desde']],I[r['hacia']]) for r in csv.DictReader(open('verificadas.csv'))];VS={frozenset(v) for v in VR}
red={frozenset(e) for e in E}
def vec(L):
  V=collections.defaultdict(set)
  for a,b in map(tuple,L): V[a].add(b);V[b].add(a)
  return V
def aa(V,i,j): return sum(1/math.log(1+len(V[b])) for b in V[i]&V[j]) if i in V and j in V else 0.
# --- prueba: esconder relaciones con fuente y ver si los intermediarios las señalan
P=sorted({(a,b) if (Y[a],a)>=(Y[b],b) else (b,a) for a,b in VR})
def prueba(una):
  R=collections.defaultdict(list);base=vec(red-VS) if not una else None
  for a,b in P:
    V=base or vec((red|VS)-{frozenset((a,b))})
    c=[j for j in range(n) if j!=a and Y[j]<=Y[a] and frozenset((a,j)) not in red|VS]
    for k,f in dict(puentes=lambda j:aa(V,a,j),fama=lambda j:len(V[j]),conceptos=lambda j:CC[a,j]).items():
      s=f(b);g=np.array([f(j) for j in c]);R[k].append((a,(g<s).mean()+.5*(g==s).mean(),float((g>s).sum()+.5*(g==s).sum()<10)))
    R['con_intermediario'].append((a,float(bool(V[a]&V[b])),0.))
    R['azar_con_intermediario'].append((a,float(np.mean([bool(V[a]&V[j]) for j in c])),0.))
  rng=np.random.default_rng(0);o={}
  g=collections.defaultdict(list)
  for u,v in zip(R['puentes'],R['fama']): g[u[0]].append((u[1]-v[1],u[2]-v[2]))
  ks=list(g);B=[np.concatenate([g[ks[q]] for q in rng.integers(0,len(ks),len(ks))]).mean(0) for _ in range(2000)]
  o['puentes menos fama']=[round(float(x),3) for x in (*np.percentile(B,[2.5,97.5],0).T.ravel(),)]
  for k,v in R.items():
    g=collections.defaultdict(list)
    for a,*x in v:g[a].append(x)
    ks=list(g);B=[np.concatenate([g[ks[q]] for q in rng.integers(0,len(ks),len(ks))]).mean(0) for _ in range(2000)]
    m=np.mean([x[1:] for x in v],0);lo,hi=np.percentile(B,[2.5,97.5],0);o[k]=[round(float(x),3) for x in (*m,lo[0],hi[0],lo[1],hi[1])]
  return o
T={'todas ocultas':prueba(False),'una oculta':prueba(True)}
# --- puentes nuevos, con toda la red
V=vec(red|VS);dirs=collections.defaultdict(int)
for a,b in E: dirs[a,b]=1
for a,b in VR: dirs[a,b]=1
quiz={frozenset((I[x['a']],I[x['b']])) for x in json.load(open('ronda1.json'))} # no se muestran: ya se están leyendo a ciegas
W={'Gr','Ro','Eu','NA','Oc'}
F=K.feat(1);lab=K.KMeans(10,n_init=300,random_state=7).fit(F).labels_ # los mismos grupos del sitio
obs=collections.Counter(tuple(sorted((ar[a],ar[b]))) for a,b in map(tuple,red|VS));cta=collections.Counter(ar[k] for e in red|VS for k in e);tt=sum(cta.values())
def trato(x,y): return obs[tuple(sorted((x,y)))]/(cta[x]*cta[y]/tt*(1 if x!=y else .5)) # <1: dos áreas que se leen menos de lo esperado
def tipo(i,j,k):
  # lee: el intermediario trabajó con los dos; cadena: uno llega al otro a través de él; comun: los dos trabajaron con él
  a,c=(i,j) if Y[i]<=Y[j] else (j,i)
  return 'lee' if (k,a) in dirs and (k,c) in dirs else 'comun' if (a,k) in dirs and (c,k) in dirs else 'cadena'
C=[];tot=0;entre=0
for i,j in itertools.combinations(range(n),2):
  b=V[i]&V[j]
  if not b or j in V[i]: continue
  tot+=1
  if ar[i]==ar[j] or rg[i]==rg[j] or lab[i]==lab[j]: continue
  entre+=1
  # el intermediario debe compartir una idea con cada lado
  b=[k for k in b if S[k]&S[i] and S[k]&S[j]]
  if not b or frozenset((i,j)) in quiz: continue
  fu=lambda k:(frozenset((i,k)) in VS)+(frozenset((j,k)) in VS)
  b.sort(key=lambda k:-(1/math.log(1+len(V[k]))+.3*fu(k)))
  s=sum(1/math.log(1+len(V[k])) for k in b)+.5*(1-min(trato(ar[i],ar[j]),1))+.4*((rg[i] in W)!=(rg[j] in W))+.3*fu(b[0])
  C.append((s,i,j,b,fu(b[0]),tipo(i,j,b[0])))
C.sort(key=lambda c:-c[0])
use=collections.Counter();mid=collections.Counter();out=[]
for t in ('comun','cadena','lee'):
  m=0
  for c in C:
    s,i,j,b,f,ty=c
    if ty!=t or m>=20 or use[i]>=2 or use[j]>=2 or mid[b[0]]>=3: continue
    use[i]+=1;use[j]+=1;mid[b[0]]+=1;m+=1;out.append((i,j,b[:3],f,len(b),t))
idd=lambda k:A[k][0]
json.dump(dict(prueba=T,posibles=tot,lejanos=entre,puentes=[dict(a=idd(i if Y[i]<=Y[j] else j),c=idd(j if Y[i]<=Y[j] else i),por=[idd(k) for k in b],fuentes=f,tipo=t) for i,j,b,f,m,t in out]),open('puentes.json','w'),ensure_ascii=False,indent=1)
if __name__=='__main__':
  for k,v in T.items(): print(k);[print('  ',q,w) for q,w in v.items()]
  print(tot,entre,len(C),collections.Counter(c[5] for c in C),collections.Counter(o[3] for o in out))
  for i,j,b,f,m,t in out: print(t,f,'|',A[i][1],'|',[A[k][1] for k in b],'|',A[j][1])
