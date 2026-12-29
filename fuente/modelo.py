# Predicción de relaciones entre autores con XGBoost: ¿quién retoma o discute a quién?
# Uso: python3 modelo.py  (necesita networkx, numpy, scikit-learn, xgboost)
import sys,json,math,collections,os
import numpy as np, networkx as nx, xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
sys.path.insert(0,'.')
import grupos as K
A,E,n,X=K.A,K.E,K.n,K.X
Y=np.array([int(r[7]) for r in A]);ar=[r[5] for r in A];rg=[r[4] for r in A];S=[set(r[9].split(',')) for r in A]
EX=set(E);cit=collections.defaultdict(set)
for a,b in E:cit[a].add(b)
who=collections.defaultdict(list)
for a,b in E:who[b].append(a)
T=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True).fit_transform([r[10] for r in A]);TT=(T@T.T).toarray()
CC=X@X.T
N=['conceptos en común','parecido de conceptos','parecido de las posturas','misma área','misma región','misma pregunta','años entre obras','veces que ya fue leído','lecturas en común','afinidad entre las dos áreas','afinidad entre las dos regiones']
def rows(P,train):
  # todo se calcula con lo que existía antes de la obra de i y sin la relación que se quiere predecir
  aa=collections.Counter();ra=collections.Counter();ta=collections.Counter();tr=collections.Counter()
  for a,b in train: aa[ar[a],ar[b]]+=1;ta[ar[a]]+=1;ra[rg[a],rg[b]]+=1;tr[rg[a]]+=1
  R=[]
  for i,j in P:
    fam=sum(1 for c in who[j] if c!=i and Y[c]<=Y[i])
    cn=len({x for x in cit[i] if x!=j}&(cit[j]|{c for c in who[j] if Y[c]<=Y[i]}))
    R.append([len(S[i]&S[j]),CC[i,j],TT[i,j],ar[i]==ar[j],rg[i]==rg[j],A[i][8]==A[j][8],Y[i]-Y[j],fam,cn,
      (aa[ar[i],ar[j]]+1)/(ta[ar[i]]+13),(ra[rg[i],rg[j]]+1)/(tr[rg[i]]+11)])
  return np.array(R,float)
def rows_cv(P,train,rng,k=5):
  # las afinidades de cada autor se calculan con los demás autores, para no filtrar la respuesta
  I=np.array(sorted({i for i,_ in P}));f=dict(zip(I,rng.permutation(len(I))%k));R=np.zeros((len(P),len(N)));g=np.array([f[i] for i,_ in P])
  for q in range(k):
    w=np.where(g==q)[0];R[w]=rows([P[u] for u in w],[(a,b) for a,b in train if f.get(a)!=q])
  return R,np.array([i for i,_ in P])
def old(i): return [j for j in range(n) if j!=i and Y[j]<=Y[i]]
def sample(I,k,rng):
  P,y,g=[],[],[]
  for i in I:
    pos=[j for j in cit[i] if j in O[i]]
    if not pos: continue
    neg=[j for j in O[i] if j not in cit[i] and (j,i) not in EX]
    ns=rng.choice(neg,min(len(neg),k*len(pos)),replace=False)
    P+=[(i,j) for j in pos]+[(i,int(j)) for j in ns];y+=[1]*len(pos)+[0]*len(ns)
  return P,np.array(y)
O={i:set(old(i)) for i in range(n)}
def fit(Xa,y,h=(250,3),seed=0):
  return xgb.XGBClassifier(n_estimators=h[0],max_depth=h[1],learning_rate=.05,subsample=.8,colsample_bytree=.8,min_child_weight=5,reg_lambda=2,random_state=seed,n_jobs=2,eval_metric='logloss').fit(Xa,y)
def rank(I,f):
  out={}
  for i in I:
    pos=[j for j in cit[i] if j in O[i]]
    if not pos: continue
    c=[j for j in O[i]];s=f([(i,j) for j in c]);p=np.isin(c,pos)
    auc=roc_auc_score(p,s);r=np.array([1+(s[~p]>v).sum()+.5*(s[~p]==v).sum() for v in s[p]])
    out[i]=(auc,(r<=10).mean(),(1/r).mean())
  return out
if __name__=='__main__':
  rng=np.random.default_rng(1);CUT=1950
  tr=[i for i in range(n) if Y[i]<=CUT];te=[i for i in range(n) if Y[i]>CUT]
  trE=[(a,b) for a,b in E if Y[a]<=CUT]
  P,y=sample(tr,10,rng);Xa,gr=rows_cv(P,trE,rng)
  from sklearn.model_selection import GroupKFold
  best=max(((np.mean([roc_auc_score(y[v],fit(Xa[t],y[t],h).predict_proba(Xa[v])[:,1]) for t,v in GroupKFold(5).split(Xa,y,gr)]),h) for h in [(a,b) for a in(100,250,500) for b in(1,2,3,4)]));H=best[1];print('ajuste interno',best)
  m=fit(Xa,y,H);lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(Xa,y)
  noF=[k for k in range(len(N)) if k not in(7,8)];m2=fit(Xa[:,noF],y,H)
  M={'conceptos':lambda P:np.array([CC[p] for p in P]),'fama':lambda P:rows(P,trE)[:,7],'logística':lambda P:lr.predict_proba(rows(P,trE))[:,1],'XGBoost':lambda P:m.predict_proba(rows(P,trE))[:,1],'XGBoost sin fama ni lecturas':lambda P:m2.predict_proba(rows(P,trE)[:,noF])[:,1]}
  Z={k:rank(te,f) for k,f in M.items()};ids=list(Z['XGBoost']);print('entrenamiento',int(y.sum()),'prueba: autores',len(ids),'relaciones',sum(len([j for j in cit[i] if j in O[i]]) for i in ids))
  B=[rng.integers(0,len(ids),len(ids)) for _ in range(2000)];res={}
  for k,z in Z.items():
    v=np.array([z[i] for i in ids]);b=np.array([v[q].mean(0) for q in B]);res[k]=[round(float(x),3) for x in v.mean(0)]+[round(float(x),3) for x in np.percentile(b[:,0],[2.5,97.5])]+[round(float(x),3) for x in np.percentile(b[:,1],[2.5,97.5])];print(k,'AUC,acierto@10,MRR,IC AUC,IC @10',res[k])
  d=np.array([Z['XGBoost'][i] for i in ids])-np.array([Z['logística'][i] for i in ids]);bd=np.array([d[q].mean(0) for q in B]);print('XGB-logística',d.mean(0).round(3),np.percentile(bd,[2.5,97.5],0).round(3))
  Pt,yt=sample(te,10,rng);Xt=rows(Pt,trE);D=xgb.DMatrix(Xt);bst=m.get_booster()
  sh=np.abs(bst.predict(D,pred_contribs=True)[:,:-1]).mean(0);iv=bst.predict(D,pred_interactions=True)[:,:-1,:-1];it=np.abs(iv).mean(0)
  imp=sorted(zip(N,sh/sh.sum()),key=lambda z:-z[1]);print('PESO',[(a,round(float(b),3)) for a,b in imp])
  pr=sorted(((float(2*it[a,b]),a,b) for a in range(len(N)) for b in range(a)),reverse=True)[:8];tot=it.sum()
  inter=[]
  for v,a,b in pr:
    hi=lambda q:Xt[:,q]>np.median(Xt[:,q]) if len(set(Xt[:,q]))>2 else Xt[:,q]>0
    ha,hb=hi(a),hi(b);t=[[float((2*iv[:,a,b])[(ha==u)&(hb==w)].mean()) if ((ha==u)&(hb==w)).any() else None for w in(0,1)] for u in(0,1)]
    rt=[[round(float(yt[(ha==u)&(hb==w)].mean()),3) if ((ha==u)&(hb==w)).any() else None for w in(0,1)] for u in(0,1)]
    inter.append([N[a],N[b],round(float(v/tot),3),rt]);print('INTER',N[a],'×',N[b],round(v/tot,3),'efecto',np.round(np.array(t,float),2).tolist(),'tasa',rt)
  # propuestas: cada autor puntuado por un modelo que no lo vio (5 partes)
  ids=np.array([i for i in range(n)]);rng.shuffle(ids);prop=[]
  for f in np.array_split(ids,5):
    fs=set(f.tolist());t=[i for i in range(n) if i not in fs];tE=[(a,b) for a,b in E if a not in fs]
    P,y=sample(t,10,rng);q=fit(rows_cv(P,tE,rng)[0],y,H)
    for i in f:
      c=[j for j in O[i] if j not in cit[i] and (j,i) not in EX]
      if len(c)<20: continue
      s=q.predict_proba(rows([(i,j) for j in c],tE))[:,1]
      for u in np.argsort(-s)[:5]: prop.append((float(s[u]),int(i),int(c[u])))
  prop.sort(reverse=True)
  per=collections.defaultdict(list)
  for q_,i,j in prop:
    if len(per[A[i][0]])<3: per[A[i][0]].append(A[j][0])
  def pick(cond,k):
    u=collections.Counter();v=collections.Counter();o=[]
    for s,i,j in prop:
      if u[i]>=1 or v[j]>=2 or not cond(i,j): continue
      u[i]+=1;v[j]+=1;o.append([A[i][0],A[j][0],round(s,3)])
      if len(o)==k:break
    return o
  oa=pick(lambda i,j:True,24);ob=pick(lambda i,j:ar[i]!=ar[j] and rg[i]!=rg[j],24)
  nm={r[0]:r[1] for r in A}
  for t,o in(('OMISIONES',oa),('ENTRE ÁREAS',ob)):print(t,[(nm[a],nm[b],s) for a,b,s in o])
  json.dump(dict(res=res,n_train=int(sum(1 for a,b in trE)),n_test=len(Z['XGBoost']),imp=[[a,round(float(b),3)] for a,b in imp],inter=inter,omis=oa,areas=ob,ajuste=list(H),prop=per),open('modelo.json','w'),ensure_ascii=False,indent=1)
