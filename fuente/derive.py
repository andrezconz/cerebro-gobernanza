import glob,json,math,collections,itertools,csv,os,random
import networkx as nx, numpy as np
from sklearn.metrics import roc_auc_score
A=[]
for f in sorted(glob.glob('a*.txt')):
  for l in open(f): A.append(l.rstrip('\n').split('|'))
EX={l.split('|')[0]:l.strip().split('|')[1] for l in open('extras.txt')}
for r in A:
  if r[0] in EX: r[9]+=','+EX[r[0]]
I={r[0]:i for i,r in enumerate(A)}
artes=[];con=[]
for l in open('conceptos.txt'):
  r=l.strip().split('|')
  if len(r)==2: artes.append(r)
  else: con.append(r+[len(artes)-1])
E=[]
for i,r in enumerate(A):
  for x in filter(None,r[11].split(',')): E.append((i,I[x[1:]],1 if x[0]=='+' else 0))
G=nx.Graph();G.add_nodes_from(range(len(A)));G.add_edges_from((a,b) for a,b,_ in E)
n=len(A);df=collections.Counter(c for r in A for c in r[9].split(','));idf={c:math.log(n/df[c]) for c in df}
S=[set(r[9].split(',')) for r in A]
def sim(i,j):
  w=sum(idf[c] for c in S[i]&S[j]); ni=math.sqrt(sum(idf[c]**2 for c in S[i]));nj=math.sqrt(sum(idf[c]**2 for c in S[j]))
  return sum(idf[c]**2 for c in S[i]&S[j])/(ni*nj)
W={'Gr','Ro','Eu','NA','Oc'}
Y=[int(r[7]) for r in A]
near=[set(nx.single_source_shortest_path_length(G,i,cutoff=2)) for i in range(n)]
cand=[]
for i,j in itertools.combinations(range(n),2):
  if len(S[i]&S[j])<2 or j in near[i]: continue
  a,b=A[i],A[j];gap=abs(Y[i]-Y[j])
  if gap<100 or a[5]==b[5] or a[4]==b[4]: continue
  s=sim(i,j)+(.15 if a[8]==b[8] else 0)+(.2 if (a[4] in W)!=(b[4] in W) else 0)+min(gap,2000)/10000
  cand.append((round(s,3),i,j))
cand.sort(reverse=True)
use=collections.Counter();top=[]
for s,i,j in cand:
  if use[i]>=2 or use[j]>=2 or frozenset((i,j)) in {frozenset((I[r['desde']],I[r['hacia']])) for r in csv.DictReader(open('verificadas.csv'))}: continue
  use[i]+=1;use[j]+=1
  if Y[i]>Y[j]:i,j=j,i
  top.append([i,j,[c for c in A[i][9].split(',') if c in S[j]]])
  if len(top)==120:break
# línea base: ¿el parecido de conceptos anticipa las relaciones conocidas?
random.seed(7);pos=[(a,b) for a,b,_ in E];ps=set(pos)|{(b,a) for a,b in pos};neg=[]
while len(neg)<len(pos)*5:
  a,_=random.choice(pos);b=random.randrange(n)
  if b!=a and Y[b]<=Y[a] and (a,b) not in ps: neg.append((a,b))
auc=roc_auc_score([1]*len(pos)+[0]*len(neg),[sim(*p) for p in pos+neg])
voces=[l.rstrip('\n').split('|') for l in open('voces.txt')]
# grupos: K-means sobre conceptos y vecinos en la red
import grupos as K
from sklearn.manifold import TSNE
F=K.feat(1);km=K.KMeans(10,n_init=300,random_state=7).fit(F);lab=km.labels_;dist=km.transform(F)
GR=[l.strip().split('|') for l in open('grupos.txt')];pos_={lab[I[g[0]]]:k for k,g in enumerate(GR)}
assert len(pos_)==10,'dos anclas cayeron en el mismo grupo: revisar grupos.txt'
from sklearn.metrics import silhouette_score,adjusted_rand_score
firm=[round(float(silhouette_score(F,lab)),2),round(float(np.mean([adjusted_rand_score(lab,K.KMeans(10,n_init=30,random_state=s).fit_predict(F)) for s in range(20,26)])),2)]
ordd=np.argsort(dist,1);g1=[pos_[l] for l in lab];g2=[pos_[o[1]] if dist[i,o[0]]/dist[i,o[1]]>.85 else -1 for i,o in enumerate(ordd)]
SS=.6*(K.X@K.X.T)+.4*(F@F.T);nn=[]
for i in range(n):
  c=[j for j in np.argsort(-SS[i]) if j!=i and not G.has_edge(i,j)][:4];nn.append([int(j) for j in c])
P2=TSNE(2,perplexity=28,random_state=4,metric='cosine',init='pca').fit_transform(F);P2=(P2-P2.min(0))/(P2.max(0)-P2.min(0))
ar=[r[5] for r in A];m2=2*len(E);dg=collections.Counter()
for a,b,_ in E: dg[ar[a]]+=1;dg[ar[b]]+=1
US=json.load(open('uso.json'));MO=json.load(open('modelo.json'))
UB=dict(t=US['titulos'],r=US['revistas'],f=US['fecha'],c={k:[v[0],v[1],v[2] if v[3]>=15 else 'pocos',v[3],US['lecturas'][k]] for k,v in US['conceptos'].items()})
MO['prop']={k:[I[x] for x in v] for k,v in MO['prop'].items()}
for q in('omis','areas'): MO[q]=[[I[a],I[b],s] for a,b,s in MO[q]]
VR=list(csv.DictReader(open('verificadas.csv')));VF={frozenset((I[r['desde']],I[r['hacia']])):r['fuente'] for r in VR};EM=json.load(open('examen.json'));PU=json.load(open('puentes.json'))
MO['prop']={k:[x for x in v if frozenset((I[k],x)) not in VF] for k,v in MO['prop'].items()};nn=[[j for j in v if frozenset((i,j)) not in VF] for i,v in enumerate(nn)]
D=dict(a=[[r[0],r[1],int(r[2]) if r[2] else None,int(r[3]) if r[3] else None,r[4],r[5],r[6],int(r[7]),r[8],r[9].split(','),r[10],g1[i],g2[i],nn[i],round(float(P2[i][0]),3),round(float(P2[i][1]),3)] for i,r in enumerate(A)],g=[g[1:] for g in GR],firm=firm,ronda=[[I[x['a']],I[x['b']]] for x in json.load(open('ronda1.json'))],uso=UB,mod=MO,ex=EM,ver=[[I[r['desde']],I[r['hacia']],r['tipo'],r['fuente'],r['seccion'],r['nota']] for r in VR],dg=dg,e=E,artes=artes,con=con,x=top,v=voces,auc=round(auc,2),nc=len(cand),pu=[[I[x['a']],[I[k] for k in x['por']],I[x['c']],x['tipo']] for x in PU['puentes']],put=PU['prueba'],pun=[PU['posibles'],PU['lejanos']])
os.makedirs('../datos',exist_ok=True)
with open('../datos/puentes.csv','w',newline='') as f:
  w_=csv.writer(f,lineterminator='\n');w_.writerow(['autor_a','intermediarios','autor_c','tramos_con_fuente','tipo'])
  for x in PU['puentes']: w_.writerow([A[I[x['a']]][1],'; '.join(A[I[k]][1] for k in x['por']),A[I[x['c']]][1],x['fuentes'],x['tipo']])
json.dump(D,open('red.min.json','w'),ensure_ascii=False,separators=(',',':'))
pub=dict(estado='Fichas redactadas de memoria por un modelo de lenguaje; pendientes de cotejo con las fuentes',autores=[dict(id=r[0],nombre=r[1],nacimiento=r[2],muerte=r[3],region=r[4],disciplina=r[5],obra=r[6],anio=r[7],pregunta=r[8],conceptos=r[9],postura=r[10],grupo=GR[r[11]][1],grupo_vecino=GR[r[12]][1] if r[12]>=0 else '',cotejado=False) for r in D['a']],relaciones=[dict(desde=A[a][0],hacia=A[b][0],tipo='retoma' if t else 'discute',cotejado=frozenset((a,b)) in VF,fuente=VF.get(frozenset((a,b)),'')) for a,b,t in E],conceptos=[dict(id=c[0],nombre=c[1],definicion=c[2],arte=artes[c[3]][0]) for c in con],cruces=[dict(a=A[i][0],b=A[j][0],comparten=c,estado='por leer') for i,j,c in top],voces=[dict(zip('id nombre pueblo region disciplina pregunta conceptos postura registro'.split(),v)) for v in voces])
json.dump(pub,open('../datos/red.json','w'),ensure_ascii=False,indent=1)
def w(f,k):
  o=csv.DictWriter(open('../datos/'+f,'w',newline='',encoding='utf-8-sig'),pub[k][0].keys());o.writeheader()
  for d in pub[k]: o.writerow({a:(';'.join(b) if isinstance(b,list) else b) for a,b in d.items()})
w('autores.csv','autores');w('relaciones.csv','relaciones');w('conceptos.csv','conceptos');w('cruces.csv','cruces')
pub['uso']=[dict(concepto=k,titulos_por_mil_2014_2017=v[0],titulos_por_mil_2023_2026=v[1],tendencia=v[2],titulos_recientes=v[3]) for k,v in UB['c'].items()];w('uso-academico.csv','uso');open('../datos/relaciones-con-fuente.csv','w').write(open('verificadas.csv').read())
ds=sum(A[a][8]!=A[b][8] for a,b,_ in E)
print(n,len(E),len(cand),len(top),'auc',auc,'comp',len(max(nx.connected_components(G),key=len)))
for i,j,c in top[:14]+top[-6:]: print(A[i][1],Y[i],'|',A[j][1],Y[j],c)

print(collections.Counter(g1),sum(x>=0 for x in g2))
ks=sorted(set(ar));pr={k:K.X[[i for i in range(n) if ar[i]==k]].mean(0) for k in ks};ob=collections.Counter(tuple(sorted((ar[a],ar[b]))) for a,b,_ in E)
q=[]
for a,b in itertools.combinations(ks,2):
  q.append((round(float(pr[a]@pr[b]/np.linalg.norm(pr[a])/np.linalg.norm(pr[b])),2),ob[(a,b)],round(dg[a]*dg[b]/m2,1),a,b))
q.sort(reverse=True);print([x for x in q if x[2]>=3 and x[1]<.6*x[2]][:10])
