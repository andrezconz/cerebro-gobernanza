import glob,json,math,collections,itertools,csv,os,random
import networkx as nx, numpy as np
from sklearn.metrics import roc_auc_score
A=[]
for f in sorted(glob.glob('a*.txt')):
  for l in open(f): A.append(l.rstrip('\n').split('|'))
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
  if use[i]>=2 or use[j]>=2: continue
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
D=dict(a=[[r[0],r[1],int(r[2]) if r[2] else None,int(r[3]) if r[3] else None,r[4],r[5],r[6],int(r[7]),r[8],r[9].split(','),r[10]] for r in A],e=E,artes=artes,con=con,x=top,v=voces,auc=round(auc,2),nc=len(cand))
os.makedirs('../datos',exist_ok=True)
json.dump(D,open('red.min.json','w'),ensure_ascii=False,separators=(',',':'))
pub=dict(estado='Fichas redactadas de memoria por un modelo de lenguaje; pendientes de cotejo con las fuentes',autores=[dict(id=r[0],nombre=r[1],nacimiento=r[2],muerte=r[3],region=r[4],disciplina=r[5],obra=r[6],anio=r[7],pregunta=r[8],conceptos=r[9],postura=r[10],cotejado=False) for r in D['a']],relaciones=[dict(desde=A[a][0],hacia=A[b][0],tipo='retoma' if t else 'discute',cotejado=False) for a,b,t in E],conceptos=[dict(id=c[0],nombre=c[1],definicion=c[2],arte=artes[c[3]][0]) for c in con],cruces=[dict(a=A[i][0],b=A[j][0],comparten=c,estado='por leer') for i,j,c in top],voces=[dict(zip('id nombre pueblo region disciplina pregunta conceptos postura registro'.split(),v)) for v in voces])
json.dump(pub,open('../datos/red.json','w'),ensure_ascii=False,indent=1)
def w(f,k):
  o=csv.DictWriter(open('../datos/'+f,'w',newline='',encoding='utf-8-sig'),pub[k][0].keys());o.writeheader()
  for d in pub[k]: o.writerow({a:(';'.join(b) if isinstance(b,list) else b) for a,b in d.items()})
w('autores.csv','autores');w('relaciones.csv','relaciones');w('conceptos.csv','conceptos');w('cruces.csv','cruces')
ds=sum(A[a][8]!=A[b][8] for a,b,_ in E)
print(n,len(E),len(cand),len(top),'auc',auc,'comp',len(max(nx.connected_components(G),key=len)))
for i,j,c in top[:14]+top[-6:]: print(A[i][1],Y[i],'|',A[j][1],Y[j],c)
