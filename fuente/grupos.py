import glob,math,collections,warnings
import numpy as np, networkx as nx
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score,adjusted_rand_score as ari
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
warnings.filterwarnings('ignore')
A=[l.rstrip('\n').split('|') for f in sorted(glob.glob('a*.txt')) for l in open(f)]
EX={l.split('|')[0]:l.strip().split('|')[1] for l in open('extras.txt')}
for r in A:
  if r[0] in EX: r[9]+=','+EX[r[0]]
I={r[0]:i for i,r in enumerate(A)};n=len(A)
con=[l.split('|')[0] for l in open('conceptos.txt') if l.count('|')==2]
art={};k=-1
for l in open('conceptos.txt'):
  if l.count('|')==1:k+=1
  else: art[l.split('|')[0]]=k
E=[(i,I[x[1:]]) for i,r in enumerate(A) for x in r[11].split(',') if x]
G=nx.Graph();G.add_nodes_from(range(n));G.add_edges_from(E)
B=np.array([[c in r[9].split(',') for c in con] for r in A],float)
X=normalize(B*np.log(n/B.sum(0)))
M=nx.to_numpy_array(G,nodelist=range(n));d=np.maximum(M.sum(1),1)
def feat(w,dim=20):  # conceptos + promedio de los vecinos en la red
  return normalize(TruncatedSVD(dim,random_state=0).fit_transform(normalize(X+w*(M@X)/d[:,None])))
def mod(l):
  return nx.community.modularity(G,[{i for i in range(n) if l[i]==c} for c in set(l)])
def within(l): return np.mean([l[a]==l[b] for a,b in E])
if __name__=='__main__':
  for nm,l in [('preguntas',[r[8] for r in A]),('disciplinas',[r[5] for r in A]),('regiones',[r[4] for r in A])]:
    print(nm,len(set(l)),'mod %.3f dentro %.2f sil %.3f'%(mod(l),within(l),silhouette_score(X,l)))
  L=nx.community.louvain_communities(G,seed=1);print('louvain',len(L),sum(len(c)>9 for c in L),'mod %.3f'%nx.community.modularity(G,L))
  for w in (0,.6,1):
    F=feat(w)
    for k in range(5,15):
      R=[KMeans(k,n_init=10,random_state=s).fit_predict(F) for s in range(6)]
      st=np.mean([ari(R[a],R[b]) for a in range(6) for b in range(a)])
      g=GaussianMixture(k,covariance_type='diag',random_state=0,n_init=2).fit_predict(F)
      print(w,k,'kmeans sil %.3f est %.2f mod %.3f dentro %.2f min %d | gmm sil %.3f'%(silhouette_score(F,R[0]),st,mod(R[0]),within(R[0]),min(np.bincount(R[0])),silhouette_score(F,g)))
