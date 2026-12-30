# Lee ../respuestas/*.csv (los archivos que descargan los lectores) y dice qué enseñan. Uso: python3 respuestas.py
import sys;sys.path.insert(0,'.')
import csv,glob,json,itertools,collections
import numpy as np
from scipy.stats import fisher_exact
D=sys.argv[1] if len(sys.argv)>1 else '../respuestas'
K=json.load(open('ronda1.json'));L=collections.defaultdict(dict)
for f in sorted(glob.glob(D+'/*.csv')):
  for r in csv.DictReader(open(f,encoding='utf-8-sig')):
    k=int(r['pareja']);assert (K[k-1]['a'],K[k-1]['b'])==(r['a'],r['b']),(f,k);L[r['lector']][k]=r['lectura']
print('lectores',{l:len(v) for l,v in L.items()})
print('\nQué responden según el origen de la pareja (sin contar «no los conozco»)')
T=collections.defaultdict(collections.Counter)
for v in L.values():
  for k,x in v.items(): T[K[k-1]['origen']][x]+=1
for o,c in T.items():
  n=sum(c.values())-c['nose'];print(f'  {o}: fértil {c["fertil"]}/{n}, vocabulario {c["vocabulario"]}, estudiado {c["conocido"]}, no sé {c["nose"]}')
# una respuesta por pareja (mayoría) para no contar dos veces la misma pareja
def may(k):
  c=[v[k] for v in L.values() if v.get(k,'nose')!='nose'];return None if not c else sum(x=='fertil' for x in c)/len(c)
y={k:m for k in range(1,len(K)+1) if (m:=may(k)) is not None}
mo=[y[k]>.5 for k in y if K[k-1]['origen']!='al azar'];az=[y[k]>.5 for k in y if K[k-1]['origen']=='al azar']
if mo and az: print(f'\nModelo {sum(mo)}/{len(mo)} fértiles; azar {sum(az)}/{len(az)}; Fisher p={fisher_exact([[sum(mo),len(mo)-sum(mo)],[sum(az),len(az)-sum(az)]])[1]:.3f}')
for a,b in itertools.combinations(L,2):
  c=[k for k in L[a] if k in L[b] and 'nose' not in (L[a][k],L[b][k])]
  if len(c)<10: continue
  u=np.array([L[a][k]=='fertil' for k in c]);w=np.array([L[b][k]=='fertil' for k in c]);po=(u==w).mean();pe=u.mean()*w.mean()+(1-u.mean())*(1-w.mean())
  print(f'acuerdo {a}–{b}: {po:.0%} de {len(c)}, kappa {(po-pe)/(1-pe) if pe<1 else float("nan"):.2f}')
if len(y)<60: print(f'\nHay {len(y)} parejas con respuesta. Para entrenar el puntaje de fertilidad se necesitan al menos 60, con casos de ambos tipos.')
else: print('\nYa hay suficientes parejas para entrenar el puntaje de fertilidad.')
