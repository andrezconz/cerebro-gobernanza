import glob,collections
C="ley natural soberania estado ciudadania lenguaje interpretacion propiedad constitucion razon conocimiento metodo causalidad escepticismo verdad informacion expertos complementariedad deliberacion poder legitimidad conflicto hegemonia revolucion opinion reconocimiento resistencia justicia valor mercado trabajo desigualdad desarrollo eleccion probabilidad hacienda instituciones burocracia jerarquia red poderes federalismo territorio ciudad diseno armonia virtud amistad comunidad cuidado cooperacion reciprocidad ritual dignidad cambio ciclo incertidumbre complejidad emergencia observador entrelazamiento posibilidad naturaleza".split()
P="mando norma reparto comunes saber incierto desacuerdo orden persona vinculo".split()
A={};n=0
for f in sorted(glob.glob('a*.txt')):
  for i,l in enumerate(open(f),1):
    r=l.rstrip('\n').split('|')
    if len(r)!=12: print(f,i,len(r),r[0]);continue
    if r[0] in A: print('dup',r[0])
    A[r[0]]=r
    if r[8] not in P: print('prob',r[0],r[8])
    for c in r[9].split(','):
      if c not in C: print('con',r[0],c)
    if len(set(r[9].split(',')))!=3: print('3?',r[0])
E=0;deg=collections.Counter()
for k,r in A.items():
  for x in filter(None,r[11].split(',')):
    t=x[1:]
    if t not in A: print('ref',k,x);continue
    E+=1;deg[k]+=1;deg[t]+=1
    a,b=A[k],A[t]
    if a[2] and b[2] and int(a[2])<int(b[2])-12: print('anacron',k,a[2],t,b[2])
    if int(a[7])<int(b[2] or -999)+15: print('imposible',k,a[7],t,b[2])
names=collections.Counter(r[1] for r in A.values());print([x for x in names if names[x]>1])
print(len(C),len(A),E,'aislados',sum(1 for k in A if deg[k]==0))
cc=collections.Counter(c for r in A.values() for c in r[9].split(','));print(cc.most_common()[-12:],cc.most_common(5))
print(collections.Counter(r[4] for r in A.values()),collections.Counter(r[8] for r in A.values()),collections.Counter(r[5] for r in A.values()))
