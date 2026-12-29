set -e
cd "$(dirname "$0")"; python3 derive.py >/dev/null
python3 - <<'P'
import json
d=open('red.min.json').read().replace('</','<\\/');n=len(json.loads(d.replace('<\\/','</'))['a'])
open('../index.html','w').write(open('template.html').read().replace('/*DATA*/',d).replace('__N__',str(n)))
P
