from pathlib import Path
import math,json,hashlib,csv,collections
from score500 import parse,same
m=Path(__file__).resolve().parent
d=m.parent/'dataset'
load=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
log=load(m/'commit.json')
assert log['step']==32 and log['signature'][0]==sha(d/'train.json') and log['signature'][2]==sha(m/'pilot.py')
assert load(m/'selection.json')['dev_sha256']==sha(d/'dev.json')
w=m/'adapter_model.safetensors'
assert sha(w)=='34124c1c8387e9945e6ca0a24f92ffff61527d05cf896ae1b32cbfc953f52559'
with w.open('rb') as f:
    header=json.loads(f.read(int.from_bytes(f.read(8),'little')))
header.pop('__metadata__',None)
assert len(header)==96 and sum(math.prod(x['shape']) for x in header.values())==7864320
a,b,c=[load(d/(x+'.json')) for x in ('train','dev','test')]
assert [len(a),len(b),len(c)]==[500,50,500]
for x,y in [(a,b),(a,c),(b,c)]:
    assert not {i['question'] for i in x}.intersection(i['question'] for i in y)
def read(name):
    with (d/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
rows=read('逐题结果.csv')
pair=read('配对逐题.csv')
assert len(rows)==500 and len(pair)==300
assert {r['题号']:r['题目'] for r in rows}=={r['id']:r['question'] for r in c}
for model,rs in [('SX4',rows),('SX4',pair),('基座',pair)]:
    for r in rs:
        ok=r[model+'截断或未闭合']=='0' and same(parse(r[model+'回答'].removeprefix(chr(39)),True),r['参考答案'].removeprefix(chr(39)))
        assert int(ok)==int(r[model+'正确']),r['题号']
    print(model,len(rs),sum(int(r[model+'正确']) for r in rs),sum(int(r[model+x+'长度']) for r in rs for x in ['思考','回答']))
print(collections.Counter((r['基座正确'],r['SX4正确']) for r in pair))

