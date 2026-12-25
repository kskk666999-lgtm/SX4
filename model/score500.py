import re,json,csv,unicodedata,statistics,math
from fractions import Fraction
from pathlib import Path
def parse(s,strict):
    s=unicodedata.normalize('NFKC',s).strip().replace('−','-')
    if strict:return s.rpartition('【最终答案】')[2].strip()
    line=s.replace('**','').splitlines()[-1].strip() if s else ''
    line=re.sub(r'^(?:【最终答案】|最终答案|答案)\s*[:：]?\s*','',line).rstrip('。.')
    return line.replace('\\boxed{','').strip(' {}$【】')
def same(s,t):
    try:return Fraction(s)==Fraction(t)
    except (ValueError,ZeroDivisionError):return False
def score(folder):
    folder=Path(folder)
    keys={q['id']:q for q in json.loads((folder/'answers.json').read_text(encoding='utf8'))}
    out={};rows=[];summary={}
    for p in sorted((folder/'results').glob('*.json')):
        run=json.loads(p.read_text(encoding='utf8'));k=run['group']
        group=out.setdefault(k,{})
        for x in run['rows']:
            i=x['id'];assert i in keys and i not in group
            q=keys[i];s=x['reply']
            strict,relaxed=[not x['cut'] and same(parse(s,b),q['answer']) for b in (True,False)]
            group[i]=strict
            rows.append([i,k,q['level'],q['question'],q['answer'],int(strict),int(relaxed),x['thinking_tokens'],x['answer_tokens'],int(x['forced']),int(x['cut']),("'"+s if s.startswith(('=','+','-','@')) else s)])
        o=summary.setdefault(k,dict(seconds=0,peak=0))
        o['seconds']+=run['seconds'];o['peak']=max(o['peak'],run['peak_GiB'])
    for k,g in out.items():
        scores=[row for row in rows if row[1]==k]
        summary[k].update(n=len(g),correct=sum(g.values()),relaxed=sum(r[6] for r in scores),forced=sum(r[9] for r in scores),cut=sum(r[10] for r in scores),mean_thinking=statistics.mean(r[7] for r in scores),by_level={t:[sum(r[5] for r in scores if r[2]==t),sum(r[2]==t for r in scores)] for t in sorted(set(r[2] for r in scores))})
    for name in ['base','linear','silu']:
        u=out.get(name+'0',{});v=out.get(name+'1',{});ids=set(u)&set(v)
        summary[name+'_paired']=dict(n=len(ids),gained=sum(v[i] and not u[i] for i in ids),lost=sum(u[i] and not v[i] for i in ids))
    with (folder/'answers_scored.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('编号 组别 档位 题目 正确答案 严格正确 宽松正确 思考长度 回答长度 强制结束思考 未完成 可见回答'.split());w.writerows(sorted(rows))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
    return summary
if __name__=='__main__':print(score(Path(__file__).resolve().parent))
