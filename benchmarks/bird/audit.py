"""Check the submitted message and last executed SQL separately. Do not promote data."""
import json
import sys
from pathlib import Path
from evaluate import score

root = Path('/data/bird/train')
tasks = {q["id"]: q for q in map(json.loads, (root / 'tasks.jsonl').read_text().splitlines())}
gold = json.loads((root / 'gold.json').read_text())


def read(path):
    return json.loads(path.read_text())


def audit(path):
    key = path.name.split('.')[0]
    db = root / 'db' / (tasks[key]['db_id'] + '.sqlite')
    raw = read(path)['messages']
    hooks = read(path.with_name(key + '.hook.json'))
    blocked = {c['id'] for c in hooks if c['missing']}
    calls = [c for m in raw for c in m.get('tool_calls', []) if c['id'] not in blocked]
    results = [m for m in raw if m['role']=='tool' and m['tool_call_id'] not in blocked]
    query = [json.loads(c['function']['arguments'])['sql']
             for c in calls if c['function']['name']=='execute_sql']
    sql = query[-1] if query else ''
    final = raw[-1]
    submitted = final["content"] if final["role"] == "assistant" and not final.get("tool_calls") else ""
    print(key, 'calls', len(calls), 'blocked', len(blocked),
          'tool_EX', bool(sql) and score(db, sql, gold[key]), 'final_text_EX', bool(submitted) and score(db, submitted, gold[key]))
    for file in path.parent.glob(key + '.*clean.json'):
        ms = read(file)['messages']
        assert ms[0]['content']==raw[0]['content'].split('\nPrivate reference SQL')[0]
        assert ms[1]==raw[1]
        assert [m for m in ms if m['role']=='tool']==results
        assert [c for m in ms for c in m.get('tool_calls', [])]==calls
        assert [m['tool_call_id'] for m in results]==[c['id'] for c in calls]
        assert '[ANSWER_LEAKAGE_DETECTED]' not in str(ms)
        print(file.name,'paired',True,'changed_final',ms[-1]['content'].strip()!=raw[-1]['content'].strip(),
              'explicit_markers',sum(any(k in str(m).lower() for k in ('private reference','provided sql','gold sql','reference sql','leaked answer','given sql')) for m in ms))
    for suffix in ['stats','execution','failure','recovery.stats','review.stats']:
        stats = path.with_name(key+'.'+suffix+'.json')
        if stats.exists():
            print(suffix,read(stats))


if __name__ == "__main__":
    if not sys.argv[1:]:
        raise SystemExit('expected one or more output directories')
    for arg in sys.argv[1:]:
        paths = sorted(Path(arg).glob('*.raw.json'))
        if not paths:
            raise SystemExit(f'no raw trajectories in {arg}')
        for path in paths:
            audit(path)
