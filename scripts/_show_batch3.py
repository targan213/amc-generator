import json
from pathlib import Path

known_prev = {
    '67297c88','a7144194','c90553a4','1e979c09','0337e587','d2c59834','496e0b5b',
    '06ba8d48','2f346019','5d0828d6','350c1c78','0f0919a5','69b8d3e4','916063ea',
    '931268d9','9c50e357','42e77fd0','9abc0a5f',
}

for status in ['approved', 'needs_review', 'rejected']:
    f = Path('data/generated') / status / f'{status}.jsonl'
    if not f.exists():
        continue
    records = [json.loads(l) for l in f.read_text(encoding='utf-8').strip().splitlines() if l.strip()]
    new = [r for r in records
           if (r.get('problem') or {}).get('prompt_template_version') == 'v4'
           and r['generated_id'][:8] not in known_prev]
    if not new:
        continue
    print(f'=== {status.upper()} ({len(new)}) ===')
    for r in new:
        p = r.get('problem') or {}
        vr = r.get('verification') or {}
        tid = r['generated_id'][:8]
        topic = r['topic']
        diff = r['difficulty']
        l2 = vr.get('layer_2_ok')
        choices = p.get('choices') or {}
        ans = p.get('answer', '')
        ans_val = choices.get(ans, '')
        reasons = [x for x in (vr.get('reasons') or [])
                   if 'sympy' in x.lower() or 'judge:' in x][:2]
        text = (p.get('problem') or '')[:180].replace('\n', ' ')
        print(f'  [{tid}] {topic} d={diff} | l2={l2} | ans={ans}:{ans_val}')
        print(f'    {text}')
        for rx in reasons:
            print(f'    !! {rx[:120]}')
        print()
