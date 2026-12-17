import json, re, html, sys
nb = json.load(open(sys.argv[1]))
want = set(int(x) for x in sys.argv[2].split(',')) if len(sys.argv) > 2 else None
def strip(h):
    h = re.sub(r'<style.*?</style>', '', h, flags=re.S)
    out = []
    for r in re.findall(r'<tr>(.*?)</tr>', h, flags=re.S):
        cells = re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', r, flags=re.S)
        out.append(' | '.join(html.unescape(re.sub('<.*?>', '', c)).strip() for c in cells))
    return '\n'.join(out)
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code' or (want and i not in want): continue
    for o in c.get('outputs', []):
        if o['output_type'] == 'stream': t = ''.join(o['text'])
        elif o['output_type'] in ('execute_result', 'display_data'):
            d = o['data']
            if 'text/html' in d: t = strip(''.join(d['text/html']))
            elif 'text/markdown' in d: t = '[MD] ' + ''.join(d['text/markdown'])
            elif 'image/png' in d: t = '[image]'
            else: t = ''.join(d.get('text/plain', ''))
        else: t = f"{o.get('ename')}: {o.get('evalue')}"
        print(f'--- cell {i} ---'); print(t[:4000])
