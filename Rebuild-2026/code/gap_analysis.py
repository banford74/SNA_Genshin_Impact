import json, csv, re, os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
th = json.load(open(os.path.join(BASE, 'kako', 'genshin_threads.json'), encoding='utf-8'))
print('kako threads:', len(th))

def part(t):
    m = re.search(r'part(\d+)', t)
    return int(m.group(1)) if m else -1

crawled = set()
for r in csv.DictReader(open(os.path.join(BASE, 'crawl', 'threads.csv'), encoding='utf-8-sig')):
    crawled.add(r['thread_id'])
print('crawled threads:', len(crawled))

kako_ids = {str(x['tid']) for x in th}
missing = [x for x in th if str(x['tid']) not in crawled]
mp = sorted({part(x['title']) for x in missing})
print('missing:', len(missing))
print('missing parts:', mp)
print('crawled in kako:', len(crawled & kako_ids))
non_kako_crawled = crawled - kako_ids
print('crawled not in kako:', len(non_kako_crawled))
json.dump([{'tid': x['tid'], 'part': part(x['title']), 'title': x['title']} for x in missing],
          open(os.path.join(BASE, 'kako', 'missing_threads.json'), 'w', encoding='utf-8'),
          ensure_ascii=False, indent=0)
print('saved missing_threads.json')
