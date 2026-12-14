# -*- coding: utf-8 -*-
import urllib.request, re, sys

URL = 'https://fate.5ch.io/test/read.cgi/gamef/1796614829/'
req = urllib.request.Request(URL, headers={'User-Agent': 'Mozilla/5.0'})
raw = urllib.request.urlopen(req).read()
print("bytes:", len(raw))
# charset detection
m = re.search(rb'charset=([A-Za-z0-9_-]+)', raw[:2000], re.I)
print("charset:", m.group(1) if m else None)
txt = raw.decode('cp932', 'replace')
print("posts(div.clear.post):", len(re.findall(r'class="clear post"', txt)))
# find a post block and dump it
i = txt.find('class="clear post"')
# extend to the </div> that closes the post div: crude approach, dump 2500 chars
blk = txt[i-400:i+3000]
open('probe_block.txt', 'w', encoding='utf-8').write(blk)
print("wrote probe_block.txt")
