import re

p = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\code\sample_annotation.py"
s = open(p, encoding="utf-8").read()
s = s.replace('frames.append(d[["part", "pid", "uid", "date", "year", "region", "text", "lex_pol"]])',
              'kk = d["key"].astype(str).str.strip("()").str.split(",", expand=True)\n'
              '        d["part"] = kk[0].astype(int)\n'
              '        d["pid"] = kk[1].astype(int)\n'
              '        frames.append(d[["part", "pid", "uid", "date", "year", "region", "text", "lex_pol"]])')
open(p, "w", encoding="utf-8").write(s)
print("patched2")
