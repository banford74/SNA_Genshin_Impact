"""build_online.py — 生成 Apps Script 版 Index.html（内联 app.js 与 594 条数据）

用法：python build_online.py
输出：apps_script/Index.html（配合同目录 Code.gs 粘贴进 Apps Script 项目）
"""
import io
import json
import re

HERE = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\paper\annotation\online"

app = io.open(HERE + r"\app.js", encoding="utf-8").read()
data = json.load(io.open(HERE + r"\data.json", encoding="utf-8"))
html = io.open(HERE + r"\index.html", encoding="utf-8").read()

bootstrap = (
    "<script>\n"
    "var SERVER_MODE = true;\n"
    "var DATA = " + json.dumps(data, ensure_ascii=False, indent=0) + ";\n"
    "window.AnnotBackend = {\n"
    "  load: function (coder) { return new Promise(function (res, rej) {"
    " google.script.run.withSuccessHandler(res).withFailureHandler(rej).getAnnotations(coder); }); },\n"
    "  save: function (coder, cid, rec) { return new Promise(function (res, rej) {"
    " google.script.run.withSuccessHandler(res).withFailureHandler(rej).submitAnnotation(coder, cid, rec); }); }\n"
    "};\n"
    "</script>\n"
    "<script>\n" + app + "\n</script>\n"
    "<script>\n"
    "startAnnot();\n"
    "if (/[?&]admin=1/.test(location.search)) {\n"
    "  var b = document.createElement('button'); b.textContent = '管理员：导出全部 + κ';\n"
    "  b.onclick = function () {\n"
    "    google.script.run.withSuccessHandler(function (r) {\n"
    "      var blob = new Blob([JSON.stringify(r.rows, null, 1)], { type: 'application/json' });\n"
    "      var a = document.createElement('a'); a.href = URL.createObjectURL(blob);\n"
    "      a.download = 'annotations-all.csvlike.json'; a.click();\n"
    "    }).adminExport();\n"
    "    google.script.run.withSuccessHandler(function (s) {\n"
    "      alert('一致性：n=' + s.n + ' agreement=' + (s.agreement || 0).toFixed(3) + ' kappa=' + (s.kappa || 0).toFixed(3));\n"
    "    }).adminStats();\n"
    "  };\n"
    "  document.querySelector('header').appendChild(b);\n"
    "}\n"
    "</script>"
)

pattern = re.compile(r"<script>\s*// 载入数据.*?</script>", re.S)
assert pattern.search(html), "index.html 数据加载块未找到"
html = pattern.sub(bootstrap, html)
html = html.replace("<title>亚文化情感标注 · ACG 5ch（594 条）</title>",
                    "<title>亚文化情感标注（Apps Script）</title>")

out = HERE + r"\apps_script\Index.html"
io.open(out, "w", encoding="utf-8").write(html)
print("wrote", out, len(html), "chars")
