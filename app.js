/* app.js — 在线标注器（GitHub Pages 与 Google Apps Script 共用）
 * 数据：window.DATA（数组，每项 {cid,region,year,part,pid,date,text,len}）
 * 后端：window.AnnotBackend = { load(coder)->Promise<{cid:rec}>, save(coder,cid,rec)->Promise }
 *       不提供时退化为 localStorage（Pages 版）。
 */
(function () {
  "use strict";

  var SENT = [
    { k: "positive", label: "正面", color: "#2e7d32", bg: "#c8e6c9" },
    { k: "neutral", label: "中性", color: "#616161", bg: "#e0e0e0" },
    { k: "negative", label: "负面", color: "#c62828", bg: "#ffcdd2" }
  ];
  var EMO = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"];
  var EMO_ZH = { anger: "愤怒", anticipation: "期待", disgust: "厌恶", fear: "恐惧", joy: "喜悦", sadness: "悲伤", surprise: "惊讶", trust: "信任" };
  var FLAG_ZH = { politics: "政治", culture: "文化", borderline: "边缘" };

  var state = {
    coder: localStorage.getItem("ann:coder") || "coder1",
    items: (window.DATA || []).slice(),
    ann: {},          // cid -> record
    idx: 0,
    filter: "all",
    query: ""
  };

  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function now() { return new Date().toISOString(); }

  function storeKey() { return "ann:data:" + state.coder; }
  function persistLocal() { try { localStorage.setItem(storeKey(), JSON.stringify(state.ann)); } catch (e) {} }

  function saveItem(cid, rec) {
    state.ann[cid] = rec;
    persistLocal();
    if (window.AnnotBackend && window.AnnotBackend.save) {
      window.AnnotBackend.save(state.coder, cid, rec).then(function () {
        setSync("云端已保存 " + new Date().toLocaleTimeString());
      }).catch(function () {
        flash("云端保存失败，已存本地");
        setSync("云端失败 · 本地已存", "#c62828");
      });
    }
    renderList(); renderDetail(); renderProgress();
  }

  function setSync(msg, color) {
    var el = $("sync"); if (!el) return;
    el.textContent = msg; el.style.color = color || "";
  }

  function flash(msg) {
    var el = $("flash");
    el.textContent = msg; el.style.opacity = "1";
    clearTimeout(flash.t); flash.t = setTimeout(function () { el.style.opacity = "0"; }, 2200);
  }

  function done(cid) { return !!state.ann[cid] && !!state.ann[cid].sentiment; }

  /* 把 data.json 里的预填（LLM 预标）变成“待复核”的初始记录：
     只填补还没有记录的 cid；时间戳用 epoch，保证云端/本地的人类结果优先覆盖。 */
  function applyPrefill() {
    var n = 0;
    state.items.forEach(function (it) {
      if (!it.prefill || !it.prefill.sent || state.ann[it.cid]) return;
      state.ann[it.cid] = {
        sentiment: it.prefill.sent, emotions: (it.prefill.emo || []).slice(),
        confident: true, confidence: it.prefill.conf || 0, note: it.prefill.note || "",
        reviewed: false, ts: "1970-01-01T00:00:00.000Z"
      };
      n++;
    });
    if (n) { persistLocal(); flash("已自动埋入 " + n + " 条 LLM 预填，改动即算复核"); }
    return n;
  }

  function reviewedCount() {
    var n = 0;
    state.items.forEach(function (it) {
      var r = state.ann[it.cid];
      if (r && r.sentiment && r.reviewed !== false) n++;
    });
    return n;
  }

  function filtered() {
    var q = state.query.trim().toLowerCase();
    return state.items.filter(function (it) {
      if (state.filter === "todo" && done(it.cid)) return false;
      if (state.filter === "done" && !done(it.cid)) return false;
      if (state.filter === "uncertain" && !(state.ann[it.cid] && state.ann[it.cid].confident === false)) return false;
      if (state.filter === "flag" && !it.flag) return false;
      if (q && it.cid.toLowerCase().indexOf(q) < 0 && (it.text || "").toLowerCase().indexOf(q) < 0) return false;
      return true;
    });
  }

  function current() {
    var list = filtered();
    if (!list.length) return null;
    if (state.idx >= list.length) state.idx = list.length - 1;
    return list[state.idx];
  }

  function renderList() {
    var list = filtered();
    var box = $("list");
    box.innerHTML = list.map(function (it, i) {
      var rec = state.ann[it.cid];
      var cls = i === state.idx ? "item sel" : "item";
      var tag = rec && rec.sentiment ? '<span class="tag ' + rec.sentiment + '">' + rec.sentiment + "</span>" : "";
      var flag = it.flag ? ' <span class="tag flag">' + (FLAG_ZH[it.subtype] || "文化/政治") + "</span>" : "";
      return '<div class="' + cls + '" data-i="' + i + '" data-cid="' + esc(it.cid) + '">' +
        '<div class="meta">' + esc(it.region) + " · " + esc(it.year) + " · " + esc(it.cid) + " " + tag + flag + "</div>" +
        '<div class="snippet">' + esc((it.text || "").slice(0, 60)) + "</div></div>";
    }).join("") || '<div class="empty">没有匹配的帖子</div>';
    Array.prototype.forEach.call(box.children, function (el) {
      if (!el.dataset.cid) return;
      el.addEventListener("click", function () {
        var c = el.dataset.cid;
        var l = filtered();
        state.idx = l.findIndex(function (x) { return x.cid === c; });
        renderList(); renderDetail();
      });
    });
  }

  function renderProgress() {
    var total = state.items.length, d = 0;
    state.items.forEach(function (it) { if (done(it.cid)) d++; });
    var pct = total ? Math.round((d * 100) / total) : 0;
    var rv = reviewedCount();
    $("bar").style.width = pct + "%";
    $("prog").textContent = d + " / " + total + "（" + pct + "%）" + (d > rv ? " · 人工已复核 " + rv : "");
  }

  function renderDetail() {
    var it = current();
    var rec = it ? state.ann[it.cid] : null;
    if (!it) { $("detail").innerHTML = '<div class="empty">没有可标注的帖子</div>'; return; }
    var html = "";
    html += '<div class="head"><div class="row1">' + esc(it.region) + " · " + esc(it.year) + " · " + esc(it.date) + "</div>";
    html += '<div class="row2">cid: <code>' + esc(it.cid) + "</code> · part " + esc(it.part) + " · pid " + esc(it.pid) + " · " + esc(it.len) + " 字" +
      (rec && rec.reviewed === false ? ' · <b style="color:#b26a00">LLM 预填，待复核</b>' : "") + "</div></div>";
    if (it.flag) html += '<div class="flagbox">需重点复核（文化/政治）：<b>' + esc(FLAG_ZH[it.subtype] || "文化/政治") + "</b> · " + esc(it.why || "") + "</div>";
    html += '<div class="post" id="postText">' + esc(it.text) + "</div>";
    html += '<div class="q">情感（必答）</div><div class="row">';
    SENT.forEach(function (s) {
      var on = rec && rec.sentiment === s.k ? " on" : "";
      html += '<button class="sent ' + s.k + on + '" data-s="' + s.k + '" style="--c:' + s.color + ";--b:" + s.bg + '">' + s.label + "</button>";
    });
    html += "</div>";
    html += '<label class="chk"><input type="checkbox" id="unc"' + (rec && rec.confident === false ? " checked" : "") + "> 这条我不确定（进分歧审）</label>";
    html += '<div class="q">情绪词汇（命中才选，可多选）</div><div class="chips">';
    EMO.forEach(function (e) {
      var on = rec && rec.emotions && rec.emotions.indexOf(e) >= 0 ? " on" : "";
      html += '<button class="chip' + on + '" data-e="' + e + '">' + EMO_ZH[e] + " " + e + "</button>";
    });
    html += "</div>";
    html += '<div class="q">置信度</div><div class="row">';
    [1, 2, 3].forEach(function (c) {
      var on = rec && rec.confidence === c ? " on" : "";
      html += '<button class="conf' + on + '" data-c="' + c + '">' + (c === 1 ? "低" : c === 2 ? "中" : "高") + "</button>";
    });
    html += "</div>";
    html += '<textarea id="note" placeholder="可选：注释、多义/反讽/黑话用法、为何难判">' + esc(rec && rec.note || "") + "</textarea>";
    html += '<div class="nav"><button id="prev">← 上一条 (k)</button><span class="pos">' + (state.idx + 1) + " / " + filtered().length + '</span><button id="next">下一条 (j) →</button></div>';
    $("detail").innerHTML = html;

    var cur = it.cid;
    function base() {
      var r = state.ann[cur] || {};
      return {
        sentiment: r.sentiment || "", emotions: (r.emotions || []).slice(),
        confident: r.confident === undefined ? true : r.confident,
        confidence: r.confidence || 0, note: r.note || "", ts: now()
      };
    }
    function commit(patch) {
      var r = base(); Object.assign(r, patch); r.reviewed = true; saveItem(cur, r);
      if (patch.sentiment) { state.idx++; renderList(); renderDetail(); }
    }
    Array.prototype.forEach.call($("detail").querySelectorAll(".sent"), function (b) {
      b.addEventListener("click", function () { commit({ sentiment: b.dataset.s }); });
    });
    Array.prototype.forEach.call($("detail").querySelectorAll(".chip"), function (b) {
      b.addEventListener("click", function () {
        var r = base(); var e = b.dataset.e;
        var i = r.emotions.indexOf(e);
        if (i >= 0) r.emotions.splice(i, 1); else r.emotions.push(e);
        saveItem(cur, r);
      });
    });
    Array.prototype.forEach.call($("detail").querySelectorAll(".conf"), function (b) {
      b.addEventListener("click", function () { commit({ confidence: Number(b.dataset.c) }); });
    });
    $("unc").addEventListener("change", function () { commit({ confident: !$("unc").checked }); });
    $("note").addEventListener("blur", function () { commit({ note: $("note").value.trim() }); });
    $("prev").addEventListener("click", goPrev); $("next").addEventListener("click", goNext);
  }

  function goNext() { var l = filtered(); if (state.idx < l.length - 1) { state.idx++; renderList(); renderDetail(); } }
  function goPrev() { if (state.idx > 0) { state.idx--; renderList(); renderDetail(); } }

  function exportJSON() {
    var out = { coder: state.coder, items: {}, exportedAt: now() };
    state.items.forEach(function (it) { var r = state.ann[it.cid]; if (r && r.sentiment) out.items[it.cid] = r; });
    out.count = Object.keys(out.items).length;
    var blob = new Blob([JSON.stringify(out, null, 1)], { type: "application/json" });
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "annotations-" + state.coder + "-" + new Date().toISOString().slice(0, 10) + ".json";
    a.click();
    flash("已导出 " + out.count + " 条");
  }

  function importJSON(file) {
    var fr = new FileReader();
    fr.onload = function () {
      try {
        var obj = JSON.parse(fr.result);
        if (obj.coder && obj.coder !== state.coder) { if (!confirm("文件来自 " + obj.coder + "，继续以其为准？")) return; state.coder = obj.coder; localStorage.setItem("ann:coder", state.coder); $("coder").value = state.coder; }
        var n = 0;
        Object.keys(obj.items || {}).forEach(function (cid) { state.ann[cid] = obj.items[cid]; n++; });
        persistLocal(); renderList(); renderDetail(); renderProgress(); flash("导入 " + n + " 条");
      } catch (e) { alert("导入失败：" + e.message); }
    };
    fr.readAsText(file);
  }

  function bind() {
    $("coder").addEventListener("change", function () {
      if (Object.keys(state.ann).length && !confirm("切换标注员将载入其数据，当前未导出数据仍在本地保存。继续？")) { $("coder").value = state.coder; return; }
      switchCoder(this.value);
    });
    $("search").addEventListener("input", function () { state.query = this.value; state.idx = 0; renderList(); });
    $("filter").addEventListener("change", function () { state.filter = this.value; state.idx = 0; renderList(); });
    $("export").addEventListener("click", exportJSON);
    var sb = $("syncBtn");
    if (sb) sb.addEventListener("click", function () {
      function merge(remote) {
        var n = 0;
        Object.keys(remote || {}).forEach(function (cid) {
          if (!state.ann[cid] || (remote[cid].ts || "") > (state.ann[cid].ts || "")) { state.ann[cid] = remote[cid]; n++; }
        });
        persistLocal(); renderList(); renderDetail(); renderProgress();
        flash("已从云端合并 " + n + " 条");
      }
      if (!window.AnnotBackend || !window.AnnotBackend.load) {
        if (!window.BACKEND_URL) { flash("当前为本地模式，无云端可同步"); return; }
        connectBackend(function (ok) {
          if (!ok) { flash("云端仍不可达，请检查网络或部署版本"); return; }
          window.AnnotBackend.load(state.coder).then(merge).catch(function () { flash("云端同步失败"); });
        });
        return;
      }
      window.AnnotBackend.load(state.coder).then(merge).catch(function () { flash("云端同步失败"); });
    });
    $("file").addEventListener("change", function () { if (this.files[0]) importJSON(this.files[0]); this.value = ""; });
    document.addEventListener("keydown", function (e) {
      if (/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return;
      if (e.key === "j") goNext();
      if (e.key === "k") goPrev();
      if (e.key === "1") { var it = current(); if (it) saveItem(it.cid, Object.assign(baseRec(it.cid), { sentiment: "positive", reviewed: true, ts: now() })); state.idx++; renderList(); renderDetail(); }
      if (e.key === "2") { var it2 = current(); if (it2) saveItem(it2.cid, Object.assign(baseRec(it2.cid), { sentiment: "neutral", reviewed: true, ts: now() })); state.idx++; renderList(); renderDetail(); }
      if (e.key === "3") { var it3 = current(); if (it3) saveItem(it3.cid, Object.assign(baseRec(it3.cid), { sentiment: "negative", reviewed: true, ts: now() })); state.idx++; renderList(); renderDetail(); }
    });
  }

  function baseRec(cid) {
    var r = state.ann[cid] || {};
    return { sentiment: r.sentiment || "", emotions: (r.emotions || []).slice(), confident: r.confident === undefined ? true : r.confident, confidence: r.confidence || 0, note: r.note || "", ts: now() };
  }

  function switchCoder(coder) {
    state.coder = coder; localStorage.setItem("ann:coder", coder);
    state.ann = {}; state.idx = 0;
    try { var raw = localStorage.getItem(storeKey()); if (raw) state.ann = JSON.parse(raw); } catch (e) {}
    applyPrefill();
    if (window.AnnotBackend && window.AnnotBackend.load) {
      window.AnnotBackend.load(coder).then(function (remote) {
        Object.keys(remote || {}).forEach(function (cid) {
          if (!state.ann[cid] || !state.ann[cid].ts || (remote[cid].ts || "") > (state.ann[cid].ts || "")) state.ann[cid] = remote[cid];
        });
        persistLocal(); renderList(); renderDetail(); renderProgress();
      }).catch(function () { flash("云端载入失败，使用本地数据"); });
    }
    renderList(); renderDetail(); renderProgress();
  }

  /* 云端后端（GitHub Pages 版用）：Google Apps Script Web App 的 api=1 通道。
     读走 fetch JSON（Apps Script 响应带 Access-Control-Allow-Origin: *），JSONP 兜底；
     写走普通 POST（text/plain 简单请求，响应可读，失败降级 no-cors）。 */
  function remoteBackend(url) {
    var seq = 0;
    function fetchJSON(params, timeoutMs) {
      var q = Object.keys(params).map(function (k) { return k + "=" + encodeURIComponent(params[k]); }).join("&");
      var ctrl = window.AbortController ? new AbortController() : null;
      return new Promise(function (resolve, reject) {
        var to = setTimeout(function () { if (ctrl) ctrl.abort(); reject(new Error("timeout")); }, timeoutMs || 15000);
        fetch(url + "?" + q, ctrl ? { signal: ctrl.signal } : {}).then(function (r) {
          if (!r.ok) throw new Error("HTTP " + r.status);
          return r.json();
        }).then(function (d) { clearTimeout(to); resolve(d); })
          .catch(function (e) { clearTimeout(to); reject(e); });
      });
    }
    function jsonpCall(params, timeoutMs) {
      return new Promise(function (resolve, reject) {
        var cb = "anncb_" + (++seq) + "_" + Date.now();
        var s = document.createElement("script");
        var done = false;
        var to = setTimeout(function () { cleanup(); if (!done) { done = true; reject(new Error("timeout")); } }, timeoutMs || 12000);
        function cleanup() { clearTimeout(to); try { delete window[cb]; } catch (e) {} if (s.parentNode) s.parentNode.removeChild(s); }
        window[cb] = function (d) { if (done) return; done = true; cleanup(); resolve(d); };
        s.onerror = function () { if (done) return; done = true; cleanup(); reject(new Error("network")); };
        var q = Object.keys(params).map(function (k) { return k + "=" + encodeURIComponent(params[k]); }).join("&");
        s.src = url + "?" + q + "&callback=" + cb;
        document.head.appendChild(s);
      });
    }
    function call(params, timeoutMs) {
      return fetchJSON(params, timeoutMs).catch(function () { return jsonpCall(params, timeoutMs); });
    }
    return {
      ping: function () { return call({ api: 1, action: "ping" }, 15000).then(function (r) { return !!(r && r.ok); }).catch(function () { return false; }); },
      load: function (coder) {
        return call({ api: 1, action: "load", coder: coder }).then(function (r) {
          if (!r || !r.ok) throw new Error((r && r.error) || "load failed");
          return r.items || {};
        });
      },
      save: function (coder, cid, rec) {
        var body = JSON.stringify({ action: "submit", coder: coder, cid: cid, rec: rec });
        return fetch(url, { method: "POST", headers: { "Content-Type": "text/plain;charset=utf-8" }, body: body })
          .then(function (r) { return r.ok ? r.json().catch(function () { return {}; }) : {}; })
          .then(function (d) { return { ok: true, result: d }; })
          .catch(function () {
            return fetch(url, { method: "POST", mode: "no-cors", headers: { "Content-Type": "text/plain;charset=utf-8" }, body: body })
              .then(function () { return { ok: true }; });
          });
      }
    };
  }

  function tryPing(rb, tries) {
    return rb.ping().then(function (ok) {
      if (ok) return true;
      if (tries > 1) return new Promise(function (r) { setTimeout(r, 2000); }).then(function () { return tryPing(rb, tries - 1); });
      return false;
    });
  }

  function connectBackend(cb) {
    if (window.AnnotBackend) { cb(true); return; }
    if (!window.BACKEND_URL) { cb(false); return; }
    var rb = remoteBackend(window.BACKEND_URL);
    setSync("正在连接云端…");
    tryPing(rb, 2).then(function (ok) {
      if (ok) { window.AnnotBackend = rb; setSync("已连接云端 · 自动保存", "#2e7d32"); }
      else setSync("云端不可达 · 本地保存（点「同步云端」重试）", "#c62828");
      cb(ok);
    });
  }

  window.startAnnot = function () {
    state.items = (window.DATA || []).slice();
    $("coder").value = state.coder;
    bind();
    connectBackend(function () { switchCoder(state.coder); });
  };
})();
