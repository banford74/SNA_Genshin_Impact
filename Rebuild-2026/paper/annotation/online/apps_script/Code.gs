/**
 * Code.gs — 594 条标注的 Google Apps Script 后端（Web App）
 *
 * 部署：扩展程序 > Apps Script → 新建/打开项目 → 粘贴本文件 → 新建 HTML 文件
 *      Index（由 build_online.py 生成）→ 部署 > 新部署 > Web 应用
 *      执行身份：我；访问权限：任何人。复制 /exec URL 发给标注员。
 *
 * 数据：首次运行自动创建 "genshin-annot-594" 电子表格并写表头，
 *      sheet 名 annotations。所有写入用 LockService 串行化。
 */

var SHEET_NAME = 'annotations';
var HEADER = ['ts', 'coder', 'cid', 'region', 'year', 'part', 'pid',
              'sentiment', 'confidence', 'confident', 'emotions', 'note', 'text'];

function getSheet_() {
  var props = PropertiesService.getScriptProperties();
  var id = props.getProperty('sheetId');
  var ss;
  if (id) {
    try { ss = SpreadsheetApp.openById(id); } catch (e) { id = null; }
  }
  if (!id) {
    ss = SpreadsheetApp.create('genshin-annot-594');
    props.setProperty('sheetId', ss.getId());
  }
  var sh = ss.getSheetByName(SHEET_NAME);
  if (!sh) {
    sh = ss.insertSheet(SHEET_NAME);
    sh.appendRow(HEADER);
    sh.setFrozenRows(1);
  }
  return sh;
}

function doGet(e) {
  return HtmlService.createTemplateFromFile('Index')
    .evaluate()
    .setTitle('亚文化情感标注（594）')
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL)
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}

function getAnnotations(coder) {
  var sh = getSheet_();
  var last = sh.getLastRow();
  if (last < 2) return {};
  var vals = sh.getRange(2, 1, last - 1, HEADER.length).getValues();
  var out = {};
  vals.forEach(function (r) {
    if (String(r[1]) !== String(coder)) return;
    var cid = String(r[2]);
    out[cid] = {
      sentiment: String(r[7] || ''),
      confidence: Number(r[8] || 0),
      confident: r[9] !== false && String(r[9]) !== 'false',
      emotions: r[10] ? String(r[10]).split(',').filter(Boolean) : [],
      note: String(r[11] || ''),
      ts: r[0] instanceof Date ? r[0].toISOString() : String(r[0] || '')
    };
  });
  return out;
}

function submitAnnotation(coder, cid, rec) {
  var lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    var sh = getSheet_();
    var last = sh.getLastRow();
    var row = [new Date(), coder, cid, rec.region || '', rec.year || '',
               rec.part || '', rec.pid || '', rec.sentiment || '',
               rec.confidence || 0, rec.confident === false ? false : true,
               (rec.emotions || []).join(','), rec.note || '', (rec.text || '').slice(0, 500)];
    if (last >= 2) {
      var vals = sh.getRange(2, 1, last - 1, 3).getValues();
      for (var i = 0; i < vals.length; i++) {
        if (String(vals[i][1]) === String(coder) && String(vals[i][2]) === String(cid)) {
          sh.getRange(i + 2, 1, 1, row.length).setValues([row]);
          return { ok: true, updated: true };
        }
      }
    }
    sh.appendRow(row);
    return { ok: true, appended: true };
  } finally {
    lock.releaseLock();
  }
}

/* 管理员：导出全部 + 一致性统计 */
function adminExport() {
  var sh = getSheet_();
  var last = sh.getLastRow();
  if (last < 2) return { rows: [] };
  return { rows: sh.getRange(2, 1, last - 1, HEADER.length).getValues() };
}

function adminStats() {
  var sh = getSheet_();
  var last = sh.getLastRow();
  if (last < 2) return { n: 0 };
  var vals = sh.getRange(2, 1, last - 1, HEADER.length).getValues();
  var byCoder = {};
  vals.forEach(function (r) {
    var c = String(r[1]), cid = String(r[2]), s = String(r[7] || '');
    if (!s) return;
    (byCoder[c] = byCoder[c] || {})[cid] = s;
  });
  var coders = Object.keys(byCoder);
  if (coders.length < 2) return { n: 0, coders: coders, msg: '只有一位标注员有数据' };
  var a = byCoder[coders[0]], b = byCoder[coders[1]];
  var pairs = 0, agree = 0, conf = {};
  ['positive', 'neutral', 'negative'].forEach(function (x) { conf[x] = { a: 0, b: 0 }; });
  Object.keys(a).forEach(function (cid) {
    if (!(cid in b)) return;
    pairs++; conf[a[cid]].a++; conf[b[cid]].b++;
    if (a[cid] === b[cid]) agree++;
  });
  var po = pairs ? agree / pairs : 0;
  var pe = 0;
  ['positive', 'neutral', 'negative'].forEach(function (x) { pe += (conf[x].a / pairs) * (conf[x].b / pairs); });
  var kappa = pe < 1 ? (po - pe) / (1 - pe) : 0;
  return { n: pairs, coders: coders, agreement: po, kappa: kappa };
}
