// test_stub.js — 用最小 DOM stub 迭代 app.js 的顶层逻辑（不能替代真浏览器，只查运行时错误）
function El(id) {
  return {
    id, value: "", textContent: "", innerHTML: "", style: {}, dataset: {},
    children: [], files: [],
    addEventListener() {}, appendChild() {}, querySelectorAll() { return []; },
    setAttribute() {}, click() {}, focus() {}
  };
}
const els = {};
global.document = {
  getElementById(id) { return (els[id] = els[id] || El(id)); },
  createElement() { return El("tmp"); },
  addEventListener() {}
};
global.window = global;
global.localStorage = { store: {}, getItem(k) { return this.store[k] || null; }, setItem(k, v) { this.store[k] = v; }, removeItem(k) { delete this.store[k]; } };
global.Blob = class { constructor() {} };
global.URL = { createObjectURL() { return "blob:1"; } };
global.FileReader = class {};

const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8");
global.DATA = [{ cid: "1/2", region: "liyue", year: 2021, part: 1, pid: 2, date: "2021-01-01", text: "テスト", len: 3 }];
eval(src);
startAnnot();
// 模拟：渲染后保存一条
const it = { cid: "1/2" };
try {
  // 直接调用内部路径不可达，改为触发导出（最常走的函数）
  document.getElementById("export").click;
  console.log("startAnnot OK; progress:", document.getElementById("prog").textContent);
} catch (e) { console.error("FAIL", e); process.exit(1); }
