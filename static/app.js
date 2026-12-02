/* 制度问答前端 · 原生 JS，零依赖、零 CDN。
   消息模型见 docs/05 §6：live 与 restored 共用渲染器。
   图标为内联 lucide 路径（16px · stroke 1.5）；一律 textContent/createElement，不用 innerHTML。 */
"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  sidebar: $("sidebar"), scrim: $("scrim"), menuBtn: $("menuBtn"),
  newChat: $("newChat"), modelPickerRoot: $("modelPickerRoot"), modelTrigger: $("modelTrigger"),
  modelMenu: $("modelMenu"), mtBadge: $("mtBadge"), mtLabel: $("mtLabel"),
  sessions: $("sessions"), healthDot: $("healthDot"), healthText: $("healthText"),
  topTitle: $("topTitle"), modelTag: $("modelTag"), banner: $("banner"),
  chat: $("chat"), chatInner: $("chatInner"), input: $("input"), send: $("send"), stop: $("stop"),
};

/* 提供商标识：阿里云按用户要求显示为 Qwen */
const PROVIDERS = {
  aliyun: { name: "Qwen", letter: "Q", color: "#6d5bd0" },
  deepseek: { name: "DeepSeek", letter: "D", color: "#2563eb" },
  xiaomi: { name: "MiMo", letter: "M", color: "#ea580c" },
};
function providerMeta(cid) {
  return PROVIDERS[cid] || { name: cid, letter: (cid[0] || "?").toUpperCase(), color: "#57534a" };
}

/* ── 内联 lucide 图标（stroke 1.5，无 CDN） ───────────── */
const ICON_PATHS = {
  plus: ["M5 12h14", "M12 5v14"],
  menu: ["M4 6h16", "M4 12h16", "M4 18h16"],
  x: ["M18 6 6 18", "M6 6l12 12"],
  chevronRight: ["m9 18 6-6-6-6"],
  chevronDown: ["m6 9 6 6 6-6"],
  arrowUp: ["M12 19V5", "m5 12 7-7 7 7"],
  square: ["M7 7h10v10H7z"],
  fileText: ["M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z", "M14 2v5h5", "M16 13H8", "M16 17H8", "M10 9H8"],
  route: ["M6 19a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z", "M18 11a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z", "M12 19h4.5a3.5 3.5 0 0 0 0-7h-9a3.5 3.5 0 0 1 0-7H12"],
  alert: ["M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20Z", "M12 8v4", "M12 16h.01"],
  loader: ["M21 12a9 9 0 1 1-6.219-8.56"],
  search: ["M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16Z", "m21 21-4.3-4.3"],
  sparkle: ["M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"],
};
function icon(name, size = 16) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", size); svg.setAttribute("height", size);
  svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor"); svg.setAttribute("stroke-width", "1.5");
  svg.setAttribute("stroke-linecap", "round"); svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  for (const d of ICON_PATHS[name] || []) {
    const p = document.createElementNS(ns, "path");
    p.setAttribute("d", d); svg.append(p);
  }
  return svg;
}
function hydrateIcons() {
  for (const node of document.querySelectorAll("[data-icon]")) {
    node.replaceChildren(icon(node.dataset.icon));
  }
}

const STATUS_LABEL = {
  ok: "已完成", degraded: "证据不足·降级", citation_invalid: "引用越界",
  empty_query: "需补充问题", retrieval_error: "检索故障", generate_error: "生成失败",
  // 模型驱动编排新增的终态
  no_retrieval: "未检索", no_evidence: "无相关证据", offtopic: "超出范围",
  insufficient_evidence: "证据不足",
};
const EXAMPLES = [
  "企业开立基本存款账户需要哪些材料？",
  "单位银行结算账户开户前要做哪些身份识别？",
  "基本存款账户和一般存款账户有什么区别？",
  "账户变更需要提交什么申请文件？",
];

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

let channels = [];
// 历史版本可能已把非 UUID 写进 localStorage；读出来不合法就重生成，
// 否则每次提问都被后端 400，用户只能清存储才能恢复。
const storedSessionId = localStorage.getItem("session_id") || "";
let currentSessionId = UUID_RE.test(storedSessionId) ? storedSessionId : newId();
let streaming = false;
// 当前在跑的 run_id：只有拿到 start 帧才有值，停止按钮据此打取消接口
let activeRunId = null;
let cancelling = false;
// 历史分页游标：非 null 表示还有更早的轮次可以往前翻
let olderCursor = null;
const HISTORY_PAGE = 20;
let cardSeq = 0;

function newUuid() {
  // 不用 crypto.randomUUID：它只在安全上下文可用，用 http://<局域网IP> 打开时
  // 会退化成非 UUID 被后端拒掉；getRandomValues 没有这个限制。
  const b = crypto.getRandomValues(new Uint8Array(16));
  b[6] = (b[6] & 0x0f) | 0x40; // 版本 4
  b[8] = (b[8] & 0x3f) | 0x80; // variant
  const h = Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
  return h.slice(0, 8) + "-" + h.slice(8, 12) + "-" + h.slice(12, 16) + "-" +
    h.slice(16, 20) + "-" + h.slice(20);
}

function newId() {
  // 会话 id：生成后立刻落 localStorage，刷新页面还能接着聊
  const id = newUuid();
  localStorage.setItem("session_id", id);
  return id;
}

/* ── DOM 工具 ─────────────────────────────────────────── */
function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}
function scrollBottom() { els.chat.scrollTop = els.chat.scrollHeight; }
function relTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (isNaN(d)) return "";
  const s = (Date.now() - d.getTime()) / 1000;
  if (s < 60) return "刚刚";
  if (s < 3600) return Math.floor(s / 60) + " 分钟前";
  if (s < 86400) return Math.floor(s / 3600) + " 小时前";
  if (s < 604800) return Math.floor(s / 86400) + " 天前";
  return d.toLocaleDateString("zh-CN");
}

/* ── 模型选择 ─────────────────────────────────────────── */
function getSelection() { try { return JSON.parse(localStorage.getItem("model_sel") || "{}"); } catch { return {}; } }
function saveSelection(sel) { localStorage.setItem("model_sel", JSON.stringify(sel)); }

function badgeEl(cid, cls) {
  const b = el("span", cls);
  if (!cid) { b.classList.add("default"); b.append(icon("sparkle", 13)); }
  else { const p = providerMeta(cid); b.style.background = p.color; b.textContent = p.letter; }
  return b;
}

function menuItem(value, name, cid, selected) {
  const b = el("button", "model-item" + (selected ? " selected" : ""));
  b.type = "button";
  b.dataset.value = value;
  b.setAttribute("role", "option");
  b.setAttribute("aria-selected", selected ? "true" : "false");
  b.append(badgeEl(cid, "mi-badge"));
  b.append(el("span", "mi-name", name));
  const ck = el("span", "mi-check"); ck.append(icon("check", 15)); b.append(ck);
  b.addEventListener("click", () => selectModel(value));
  return b;
}

function buildMenu() {
  const menu = els.modelMenu;
  menu.replaceChildren();
  const sel = getSelection();
  const cur = sel.channel_id ? sel.channel_id + "::" + sel.model : "";
  menu.append(menuItem("", "默认模型", null, cur === ""));
  for (const c of channels) {
    const models = c.models || [];
    if (!models.length) continue;
    menu.append(el("div", "model-section-label", providerMeta(c.channel_id).name));
    for (const m of models) {
      const v = c.channel_id + "::" + m;
      menu.append(menuItem(v, m, c.channel_id, cur === v));
    }
  }
}

function selectModel(value) {
  if (!value) saveSelection({});
  else { const [cid, ...rest] = value.split("::"); saveSelection({ channel_id: cid, model: rest.join("::") }); }
  updateModelTag();
  buildMenu();
  closeMenu();
}

function openMenu() { buildMenu(); els.modelMenu.hidden = false; els.modelTrigger.setAttribute("aria-expanded", "true"); }
function closeMenu() { els.modelMenu.hidden = true; els.modelTrigger.setAttribute("aria-expanded", "false"); }
function toggleMenu() { els.modelMenu.hidden ? openMenu() : closeMenu(); }

async function loadModels() {
  try { const r = await fetch("/api/models"); channels = (await r.json()).channels || []; }
  catch { channels = []; }
  const sel = getSelection();
  if (sel.channel_id) {
    const ch = channels.find((c) => c.channel_id === sel.channel_id);
    if (!ch || !(ch.models || []).includes(sel.model)) saveSelection({});
  }
  buildMenu();
  updateModelTag();
}

function updateModelTag() {
  const sel = getSelection();
  els.mtBadge.replaceChildren();
  els.mtBadge.style.background = "";
  if (!sel.channel_id) {
    els.mtBadge.className = "mt-badge default";
    els.mtBadge.append(icon("sparkle", 12));
    els.mtLabel.textContent = "默认模型";
    els.modelTag.textContent = "默认模型";
    return;
  }
  const p = providerMeta(sel.channel_id);
  els.mtBadge.className = "mt-badge";
  els.mtBadge.style.background = p.color;
  els.mtBadge.textContent = p.letter;
  els.mtLabel.textContent = sel.model;
  const ch = channels.find((c) => c.channel_id === sel.channel_id);
  els.modelTag.textContent = (ch ? ch.label : sel.channel_id) + " / " + sel.model;
}

/* ── 健康 ─────────────────────────────────────────────── */
async function loadHealth() {
  try {
    const r = await fetch("/api/health");
    const data = await r.json();
    const failed = (data.checks || []).filter((c) => !c.ok && c.blocking);
    if (data.ok) {
      els.healthDot.className = "health-dot ok";
      els.healthText.textContent = "服务正常";
      els.banner.classList.remove("show");
    } else {
      els.healthDot.className = "health-dot bad";
      els.healthText.textContent = "服务异常";
      els.banner.textContent = "服务自检未通过：" + failed.map((c) => c.name + "（" + c.detail + "）").join("；");
      els.banner.classList.add("show");
    }
  } catch {
    els.healthDot.className = "health-dot bad";
    els.healthText.textContent = "服务未连接";
    els.banner.textContent = "无法连接后端服务，请先运行 python -m src.service.main。";
    els.banner.classList.add("show");
  }
}

/* ── 会话 ─────────────────────────────────────────────── */
async function refreshSessions() {
  let list = [];
  try { const r = await fetch("/api/sessions"); list = (await r.json()).sessions || []; } catch { list = []; }
  els.sessions.replaceChildren();
  if (!list.length) { els.sessions.append(el("div", "sessions-empty", "暂无历史会话")); return; }
  for (const s of list) {
    const item = el("div", "session-item" + (s.session_id === currentSessionId ? " active" : ""));
    // 有标题就显示标题（可重命名）；没有标题（升级前的历史会话）退回最后一问
    const label = el("div", "q", s.title || s.last_question || "（空会话）");
    label.title = "双击重命名";
    // 单击延迟一点再切会话：双击是「重命名」，不延迟的话 dblclick 会先触发两次 click，
    // 界面先闪一下重铺历史、再弹改名框
    let clickTimer = null;
    label.addEventListener("dblclick", async (e) => {
      e.stopPropagation();
      clearTimeout(clickTimer);
      const next = prompt("重命名会话", s.title || "");
      if (next === null) return;
      const text = next.trim();
      if (!text || text === s.title) return;
      const resp = await fetch("/api/sessions/" + encodeURIComponent(s.session_id), {
        method: "PATCH", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: text }),
      });
      if (!resp.ok) { const b = await resp.json().catch(() => ({})); alert(b.message || "重命名失败"); }
      refreshSessions();
    });
    item.append(label);
    item.append(el("div", "t", relTime(s.updated_at)));
    const del = el("button", "session-del", "×");
    del.type = "button";
    del.title = "删除会话";
    del.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!confirm("删除这个会话？历史消息会一并清除。")) return;
      const resp = await fetch("/api/sessions/" + encodeURIComponent(s.session_id), { method: "DELETE" });
      if (!resp.ok && resp.status !== 204) {
        const b = await resp.json().catch(() => ({}));
        alert(b.message || "删除失败");
        return;
      }
      // 删的正好是当前会话：先开一条新的（它自己会刷列表），别再刷一遍旧列表
      if (s.session_id === currentSessionId) await newSession();
      else refreshSessions();
    });
    item.append(del);
    item.addEventListener("click", () => {
      clearTimeout(clickTimer);
      clickTimer = setTimeout(() => openSession(s.session_id), 220);
    });
    els.sessions.append(item);
  }
}

async function openSession(sessionId) {
  if (streaming) return;
  currentSessionId = sessionId;
  localStorage.setItem("session_id", sessionId);
  closeSidebar();
  await renderHistory(sessionId);
  refreshSessions();
  scrollBottom();
}

/* 历史拉取走独立的分页接口：详情只给元数据，正文按页取。
   返回 null 表示接口不可用（网络/服务端异常），由调用方决定降级方式。 */
async function fetchTurns(sessionId, before) {
  const q = before ? `?limit=${HISTORY_PAGE}&before=${before}` : `?limit=${HISTORY_PAGE}`;
  try {
    const r = await fetch("/api/sessions/" + encodeURIComponent(sessionId) + "/messages" + q);
    if (!r.ok) return r.status === 404 ? { messages: [], has_more: false, next_cursor: null, gone: true } : null;
    return await r.json();
  } catch { return null; }
}

/* 渲染最新一页，并（如果还有更早的轮次）在顶部放一个「加载更早」。 */
async function renderHistory(sessionId) {
  els.chatInner.replaceChildren();
  olderCursor = null;
  const page = await fetchTurns(sessionId, null);
  if (!page) { showEmptyState(); return; }
  if (page.gone) { showEmptyState(); return; }
  if (!page.messages.length) { showEmptyState(); return; }
  for (const h of page.messages) {
    renderTurn({ question: h.question, answer: h.answer, sources: h.sources || [], status: null, evidence: null, trace: null, errors: null, meta: null, restored: true });
  }
  olderCursor = page.has_more ? page.next_cursor : null;
  if (olderCursor !== null) prependLoadMore();
}

function prependLoadMore() {
  const btn = el("button", "load-more", "加载更早的对话");
  btn.type = "button";
  btn.addEventListener("click", () => loadOlder(btn));
  els.chatInner.prepend(btn);
  return btn;
}

/* 往前翻一页：整页升序返回，逐条插到按钮前面，插完再更新游标。
   记住插入前的 scrollHeight，插完把视口下移同样高度，用户看到的位置不变。 */
async function loadOlder(btn) {
  if (olderCursor === null) return;
  btn.disabled = true;
  btn.textContent = "加载中…";
  const page = await fetchTurns(currentSessionId, olderCursor);
  if (!page) { btn.disabled = false; btn.textContent = "加载更早的对话"; return; }
  const prevHeight = els.chat.scrollHeight;
  for (const h of page.messages) {
    const node = renderTurn({ question: h.question, answer: h.answer, sources: h.sources || [], status: null, evidence: null, trace: null, errors: null, meta: null, restored: true });
    els.chatInner.insertBefore(node, btn);
  }
  olderCursor = page.has_more ? page.next_cursor : null;
  if (olderCursor === null) btn.remove();
  else { btn.disabled = false; btn.textContent = "加载更早的对话"; }
  els.chat.scrollTop += els.chat.scrollHeight - prevHeight;
}

async function newSession() {
  if (streaming) return;
  // 先向服务端登记会话：这样侧栏立刻有一条带标题的记录，而不是等首问之后才出现
  let id = newId();
  try {
    const r = await fetch("/api/sessions", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    });
    if (r.ok) {
      id = (await r.json()).session.session_id;
      // 服务端给的 id 才该被记住；newId() 刚才写进 localStorage 的那个要覆盖掉
      localStorage.setItem("session_id", id);
    }
  } catch { /* 服务端不可用时退回本地 UUID；下一次发送会再尝试登记 */ }
  currentSessionId = id;
  olderCursor = null;
  els.chatInner.replaceChildren();
  showEmptyState();
  closeSidebar();
  refreshSessions();
  els.input.focus();
}

/* ── 空状态：真实示例 ─────────────────────────────────── */
function showEmptyState() {
  const wrap = el("div", "empty-state");
  wrap.append(el("div", "mark", "制"));
  wrap.append(el("h2", null, "对公账户运营制度问答"));
  wrap.append(el("p", null, "输入问题，系统检索制度条文，给出带来源编号的回答。"));
  const grid = el("div", "examples");
  for (const q of EXAMPLES) {
    const card = el("button", "example");
    card.type = "button";
    const ico = el("span", "ico"); ico.append(icon("search"));
    card.append(ico);
    card.append(el("span", null, q));
    card.addEventListener("click", () => { els.input.value = q; autosize(); updateSendBtn(); els.input.focus(); });
    grid.append(card);
  }
  wrap.append(grid);
  els.chatInner.append(wrap);
}
function hideEmptyState() { const e = els.chatInner.querySelector(".empty-state"); if (e) e.remove(); }

/* ── Turn 渲染（live 与 restored 共用） ───────────────── */
function renderTurn(t) {
  const turn = el("div", "turn");
  const um = el("div", "msg-user");
  um.append(el("div", "bubble", t.question));
  turn.append(um);

  const card = el("div", "assistant");
  const head = el("div", "assistant-head");
  head.append(el("div", "avatar", "答"));
  head.append(el("span", "who", "制度助手"));
  head.append(el("span", "badge " + (t.restored ? "restored" : (t.status || "ok")), t.restored ? "历史轮次" : (STATUS_LABEL[t.status] || t.status || "")));
  card.append(head);

  const answer = el("div", "answer");
  card.append(answer);
  renderAnswer(answer, t.answer || "", t.evidence, ++cardSeq);

  if (t.restored) {
    card.append(el("div", "restored-note", "历史轮次不保留证据全文与执行路径，仅显示答案与来源。"));
  } else {
    const panels = el("div", "panels");
    if (t.errors && t.errors.length) panels.append(errorPanel(t.errors));
    if (t.evidence) panels.append(evidencePanel(t.evidence, cardSeq));
    if (t.trace) panels.append(tracePanel(t.trace));
    if (panels.childElementCount) card.append(panels);
  }
  if (t.sources && t.sources.length) {
    const sl = el("div", "sources-line");
    sl.append(el("b", null, "来源："));
    sl.append(document.createTextNode(t.sources.join("、")));
    card.append(sl);
  }
  turn.append(card);
  els.chatInner.append(turn);
  return turn;
}

function renderAnswer(container, text, evidence, uid) {
  container.replaceChildren();
  const parts = String(text).split(/(\[\d{1,3}\])/);
  const n = evidence ? evidence.length : 0;
  for (const p of parts) {
    if (!p) continue;
    const m = p.match(/^\[(\d{1,3})\]$/);
    if (m) {
      const idx = parseInt(m[1], 10);
      const valid = n && idx >= 1 && idx <= n;
      if (valid) {
        const chip = el("button", "cite-chip", m[1]);
        chip.type = "button";
        chip.title = `跳转到依据 [${idx}]`;
        chip.addEventListener("click", () => {
          const target = document.getElementById("ev-" + uid + "-" + idx);
          if (target) {
            const det = target.closest("details");
            if (det) det.open = true;
            target.scrollIntoView({ behavior: "smooth", block: "center" });
            target.classList.add("flash");
            setTimeout(() => target.classList.remove("flash"), 1200);
          }
        });
        container.append(chip);
      } else {
        // 无对应证据时不可跳转：用 span 而非 button，避免留下可聚焦却无行为的死按钮
        const chip = el("span", "cite-chip muted", m[1]);
        chip.title = !evidence
          ? "历史轮次不保留证据全文，无法跳转"
          : n
            ? `引用 [${idx}] 不在依据范围（1–${n}）`
            : "本轮无证据，无法跳转";
        container.append(chip);
      }
    } else {
      container.append(document.createTextNode(p));
    }
  }
}

function makePanel(title, count, iconName) {
  const d = el("details", "panel");
  const s = el("summary");
  const chev = el("span", "chev"); chev.append(icon("chevronRight", 14));
  const pico = el("span", "p-ico"); pico.append(icon(iconName, 15));
  s.append(chev, pico, el("span", null, title));
  if (count != null) s.append(el("span", "count", count));
  d.append(s);
  const body = el("div", "panel-body");
  d.append(body);
  return { d, body };
}

function evidencePanel(evidence, uid) {
  const { d, body } = makePanel("依据", evidence.length + " 块", "fileText");
  if (!evidence.length) body.append(el("div", "restored-note", "本轮无证据。"));
  evidence.forEach((e, i) => {
    const num = i + 1;
    const card = el("div", "evidence-card");
    card.id = "ev-" + uid + "-" + num;
    const head = el("div", "evidence-head");
    head.append(el("span", "evidence-num", "[" + num + "]"));
    head.append(el("span", "evidence-title", (e.doc_id || "") + "《" + (e.doc_title || "") + "》"));
    head.append(el("span", "evidence-meta", (e.version || "") + " · " + (e.status || "") + " · " + (e.section || "") + (e.page_start ? " · 第 " + e.page_start + " 页" : "")));
    card.append(head);
    card.append(el("div", "evidence-content", e.content || ""));
    card.append(el("div", "evidence-score", "score " + (e.score != null ? Number(e.score).toFixed(4) : "—") + " · rank " + (e.rank != null ? e.rank : "—") + (e.hit_by ? " · " + e.hit_by.join("/") : "") + (e.chunk_id ? " · " + e.chunk_id : "")));
    body.append(card);
  });
  return d;
}

function tracePanel(trace) {
  const { d, body } = makePanel("执行路径", trace.length + " 步", "route");
  const table = el("table", "trace-table");
  const thead = el("thead");
  const hr = el("tr");
  for (const h of ["节点", "动作", "耗时", "说明"]) hr.append(el("th", null, h));
  thead.append(hr); table.append(thead);
  const tbody = el("tbody");
  for (const e of trace) {
    const tr = el("tr");
    tr.append(el("td", "trace-node", e.node || ""));
    tr.append(el("td", "trace-action", e.action || ""));
    tr.append(el("td", "trace-ms", (e.elapsed_ms != null ? e.elapsed_ms : "—") + " ms"));
    tr.append(el("td", "trace-reason", e.reason || ""));
    tbody.append(tr);
  }
  table.append(tbody); body.append(table);
  return d;
}

function errorPanel(errors) {
  const { d, body } = makePanel("错误", errors.length + " 条", "alert");
  d.open = true;
  for (const e of errors) {
    const box = el("div", "error-box");
    box.append(el("div", null, "[" + (e.node || "") + " · 第" + (e.attempt != null ? e.attempt : "?") + "次] " + (e.type || "")));
    box.append(el("div", null, e.message || ""));
    body.append(box);
  }
  return d;
}

/* ── 流式问答 ─────────────────────────────────────────── */
function createAssistantCard() {
  const uid = ++cardSeq;
  const turn = el("div", "turn");
  const card = el("div", "assistant");
  const head = el("div", "assistant-head");
  head.append(el("div", "avatar", "答"));
  head.append(el("span", "who", "制度助手"));
  const badge = el("span", "badge streaming");
  const sp = icon("loader", 13); sp.classList.add("spin");
  badge.append(sp, document.createTextNode("生成中"));
  head.append(badge);
  card.append(head);
  const answer = el("div", "answer");
  card.append(answer);
  turn.append(card);
  els.chatInner.append(turn);
  scrollBottom();
  return { turn, card, answer, badge, uid };
}

function appendUserMsg(question, messageId) {
  const um = el("div", "msg-user");
  // 乐观更新的锚点：服务端会在 start 帧里回显同一个 user_message_id，据此认领这张气泡
  if (messageId) um.dataset.messageId = messageId;
  um.append(el("div", "bubble", question));
  const turn = el("div", "turn");
  turn.append(um);
  els.chatInner.append(turn);
  scrollBottom();
}

function queryLine(q) {
  // 条件化版本过滤是检索策略的一部分，显示出来才能验证它按预期生效
  if (!q || !q.clues) return null;
  const f = q.filters_applied || {};
  const mode = q.clues.time_mode;
  const why = mode === "historical" ? "（问历史时点）" : mode === "version_conflict" ? "（新旧对照）" : "";
  const txt = f.status ? "仅 " + f.status : "未施加" + why;
  const line = el("div", "sources-line");
  line.append(el("b", null, "版本过滤："));
  line.append(document.createTextNode(txt));
  return line;
}

function finalizeAssistant(refs, data) {
  renderAnswer(refs.answer, data.answer || "", data.evidence, refs.uid);
  const status = data.status || "ok";
  refs.badge.className = "badge " + status;
  refs.badge.replaceChildren(document.createTextNode(STATUS_LABEL[status] || status));
  const panels = el("div", "panels");
  if (data.errors && data.errors.length) panels.append(errorPanel(data.errors));
  if (data.evidence) panels.append(evidencePanel(data.evidence, refs.uid));
  if (data.trace) panels.append(tracePanel(data.trace));
  if (panels.childElementCount) refs.card.append(panels);
  if (data.sources && data.sources.length) {
    const sl = el("div", "sources-line");
    sl.append(el("b", null, "来源："));
    sl.append(document.createTextNode(data.sources.join("、")));
    refs.card.append(sl);
  }
  const ql = queryLine(data.query);
  if (ql) refs.card.append(ql);
  scrollBottom();
}

function finalizeError(refs, message, type) {
  if (!refs.answer.textContent) refs.answer.textContent = "（未生成答案）";
  refs.badge.className = "badge retrieval_error";
  refs.badge.replaceChildren(document.createTextNode(type || "请求失败"));
  const panels = el("div", "panels");
  panels.append(errorPanel([{ node: "service", attempt: null, type: type || "Error", message }]));
  refs.card.append(panels);
  scrollBottom();
}

function finalizeCancelled(refs) {
  // 用户自己按的停止：不是故障，保留已生成的部分，badge 用中性灰而不是红色
  if (!refs.answer.textContent) refs.answer.textContent = "（已停止生成）";
  refs.badge.className = "badge stopped";
  refs.badge.replaceChildren(document.createTextNode("已停止"));
  scrollBottom();
}

function parseBlock(block) {
  const ev = {};
  for (const line of block.split("\n")) {
    if (line.startsWith("event: ")) ev.event = line.slice(7).trim();
    else if (line.startsWith("data: ")) { try { ev.data = JSON.parse(line.slice(6)); } catch { ev.data = {}; } }
  }
  return ev.event ? ev : null;
}

async function readSSE(resp, onEvent) {
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      const ev = parseBlock(block);
      if (ev) onEvent(ev);
    }
  }
}

/* ── 发送 ─────────────────────────────────────────────── */
function postMessage(body) {
  // 会话 id 在路径里：服务端据此做归属校验，不存在的会话返回 404
  return fetch("/api/sessions/" + encodeURIComponent(currentSessionId) + "/messages", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
}

async function registerSession() {
  // 向服务端登记一个新会话并切换过去；不动聊天区，适合「发送途中发现会话没了」的场景
  try {
    const r = await fetch("/api/sessions", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    });
    if (r.ok) { currentSessionId = (await r.json()).session.session_id; }
  } catch { /* 服务端不可用：沿用本地 UUID，下一次发送会再次尝试登记 */ }
  localStorage.setItem("session_id", currentSessionId);
}

async function send() {
  const question = els.input.value.trim();
  if (!question || streaming) return;
  hideEmptyState();
  streaming = true;
  updateSendBtn();
  els.input.value = "";
  autosize();
  // 先建本地气泡再发请求（乐观更新）：id 随请求带上，服务端 start 帧回显同一个值
  const userMessageId = newUuid();
  appendUserMsg(question, userMessageId);
  // 还没有会话（首屏直接输入、或上次登记失败）就先登记一个
  if (!currentSessionId) await registerSession();
  const refs = createAssistantCard();
  const body = { question, user_message_id: userMessageId };
  const sel = getSelection();
  if (sel.channel_id) { body.channel_id = sel.channel_id; body.model = sel.model; }
  let done = null;
  let errored = false;
  let runId = null;
  try {
    // 会话 id 在路径里：服务端据此做归属校验，不存在的会话返回 404
    let resp = await postMessage(body);
    if (resp.status === 404) {
      // 本地记住的会话已被删（或服务端换了库）：登记一个新会话再发一次，用户不必重新输入
      await registerSession();
      resp = await postMessage(body);
    }
    if (!resp.ok) {
      let msg = "请求失败（" + resp.status + "）";
      try {
        const j = await resp.json();
        // 统一异常信封是 {code, message, data, request_id}；detail 只留给非本服务的响应
        if (j.message) msg = j.code ? j.code + "：" + j.message : j.message;
        else if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
      } catch { /* ignore */ }
      finalizeError(refs, msg);
      return;
    }
    await readSSE(resp, (ev) => {
      if (ev.event === "start") {
        // start 一定是第一帧：run_id 用于把这次回答与日志、运行记录对齐
        runId = ev.data.run_id;
        activeRunId = runId;
        cancelling = false;
        updateSendBtn();
        // 服务端回显的 user_message_id 必须与本地乐观气泡一致，否则这张气泡认领错了
        if (ev.data.user_message_id !== userMessageId) {
          console.warn("user_message_id 不一致：本地 " + userMessageId + " / 服务端 " + ev.data.user_message_id);
        }
        // assistant_message_id 绑定到这张回答卡片：重连/重复渲染时按它去重
        if (ev.data.assistant_message_id) refs.card.dataset.messageId = ev.data.assistant_message_id;
        if (ev.data.protocol_version !== 2) {
          finalizeError(refs, "服务端协议版本不兼容（" + ev.data.protocol_version + "）");
          errored = true;
        }
      } else if (ev.event === "delta") { refs.answer.textContent += (ev.data.text || ""); scrollBottom(); }
      else if (ev.event === "done") { done = ev.data; }
      else if (ev.event === "error") {
        // run_id 一般由 start 带来；start 之前就失败（如 SESSION_BUSY）时帧里为空
        const rid = ev.data.run_id || runId;
        if (rid) console.warn("本轮失败 run_id=" + rid + " code=" + ev.data.code);
        if (ev.data.code === "CANCELLED") finalizeCancelled(refs);
        else finalizeError(refs, ev.data.message || "未知错误", ev.data.code);
        errored = true;
      }
    });
    if (done && !errored) finalizeAssistant(refs, done);
  } catch (e) {
    finalizeError(refs, "网络错误：" + e.message);
  } finally {
    streaming = false;
    activeRunId = null;
    cancelling = false;
    updateSendBtn();
    refreshSessions();
  }
}

/* 停止生成：POST /api/runs/{run_id}/cancel 幂等，200 即受理，
   cancelled=false 表示这轮已经自己结束了，不是错误。真正的收尾是原流后面的 error(code=CANCELLED)。 */
async function stop() {
  if (!activeRunId || cancelling) return;
  cancelling = true;
  updateSendBtn();
  try {
    const r = await fetch("/api/runs/" + encodeURIComponent(activeRunId) + "/cancel", { method: "POST" });
    if (!r.ok) console.warn("取消失败 http=" + r.status);
    else if (!(await r.json()).cancelled) console.info("这轮已经结束，无需取消");
  } catch (e) {
    cancelling = false;
    updateSendBtn();
    console.warn("取消失败：" + e.message);
  }
}

/* ── 输入区 ───────────────────────────────────────────── */
function autosize() {
  els.input.style.height = "auto";
  els.input.style.height = Math.min(els.input.scrollHeight, 160) + "px";
}
function updateSendBtn() {
  els.send.disabled = streaming || !els.input.value.trim();
  // 流式期间发送键换成停止键：agent 一轮可能几十秒，用户必须有办法叫停
  const canStop = streaming && Boolean(activeRunId) && !cancelling;
  els.send.hidden = streaming;
  els.stop.hidden = !streaming;
  els.stop.disabled = !canStop;
}

function openSidebar() { els.sidebar.classList.add("open"); els.scrim.classList.add("show"); }
function closeSidebar() { els.sidebar.classList.remove("open"); els.scrim.classList.remove("show"); }

/* ── 初始化 ───────────────────────────────────────────── */
function wire() {
  els.newChat.addEventListener("click", newSession);
  els.modelTrigger.addEventListener("click", toggleMenu);
  document.addEventListener("click", (e) => { if (!els.modelPickerRoot.contains(e.target)) closeMenu(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenu(); });
  els.send.addEventListener("click", send);
  els.stop.addEventListener("click", stop);
  els.input.addEventListener("input", () => { autosize(); updateSendBtn(); });
  els.input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
  els.menuBtn.addEventListener("click", openSidebar);
  els.scrim.addEventListener("click", closeSidebar);
}

async function init() {
  hydrateIcons();
  wire();
  localStorage.setItem("session_id", currentSessionId);
  await loadModels();
  loadHealth();
  let gone = false;
  try {
    const r = await fetch("/api/sessions/" + encodeURIComponent(currentSessionId));
    if (r.status === 404) gone = true;
  } catch { /* 服务端不可用：按空会话渲染，下一次发送会再登记 */ }
  if (gone) {
    // 上次记住的会话已经不存在（被删 / 换了用户）：直接开一条新的。
    // 不处理的话，用户接着提问会让后端 touch 把它「复活」，删除等于没删。
    await newSession();
    updateSendBtn();
    return;
  }
  await renderHistory(currentSessionId);
  refreshSessions();
  updateSendBtn();
}

init();