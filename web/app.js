// eclipse web console: talks to the local eclipse-serve HTTP API.
// All generation happens locally on the CPU; this script only handles UI.

const log = document.getElementById('log');
const statusEl = document.getElementById('status');
const form = document.getElementById('f');
const input = document.getElementById('m');
const sendBtn = document.getElementById('btn-send');
const waiting = document.getElementById('waiting');
const archiveName = document.getElementById('archive-name');
const archiveList = document.getElementById('archive-list');

function add(cls, text) {
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
  return d;
}

async function api(path, options) {
  const r = await fetch(path, options);
  const text = await r.text();
  try { return JSON.parse(text); } catch (e) { return { error: text }; }
}

async function refreshStatus() {
  try {
    const j = await api('/status');
    if (j.status) statusEl.textContent = j.status;
  } catch (err) {
    statusEl.textContent = '状态不可用：' + err;
  }
}

async function send(text) {
  sendBtn.disabled = true;
  input.disabled = true;
  waiting.hidden = false;
  add('user', text);
  const pending = add('ai', '…');
  try {
    const j = await api('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text }),
    });
    if (j.error) {
      pending.className = 'msg error';
      pending.textContent = '服务器错误：' + j.error;
    } else {
      pending.textContent = j.reply;
      statusEl.textContent = j.status || '';
    }
  } catch (err) {
    pending.className = 'msg error';
    pending.textContent = '请求失败：' + err;
  }
  waiting.hidden = true;
  sendBtn.disabled = false;
  input.disabled = false;
  input.focus();
}

form.onsubmit = function (e) {
  e.preventDefault();
  const t = input.value.trim();
  if (!t) return;
  input.value = '';
  send(t);
};

document.getElementById('btn-reset').onclick = async function () {
  await api('/reset', { method: 'POST' });
  log.textContent = '';
  add('sys', '（对话已重置）');
  refreshStatus();
};

document.getElementById('btn-save').onclick = async function () {
  const name = archiveName.value.trim();
  if (!name) { add('sys', '（请输入档案名）'); return; }
  const j = await api('/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  });
  if (j.error) { add('sys', '保存失败：' + j.error); return; }
  add('sys', '（已保存 ' + name + ' · ' + j.tokens + ' tokens）');
  refreshArchives();
};

document.getElementById('btn-load').onclick = async function () {
  const name = archiveName.value.trim() || archiveList.value;
  if (!name) { add('sys', '（请输入或选择档案名）'); return; }
  const j = await api('/load', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  });
  if (j.error) { add('sys', '加载失败：' + j.error); return; }
  add('sys', '（已加载 ' + name + '）');
  refreshStatus();
};

async function refreshArchives() {
  const j = await api('/archives');
  archiveList.innerHTML = '';
  if (j.archives) {
    for (const n of j.archives) {
      const opt = document.createElement('option');
      opt.value = n;
      opt.textContent = n;
      archiveList.appendChild(opt);
    }
  }
}
document.getElementById('btn-list').onclick = refreshArchives;

add('sys', 'eclipse 本地控制台。模型与推理都在本机 CPU 上运行；KV 缓存跨请求复用，多轮上下文只计算增量。');
refreshStatus();
refreshArchives();
