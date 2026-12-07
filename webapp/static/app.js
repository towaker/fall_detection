/* 摔倒检测网页控制台 —— 前端逻辑
 * 设计要点：
 *  1) 摄像头 / 视频文件都由【浏览器】采集，逐帧 JPEG 上传，服务器无需摄像头、无需显示器。
 *  2) 摄像头用墙钟时间轴，视频文件用 video.currentTime 时间轴，
 *     与后端状态机的 alert_hold_seconds（按秒计）严格对齐。
 *  3) 逐帧请求串行化（busy 标志），CPU 推理慢时不会积压请求队列。
 */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const CAP_W = 640;          // 上传帧的最大宽度，兼顾关键点精度与云端带宽
  const TARGET_FPS = 10;      // 目标发送帧率；实际帧率受推理耗时限制
  const TOKEN_KEY = 'falldet_token';

  const el = {
    feed: $('feed'), placeholder: $('placeholder'), alertFlash: $('alertFlash'),
    srcVideo: $('srcVideo'), canvas: $('capCanvas'),
    cardCamera: $('cardCamera'), cardVideo: $('cardVideo'),
    curSource: $('curSource'), runState: $('runState'), runDot: $('runDot'),
    btnStart: $('btnStart'), btnStop: $('btnStop'),
    videoFile: $('videoFile'), videoName: $('videoName'),
    stateBadge: $('stateBadge'), foundTag: $('foundTag'),
    scoreNum: $('scoreNum'), scoreBar: $('scoreBar'), barMark: $('barMark'), scoreHint: $('scoreHint'),
    mLstm: $('mLstm'), mGeo: $('mGeo'), mKpts: $('mKpts'), mFps: $('mFps'),
    timeMeta: $('timeMeta'), feedMeta: $('feedMeta'),
    alertList: $('alertList'), alertCount: $('alertCount'), soundChk: $('soundChk'),
    settingsGrid: $('settingsGrid'),
    tokenBox: $('tokenBox'), tokenInput: $('tokenInput'),
    pillStatus: $('pillStatus'), pillDevice: $('pillDevice'), pillModel: $('pillModel'),
    trainFile: $('trainFile'), trainName: $('trainName'),
    btnTrain: $('btnTrain'), btnStopTrain: $('btnStopTrain'),
    epochs: $('epochs'), hidden: $('hidden'), trainTip: $('trainTip'),
    trainStage: $('trainStage'), trainPct: $('trainPct'), trainBar: $('trainBar'),
    metricsRow: $('metricsRow'), trainLog: $('trainLog'),
    toast: $('toast'), sidText: $('sidText'),
  };

  const ctx2d = el.canvas.getContext('2d');
  const sid = 'web_' + Math.random().toString(36).slice(2, 10) + '_' + Date.now().toString(36);
  el.sidText.textContent = '会话 ' + sid;

  let mode = 'camera';          // camera | video
  let running = false;
  let busy = false;
  let stream = null;
  let videoUrl = null;
  let videoFile = null;
  let rafId = 0;
  let startWall = 0;
  let lastSend = 0;
  let frameCount = 0;
  let fpsWindowStart = 0;
  let consecutiveErrors = 0;
  let alertCount = 0;
  let cfg = {};
  let trainJobId = null;
  let toastTimer = 0;

  // ---------------------------------------------------------------- 工具
  function toast(msg, isErr) {
    el.toast.textContent = msg;
    el.toast.className = 'toast show' + (isErr ? ' err' : '');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.toast.className = 'toast'; }, 3200);
  }

  function token() { return localStorage.getItem(TOKEN_KEY) || ''; }

  function authHeaders(json) {
    const h = {};
    const t = token();
    if (t) h['X-Auth-Token'] = t;
    if (json) h['Content-Type'] = 'application/json';
    return h;
  }

  async function getJSON(path) {
    const r = await fetch(path, { headers: authHeaders(false) });
    const j = await r.json().catch(() => ({ error: '响应不是 JSON' }));
    if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    return j;
  }

  async function postJSON(path, payload) {
    const r = await fetch(path, {
      method: 'POST', headers: authHeaders(true), body: JSON.stringify(payload || {}),
    });
    const j = await r.json().catch(() => ({ error: '响应不是 JSON' }));
    if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    return j;
  }

  async function postForm(path, form) {
    const r = await fetch(path, { method: 'POST', headers: authHeaders(false), body: form });
    const j = await r.json().catch(() => ({ error: '响应不是 JSON' }));
    if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    return j;
  }

  function beep() {
    if (!el.soundChk.checked) return;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ac = new AC();
      const osc = ac.createOscillator(), gain = ac.createGain();
      osc.type = 'sine'; osc.frequency.value = 880;
      gain.gain.setValueAtTime(0.0001, ac.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.25, ac.currentTime + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, ac.currentTime + 0.45);
      osc.connect(gain); gain.connect(ac.destination);
      osc.start(); osc.stop(ac.currentTime + 0.46);
      setTimeout(() => ac.close(), 700);
    } catch (e) { /* 浏览器禁止自动播放音频时静默忽略 */ }
  }

  // ---------------------------------------------------------------- 健康检查
  async function loadHealth() {
    try {
      const r = await fetch('/api/health');   // 健康检查不鉴权
      const j = await r.json();
      el.pillStatus.textContent = j.status === 'ok' ? '服务在线' : '服务异常';
      el.pillStatus.className = 'pill ' + (j.status === 'ok' ? 'ok' : 'bad');
      el.pillDevice.textContent = '设备 ' + j.device;
      el.pillModel.textContent = (j.lstm_ready ? 'LSTM 就绪' : '仅几何兜底') + ' · ' + j.pose_model;
      el.pillModel.className = 'pill ' + (j.lstm_ready ? '' : 'bad');
      if (j.auth_required) {
        el.tokenBox.hidden = false;
        el.tokenInput.value = token();
      }
    } catch (e) {
      el.pillStatus.textContent = '服务不可达';
      el.pillStatus.className = 'pill bad';
    }
  }

  // ---------------------------------------------------------------- 参数设置
  const SETTING_DEFS = [
    { key: 'fall_threshold', name: '摔倒判定阈值', min: 0.05, max: 0.99, step: 0.01,
      hint: '越高越不容易报警；漏报多就调低' },
    { key: 'alert_hold_seconds', name: '倒地保持秒数', min: 0.2, max: 30, step: 0.1,
      hint: '持续倒地超过此秒数才告警；越大误报越少、响应越慢' },
    { key: 'geo_tilt_thresh', name: '躯干倾角阈值', min: 0.05, max: 0.95, step: 0.01,
      hint: '越小越容易把身体倾斜判成躺平' },
    { key: 'kpt_min_conf', name: '关键点可见阈值', min: 0.01, max: 0.9, step: 0.01,
      hint: '调低能保留更多低置信度点，抗遮挡更强' },
    { key: 'score_smooth', name: '分数平滑', min: 0, max: 0.9, step: 0.05,
      hint: '0=不平滑；调大抑制抖动但响应变慢' },
  ];
  const BOOL_DEFS = [
    { key: 'use_geometric', name: 'LSTM + 几何融合', hint: '建议开启：新场景下 LSTM 分数可能一直很低' },
    { key: 'geo_use_torso', name: '躯干几何判据', hint: '用躯干倾角 + 头髋相对高度判断躺平' },
    { key: 'kpt_smooth_enabled', name: '关键点时序补全', hint: '背对镜头 / 身体出画时借用最近几帧关键点' },
    { key: 'geo_use_box_fallback', name: '检测框兜底', hint: '关键点不足时改用 YOLO 检测框判断横躺' },
  ];

  function renderSettings(params) {
    cfg = Object.assign({}, params);
    el.settingsGrid.innerHTML = '';
    SETTING_DEFS.forEach((d) => {
      const v = Number(params[d.key]);
      const box = document.createElement('div');
      box.className = 'setting';
      box.innerHTML =
        '<div class="s-top"><span class="s-name"></span><span class="s-val"></span></div>' +
        '<div class="s-hint"></div>' +
        '<input type="range">';
      box.querySelector('.s-name').textContent = d.name;
      box.querySelector('.s-hint').textContent = d.hint;
      const range = box.querySelector('input');
      range.min = d.min; range.max = d.max; range.step = d.step; range.value = v;
      const label = box.querySelector('.s-val');
      label.textContent = Number(v).toFixed(2);
      range.addEventListener('input', () => { label.textContent = Number(range.value).toFixed(2); });
      range.addEventListener('change', () => saveSetting(d.key, Number(range.value)));
      el.settingsGrid.appendChild(box);
    });
    BOOL_DEFS.forEach((d) => {
      const box = document.createElement('div');
      box.className = 'setting bool';
      box.innerHTML =
        '<div><div class="s-name"></div><div class="s-hint"></div></div>' +
        '<label class="switch"><input type="checkbox"><span></span></label>';
      box.querySelector('.s-name').textContent = d.name;
      box.querySelector('.s-hint').textContent = d.hint;
      const cb = box.querySelector('input');
      cb.checked = !!params[d.key];
      cb.addEventListener('change', () => saveSetting(d.key, cb.checked));
      el.settingsGrid.appendChild(box);
    });
    updateThresholdMark();
  }

  function updateThresholdMark() {
    const th = Number(cfg.fall_threshold || 0.55);
    el.barMark.style.left = (th * 100).toFixed(1) + '%';
    el.scoreHint.textContent = '虚线为告警阈值 ' + th.toFixed(2) +
      '；还需持续倒地 ' + Number(cfg.alert_hold_seconds || 2).toFixed(1) + ' 秒才确认告警';
  }

  async function saveSetting(key, value) {
    try {
      await postJSON('/api/config', { [key]: value });
      cfg[key] = value;
      updateThresholdMark();
      toast('已生效：' + key + ' = ' + value);
    } catch (e) {
      toast('保存失败：' + e.message, true);
      loadConfig();   // 回滚显示
    }
  }

  async function loadConfig() {
    try {
      const j = await getJSON('/api/config');
      renderSettings(j.params);
    } catch (e) {
      toast('读取参数失败：' + e.message, true);
    }
  }

  // ---------------------------------------------------------------- 输入方式
  function selectMode(next) {
    if (next === mode) return;
    if (running) stop('已切换输入方式，检测自动停止');
    mode = next;
    el.cardCamera.classList.toggle('selected', mode === 'camera');
    el.cardVideo.classList.toggle('selected', mode === 'video');
    el.cardCamera.setAttribute('aria-pressed', String(mode === 'camera'));
    el.cardVideo.setAttribute('aria-pressed', String(mode === 'video'));
    el.curSource.textContent = mode === 'camera' ? '实时摄像头' : '视频文件';
    resetView();
  }

  [el.cardCamera, el.cardVideo].forEach((card) => {
    card.addEventListener('click', () => selectMode(card.dataset.source));
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectMode(card.dataset.source); }
    });
  });

  el.videoFile.addEventListener('change', () => {
    const f = el.videoFile.files[0];
    if (!f) return;
    if (running) stop('已重新上传视频，检测自动停止');
    videoFile = f;
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    videoUrl = URL.createObjectURL(f);
    el.srcVideo.srcObject = null;
    el.srcVideo.src = videoUrl;
    el.srcVideo.currentTime = 0;
    el.videoName.textContent = f.name;
    el.videoName.classList.add('has');
    selectMode('video');
    toast('视频已就绪：' + f.name + '，点击「开始检测」');
  });

  // ---------------------------------------------------------------- 采集循环
  function prepareCanvas(v) {
    const scale = Math.min(1, CAP_W / v.videoWidth);
    const w = Math.max(2, Math.round(v.videoWidth * scale));
    const h = Math.max(2, Math.round(v.videoHeight * scale));
    if (el.canvas.width !== w || el.canvas.height !== h) {
      el.canvas.width = w; el.canvas.height = h;
    }
  }

  function tick() {
    if (!running) return;
    rafId = requestAnimationFrame(tick);
    const now = performance.now();
    if (busy || now - lastSend < 1000 / TARGET_FPS) return;
    const v = el.srcVideo;
    if (v.readyState < 2 || !v.videoWidth) return;

    prepareCanvas(v);
    ctx2d.drawImage(v, 0, 0, el.canvas.width, el.canvas.height);
    const jpeg = el.canvas.toDataURL('image/jpeg', 0.72).split(',')[1];
    // 摄像头：墙钟秒；视频文件：视频自身时间轴秒（关键，不能混用）
    const t = mode === 'video' ? v.currentTime : (now - startWall) / 1000;
    lastSend = now;
    busy = true;
    postJSON('/api/frame', { sid: sid, image: jpeg, t: t })
      .then((out) => { consecutiveErrors = 0; renderFrame(out); })
      .catch((e) => {
        consecutiveErrors++;
        if (consecutiveErrors >= 3) stop('连续推理失败：' + e.message);
        else toast('推理失败：' + e.message, true);
      })
      .finally(() => { busy = false; });
  }

  function renderFrame(out) {
    if (out.image) {
      el.feed.src = 'data:image/jpeg;base64,' + out.image;
      el.placeholder.hidden = true;
      el.feed.hidden = false;
    }
    const s = Number(out.score || 0);
    el.scoreNum.textContent = s.toFixed(2);
    el.scoreNum.classList.toggle('hot', s >= Number(cfg.fall_threshold || 0.55));
    el.scoreBar.style.width = (s * 100).toFixed(1) + '%';
    el.scoreBar.classList.toggle('hot', s >= Number(cfg.fall_threshold || 0.55));

    const map = { '站立': 'stand', '摔倒过程': 'falling', '倒地静止': 'down' };
    el.stateBadge.textContent = out.state || '—';
    el.stateBadge.className = 'state-badge ' + (map[out.state] || '');
    el.foundTag.textContent = out.found ? '已检测到人' : '画面中未检测到人';
    el.foundTag.classList.toggle('yes', !!out.found);
    el.mLstm.textContent = Number(out.lstm || 0).toFixed(2);
    el.mGeo.textContent = Number(out.geo || 0).toFixed(2);
    el.mKpts.textContent = (out.n_kpts == null ? 0 : out.n_kpts) + ' / 17';
    el.timeMeta.textContent = 't = ' + Number(out.t || 0).toFixed(2) + 's';

    frameCount++;
    const now = performance.now();
    if (!fpsWindowStart) fpsWindowStart = now;
    else if (now - fpsWindowStart > 1000) {
      const fps = frameCount * 1000 / (now - fpsWindowStart);
      el.mFps.textContent = fps.toFixed(1) + ' fps';
      el.feedMeta.textContent = '叠加骨架 / 检测框 / 状态 · ' + fps.toFixed(1) + ' fps · ' +
        el.canvas.width + '×' + el.canvas.height;
      frameCount = 0; fpsWindowStart = now;
    }

    if (out.alert) {
      addAlert(out.alert);
      beep();
      el.alertFlash.classList.add('show');
      setTimeout(() => el.alertFlash.classList.remove('show'), 2600);
    }
  }

  function addAlert(a) {
    if (el.alertList.querySelector('li.empty')) el.alertList.innerHTML = '';
    alertCount++;
    el.alertCount.textContent = alertCount;
    const li = document.createElement('li');
    li.innerHTML = '<span><span class="a-main">摔倒告警</span>' +
      '<span class="a-sub"> · 置信度 ' + Number(a.score || 0).toFixed(2) + '</span></span>' +
      '<span class="a-sub"></span>';
    li.querySelector('.a-sub:last-child').textContent =
      a.time + ' · 视频 ' + a.start_sec + 's ~ ' + a.end_sec + 's';
    el.alertList.prepend(li);
    while (el.alertList.children.length > 30) el.alertList.lastChild.remove();
  }

  function resetView() {
    el.feed.removeAttribute('src');
    el.feed.hidden = true;
    el.placeholder.hidden = false;
    el.stateBadge.textContent = '未开始';
    el.stateBadge.className = 'state-badge idle';
    el.scoreNum.textContent = '0.00'; el.scoreNum.classList.remove('hot');
    el.scoreBar.style.width = '0%'; el.scoreBar.classList.remove('hot');
    el.mLstm.textContent = '0.00'; el.mGeo.textContent = '0.00';
    el.mKpts.textContent = '0 / 17'; el.mFps.textContent = '—';
    el.timeMeta.textContent = 't = 0.00s';
    el.foundTag.textContent = '未检测到人'; el.foundTag.classList.remove('yes');
    el.alertList.innerHTML = '<li class="empty">本次会话暂无告警</li>';
    el.alertCount.textContent = '0'; alertCount = 0;
    el.feedMeta.textContent = '画面上会叠加骨架、检测框与状态';
    frameCount = 0; fpsWindowStart = 0; lastSend = 0;
  }

  function setRunningUI(on, msg) {
    running = on;
    el.btnStart.disabled = on;
    el.btnStop.disabled = !on;
    el.runDot.classList.toggle('live', on);
    el.runState.textContent = msg;
  }

  async function start() {
    if (running) return;
    if (mode === 'video' && !videoFile) { toast('请先在「视频文件」卡片里上传视频', true); return; }
    try {
      await postJSON('/api/reset', { sid: sid });
    } catch (e) { toast('重置会话失败：' + e.message, true); return; }

    resetView();
    try {
      if (mode === 'camera') {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          throw new Error('浏览器不支持摄像头采集；云端 HTTP 环境请用 HTTPS 访问，或改用视频文件模式');
        }
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
          audio: false,
        });
        // 先彻底清掉文件源；直接置 src='' 会让浏览器把当前页面当媒体去请求
        el.srcVideo.removeAttribute('src');
        el.srcVideo.load();
        el.srcVideo.srcObject = stream;
        el.srcVideo.loop = false;
      } else {
        if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
        el.srcVideo.srcObject = null;
        el.srcVideo.src = videoUrl;
        el.srcVideo.currentTime = 0;
      }
      await el.srcVideo.play();
    } catch (e) {
      toast('无法打开输入源：' + e.message, true);
      el.runState.textContent = '启动失败 · ' + e.message;
      return;
    }

    consecutiveErrors = 0;
    busy = false;
    startWall = performance.now();
    setRunningUI(true, mode === 'camera' ? '运行中 · 实时摄像头' : '运行中 · 视频文件（按视频时间轴）');
    tick();
  }

  function stop(msg) {
    if (!running && !rafId) return;
    cancelAnimationFrame(rafId); rafId = 0;
    el.srcVideo.pause();
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    el.srcVideo.srcObject = null;
    busy = false;
    setRunningUI(false, msg || '已停止 · 可再次点击「开始检测」');
  }

  el.btnStart.addEventListener('click', start);
  el.btnStop.addEventListener('click', () => stop());
  el.srcVideo.addEventListener('ended', () => {
    if (mode === 'video' && running) stop('视频播放完毕 · 检测已结束');
  });
  window.addEventListener('beforeunload', () => {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (videoUrl) URL.revokeObjectURL(videoUrl);
  });

  el.tokenInput.addEventListener('change', () => {
    localStorage.setItem(TOKEN_KEY, el.tokenInput.value.trim());
    toast('口令已保存，正在重新读取配置');
    loadHealth(); loadConfig(); pollTrain();
  });

  // ---------------------------------------------------------------- 一键训练
  el.trainFile.addEventListener('change', () => {
    const f = el.trainFile.files[0];
    el.trainName.textContent = f ? f.name : '尚未选择训练集';
    el.trainName.classList.toggle('has', !!f);
  });

  el.btnTrain.addEventListener('click', async () => {
    const f = el.trainFile.files[0];
    if (!f) { toast('请先上传训练集 .zip', true); return; }
    const form = new FormData();
    form.append('trainset', f);
    form.append('epochs', el.epochs.value || '50');
    form.append('hidden', el.hidden.value || '64');
    el.btnTrain.disabled = true;
    try {
      const j = await postForm('/api/train', form);
      trainJobId = j.job;
      el.trainTip.textContent = '任务 ' + trainJobId + ' 已在服务器后台运行，可关闭页面稍后回来查看。';
      el.trainLog.textContent = '训练任务已提交…\n';
      toast('训练任务已提交');
      pollTrain();
    } catch (e) {
      toast('提交训练失败：' + e.message, true);
      el.btnTrain.disabled = false;
    }
  });

  // 停止训练：只发信号，后台在视频/帧/epoch 边界安全收尾。
  // 加一层确认，避免几百个视频抽到一半被误点；文案把"不会动线上权重"讲清楚。
  el.btnStopTrain.addEventListener('click', async () => {
    const ok = window.confirm(
      '确定要停止当前训练吗？\n\n' +
      '· 当前这一帧 / 这一步会先安全跑完，最多等几十秒\n' +
      '· 线上权重不会被替换，检测模型保持原样\n' +
      '· 已抽好的关键点 CSV 保留在服务器任务目录里\n' +
      '· 上传的 zip 临时文件会被删除\n\n' +
      '停止后可以随时重新上传训练集再训。'
    );
    if (!ok) return;
    el.btnStopTrain.disabled = true;
    try {
      const j = await postJSON('/api/train/cancel', { job: trainJobId });
      if (!j.ok) {
        toast(j.message || '未能停止训练', true);
      } else {
        toast('已发出停止信号，正在安全收尾');
        el.trainTip.textContent = '正在停止：等待当前步骤安全收尾，线上权重不会被替换。';
      }
    } catch (e) {
      toast('停止失败：' + e.message, true);
    }
    pollTrain();
  });

  const METRIC_LABELS = {
    accuracy: '准确率', precision: '精确率', recall: '召回率',
    f1: 'F1', fpr: '误报率', latency: '告警延迟(s)',
    tp: 'TP', fp: 'FP', tn: 'TN', fn: 'FN',
  };

  function renderMetrics(m) {
    if (!m) { el.metricsRow.hidden = true; el.metricsRow.innerHTML = ''; return; }
    const keys = ['accuracy', 'precision', 'recall', 'f1', 'fpr', 'latency'];
    el.metricsRow.innerHTML = keys.filter((k) => m[k] != null).map((k) =>
      '<div class="metric"><span>' + METRIC_LABELS[k] + '</span><b>' +
      (typeof m[k] === 'number' ? m[k].toFixed(k === 'latency' ? 2 : 4) : m[k]) + '</b></div>'
    ).join('');
    el.metricsRow.hidden = false;
  }

  async function pollTrain() {
    try {
      const url = '/api/train/status' + (trainJobId ? '?job=' + encodeURIComponent(trainJobId) : '');
      const j = await getJSON(url);
      el.trainStage.textContent = j.stage || '—';
      const p = Number(j.progress || 0);
      el.trainPct.textContent = p + '%';
      el.trainBar.style.width = p + '%';
      if (j.logs && j.logs.length) {
        const atBottom = el.trainLog.scrollTop + el.trainLog.clientHeight >= el.trainLog.scrollHeight - 30;
        el.trainLog.textContent = j.logs.join('\n');
        if (atBottom) el.trainLog.scrollTop = el.trainLog.scrollHeight;
      }
      renderMetrics(j.metrics);
      const active = j.status === 'running' || j.status === 'queued';
      // 已发出停止信号但后台还没收尾完：禁用两个按钮，避免重复点或抢着开新任务
      const cancelling = active && !!j.cancel_requested;
      el.btnTrain.disabled = active;
      el.btnStopTrain.disabled = !active || cancelling;
      if (cancelling) {
        el.trainStage.textContent = '正在停止训练…（等待当前步骤安全收尾）';
      }
      if (j.status === 'done') {
        if (j.activated === false) {
          el.trainStage.textContent = '完成，但新权重未启用：F1 / 召回不达标，已保留原模型';
          el.trainTip.textContent = '保护生效：指标不达标的模型不会替换线上权重。请增加训练数据、把轮数调到 50 以上再试。';
        } else {
          el.trainStage.textContent = '完成 · 新权重已启用，在线会话已自动重载';
        }
        el.btnTrain.disabled = false;
      } else if (j.status === 'failed') {
        // 后台日志里已经有 [失败] 行，这里不再重复追加（轮询会每 2 秒执行一次）
        el.trainStage.textContent = '失败 · ' + (j.error || '未知错误');
        el.btnTrain.disabled = false;
      } else if (j.status === 'cancelled') {
        el.trainStage.textContent = '已停止 · 线上权重未改动';
        el.trainTip.textContent = '训练已安全终止：未替换权重、未重载在线会话。已抽好的关键点保留在 results/webtrain/<任务ID>/ 供排查，可重新上传训练集再训。';
        el.btnTrain.disabled = false;
        el.btnStopTrain.disabled = true;
      }
    } catch (e) { /* 轮询失败静默，下次再试 */ }
  }

  // ---------------------------------------------------------------- 启动
  loadHealth();
  loadConfig();
  pollTrain();
  setInterval(pollTrain, 2000);
})();
