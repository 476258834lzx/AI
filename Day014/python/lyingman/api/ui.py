"""Built-in browser UI for the Werewolf product loop."""

UI_HTML = r"""
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Lyingman Werewolf</title>
  <style>
    :root {
      --bg: #f5f7fa;
      --panel: #ffffff;
      --soft: #eef2f6;
      --text: #151b28;
      --muted: #667085;
      --line: #d7dde7;
      --teal: #0f766e;
      --blue: #245ddb;
      --red: #b42318;
      --amber: #b54708;
      --green: #067647;
      --shadow: 0 10px 26px rgba(15, 23, 42, .08);
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--text); background: var(--bg); letter-spacing: 0; }
    button, input, select, textarea { font: inherit; }
    button { min-height: 36px; border: 1px solid var(--line); border-radius: 6px; background: #fff; color: var(--text); padding: 8px 11px; cursor: pointer; }
    button.primary { background: var(--teal); border-color: var(--teal); color: #fff; }
    button.blue { background: var(--blue); border-color: var(--blue); color: #fff; }
    button.danger { background: var(--red); border-color: var(--red); color: #fff; }
    button:disabled { opacity: .48; cursor: not-allowed; }
    input, select, textarea { width: 100%; border: 1px solid var(--line); border-radius: 6px; background: #fff; color: var(--text); padding: 8px; }
    textarea { min-height: 128px; resize: vertical; line-height: 1.45; }
    header { min-height: 54px; display: flex; align-items: center; justify-content: space-between; gap: 14px; padding: 10px 18px; background: #111827; color: #fff; }
    h1 { margin: 0; font-size: 18px; }
    h2 { margin: 0; font-size: 15px; }
    h3 { margin: 0; font-size: 14px; }
    .top-meta { display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: 8px; color: #d0d5dd; font-size: 13px; }
    .app { min-height: 100vh; display: grid; grid-template-rows: auto 1fr; }
    .layout { display: grid; grid-template-columns: minmax(260px, 300px) minmax(0, 1fr) minmax(300px, 360px); gap: 14px; padding: 14px; align-items: start; }
    .panel { min-width: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; box-shadow: var(--shadow); overflow: hidden; }
    .panel-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 12px 14px; border-bottom: 1px solid var(--line); background: var(--soft); }
    .panel-body { padding: 12px; display: grid; gap: 12px; }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .field label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
    .seg { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
    .seg button.active { background: #e7f6f3; border-color: var(--teal); color: #07534e; font-weight: 700; }
    .phase-card { display: grid; gap: 8px; padding: 12px; border: 1px solid var(--line); border-radius: 8px; background: #fbfcfe; }
    .phase-main { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
    .phase-title { font-size: 20px; font-weight: 800; }
    .phase-sub { color: var(--muted); font-size: 13px; }
    .status { padding: 10px 12px; border-radius: 6px; background: #f2f4f7; color: var(--muted); font-size: 13px; word-break: break-word; }
    .status.ok { background: #ecfdf3; color: var(--green); }
    .status.error { background: #fef3f2; color: var(--red); }
    .status.warn { background: #fffaeb; color: var(--amber); }
    .tags { display: flex; flex-wrap: wrap; gap: 6px; }
    .tag { display: inline-flex; align-items: center; border-radius: 999px; padding: 2px 7px; font-size: 12px; background: #eef4ff; color: #3538cd; white-space: nowrap; }
    .tag.green { background: #ecfdf3; color: var(--green); }
    .tag.red { background: #fef3f2; color: var(--red); }
    .tag.gray { background: #f2f4f7; color: #475467; }
    .tag.amber { background: #fffaeb; color: var(--amber); }
    .private { white-space: pre-wrap; background: #fffbeb; border: 1px solid #fedf89; border-radius: 8px; padding: 10px; min-height: 70px; color: #713b12; }
    .action-box { display: grid; gap: 10px; padding: 12px; border: 2px solid #c7d7fe; border-radius: 8px; background: #f8fbff; }
    #actionControls { display: grid; gap: 10px; }
    .speech-box { display: grid; gap: 6px; }
    .speech-box h3 { font-size: 16px; }
    .speech-box.active textarea { border-color: var(--blue); box-shadow: 0 0 0 2px rgba(36, 93, 219, .12); }
    .hint { color: var(--muted); font-size: 12px; line-height: 1.45; }
    .public-status { display: none; }
    .button-row { display: flex; flex-wrap: wrap; gap: 8px; }
    .board { display: grid; grid-template-columns: repeat(auto-fill, minmax(132px, 1fr)); gap: 10px; }
    .seat { min-height: 118px; display: grid; gap: 6px; border: 1px solid var(--line); border-radius: 8px; background: #fff; padding: 10px; }
    .seat.dead { background: #f8fafc; color: #98a2b3; }
    .seat.current { outline: 2px solid var(--blue); }
    .seat.viewer { border-color: var(--teal); box-shadow: inset 0 0 0 1px var(--teal); }
    .seat-name { display: flex; justify-content: space-between; gap: 6px; font-weight: 700; }
    .muted { color: var(--muted); font-size: 13px; }
    .auto-log { display: grid; gap: 6px; max-height: 160px; overflow: auto; }
    .auto-item, .record { border: 1px solid var(--line); border-radius: 6px; padding: 8px; font-size: 13px; background: #fff; }
    .tabs { display: flex; background: var(--soft); border-bottom: 1px solid var(--line); overflow: auto; }
    .tabs button { border: 0; border-radius: 0; background: transparent; white-space: nowrap; }
    .tabs button.active { background: #fff; color: var(--teal); font-weight: 700; }
    .tab-body { display: none; padding: 12px; }
    .tab-body.active { display: block; }
    .records-panel { position: sticky; top: 12px; max-height: calc(100vh - 24px); }
    .record-list { display: grid; gap: 6px; max-height: min(420px, calc(100vh - 120px)); overflow: auto; }
    .replay-controls { display: grid; gap: 8px; margin-bottom: 10px; }
    .replay-list { display: grid; gap: 6px; max-height: min(360px, calc(100vh - 240px)); overflow: auto; }
    .replay-item { width: 100%; text-align: left; border: 1px solid var(--line); border-radius: 6px; background: #fff; padding: 8px; min-height: 44px; }
    .replay-item.active { border-color: var(--teal); background: #e7f6f3; color: #07534e; font-weight: 700; }
    .winner { display: none; background: #ecfdf3; color: #054f31; border: 1px solid #abefc6; border-radius: 8px; padding: 12px; font-weight: 800; }
    .stepbar { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 4px; }
    .step { min-height: 7px; border-radius: 999px; background: #d0d5dd; }
    .step.done { background: var(--teal); }
    @media (max-width: 1180px) { .layout { grid-template-columns: 1fr; } .layout section:nth-child(2) { order: -1; } .records-panel { position: static; max-height: none; } .board { grid-template-columns: repeat(auto-fill, minmax(145px, 1fr)); } }
    @media (max-width: 560px) { header { align-items: flex-start; flex-direction: column; } .layout { padding: 8px; } .grid-2 { grid-template-columns: 1fr; } .button-row { display: grid; grid-template-columns: 1fr; } }
  </style>
</head>
<body>
<div class="app">
  <header>
    <h1>Lyingman Werewolf</h1>
    <div class="top-meta"><span id="gameIdText">未创建对局</span><span id="phaseText">阶段 -</span><span id="seqText">seq -</span></div>
  </header>
  <main class="layout">
    <section class="panel">
      <div class="panel-head"><h2>控制台</h2><span id="modeTag" class="tag green">游戏模式</span></div>
      <div class="panel-body">
        <div class="seg"><button id="modePlayer" class="active" type="button">游戏模式</button><button id="modeSpectator" type="button">观战模式</button></div>
        <div class="grid-2"><div class="field"><label>人数</label><select id="playerCount"></select></div><div class="field"><label>随机种子</label><input id="seed" type="number" value="7" /></div></div>
        <div class="field"><label id="viewerLabel">我的视角</label><select id="viewer"></select><div id="viewerLockHint" class="hint"></div></div>
        <button id="createBtn" class="primary" type="button">开始新局</button>
        <div class="grid-2"><button id="refreshBtn" type="button">同步状态</button><button id="revealBtn" type="button">揭示身份/复盘视角</button></div>
        <div id="agentStatus" class="status">AI runtime / vLLM：检测中。</div>
        <div class="phase-card">
          <div class="phase-main"><div><div id="phaseName" class="phase-title">未开始</div><div id="turnHint" class="phase-sub">创建对局后显示当前行动。</div></div><span id="actorTag" class="tag gray">无行动者</span></div>
          <div class="stepbar" id="stepbar"></div>
        </div>
        <div class="action-box">
          <h3>推进控制</h3>
          <div class="button-row"><button id="autoOneBtn" class="blue" type="button">AI 执行下一步</button><button id="autoRunBtn" class="blue" type="button">托管到我可操作</button><button id="autoWatchBtn" type="button">观战推进 10 步</button></div>
          <div id="autoStatus" class="status">未自动推进。</div>
          <div id="autoLog" class="auto-log"></div>
        </div>
        <div id="status" class="status">等待创建对局。</div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head"><h2>行动桌面</h2><span id="actionTag" class="tag amber">等待创建</span></div>
      <div class="panel-body">
        <div id="winner" class="winner"></div>
        <div id="privateMsg" class="private">创建对局后显示当前视角的私有信息。</div>
        <div class="action-box">
          <div class="phase-main"><h3 id="actionTitle">行动区</h3><span id="actionOwner" class="tag gray">未轮到行动</span></div>
          <div id="spectatorNotice" class="status warn" style="display:none">观战/复盘视角只读：不会提交玩家动作。</div>
          <div id="publicStatus" class="status public-status"></div>
          <div id="actionControls">
            <div class="grid-2"><div class="field"><label id="targetLabel">目标</label><select id="targetSelect"></select></div><div class="field"><label>多目标</label><select id="multiTargetSelect" multiple size="5"></select></div></div>
            <div id="targetHelp" class="hint"></div>
            <div id="speechBox" class="speech-box"><h3>发言区</h3><label id="speechLabel" class="muted" for="speechInput">仅发言阶段启用</label><textarea id="speechInput" placeholder="当前不是发言阶段" disabled></textarea></div>
            <div class="button-row"><button id="submitBtn" class="primary" type="button">提交当前行动</button><button id="skipBtn" type="button">跳过/弃权</button><button id="withdrawBtn" type="button">警上退水</button><button id="challengeBtn" type="button">骑士决斗</button><button id="boomBtn" class="danger" type="button">狼人自爆</button></div>
          </div>
        </div>
        <div id="board" class="board"></div>
      </div>
    </section>

    <section class="panel records-panel">
      <div class="tabs"><button data-tab="events" class="active" type="button">事件</button><button data-tab="speeches" type="button">发言</button><button data-tab="votes" type="button">票型</button><button data-tab="nights" type="button">夜晚</button><button data-tab="wolves" type="button">狼聊</button><button data-tab="agents" type="button">AI决策</button><button data-tab="replay" type="button">复盘</button></div>
      <div id="events" class="tab-body active"><div class="record-list" id="eventsList"></div></div>
      <div id="speeches" class="tab-body"><div class="record-list" id="speechesList"></div></div>
      <div id="votes" class="tab-body"><div class="record-list" id="votesList"></div></div>
      <div id="nights" class="tab-body"><div class="record-list" id="nightsList"></div></div>
      <div id="wolves" class="tab-body"><div class="record-list" id="wolvesList"></div></div>
      <div id="agents" class="tab-body"><div class="record-list" id="agentDecisionList"></div></div>
      <div id="replay" class="tab-body">
        <div class="replay-controls">
          <h3>复盘时间线</h3>
          <div class="grid-2"><div class="field"><label>复盘视角</label><select id="replayView"><option value="public">公共视角</option><option value="god">上帝视角</option><option value="player">玩家私有视角</option></select></div><div class="field"><label>玩家视角</label><select id="replayViewer"></select></div></div>
          <div class="button-row"><button id="loadReplayBtn" type="button">加载复盘快照</button><button id="liveBtn" type="button">回到实时</button></div>
          <div id="replayStatus" class="status">暂无复盘时间线。</div>
        </div>
        <div class="replay-list" id="replayList"></div>
      </div>
    </section>
  </main>
</div>
<script>
const state = { gameId: null, snapshot: null, mode: 'player', viewerId: 0, busy: false, autoLogs: [], lastDraftKey: '', publicDrafts: {}, replayTimeline: [], replaySeq: null, replayMode: false, liveMode: 'player' };
const $ = id => document.getElementById(id);
const GROUP_PHASES = new Set(['sheriff_election','sheriff_vote','day_vote']);
const DAY_INTERRUPT_PHASES = new Set(['sheriff_election','sheriff_speech','sheriff_vote','day_speech','day_vote']);
const SPEECH_PHASES = new Set(['wolf_chat','sheriff_speech','day_speech','last_words']);
const STOP_LABELS = { waiting_for_human_action:'停在你的个人行动', waiting_for_human_group_action:'停在你需要参与的公共行动', human_dead:'你的角色已死亡', game_over:'游戏结束', max_steps:'达到步数上限', action_rejected:'自动动作被规则拒绝', llm_unavailable:'LLM/vLLM 不可用' };
const PHASE_LABELS = {cupid_link:'丘比特连链', wild_child_idol:'野孩子选偶像', wolf_chat:'狼人夜聊', wolf_beauty:'狼美人魅惑', seer_check:'预言家查验', witch_heal:'女巫救人', witch_poison:'女巫毒人', guardian_protect:'守卫守护', flutist_charm:'吹笛人迷惑', hunter_choice:'猎人选枪', night_settle:'夜晚结算', death_shot:'死亡开枪', sheriff_election:'警长竞选', sheriff_speech:'警上发言', sheriff_vote:'警下投票', day_speech:'日常发言', day_vote:'日常投票', last_words:'遗言', badge_transfer:'警徽移交', game_over:'游戏结束'};
const FLOW = ['wolf_chat','seer_check','witch_heal','guardian_protect','sheriff_election','day_vote'];
const PUBLIC_HINT = '公共投票/报名只提交你的选择，不会立刻结算，缺席玩家可由 AI 托管补齐。';
for (let i = 5; i <= 15; i++) { const o = document.createElement('option'); o.value = i; o.textContent = `${i} 人`; $('playerCount').appendChild(o); }
$('playerCount').value = '9';
function phaseLabel(phase) { return PHASE_LABELS[phase] || phase || '-'; }
function setStatus(text, kind='') { $('status').className = `status ${kind}`; $('status').textContent = text; }
function setBusy(busy) { state.busy = busy; ['createBtn','refreshBtn','revealBtn','autoOneBtn','autoRunBtn','autoWatchBtn','submitBtn','skipBtn','withdrawBtn','challengeBtn','boomBtn','modePlayer','modeSpectator','loadReplayBtn','liveBtn'].forEach(id => $(id).disabled = busy || $(id).dataset.locked === '1'); }
async function api(path, options={}) { const res = await fetch(path, { headers: {'Content-Type':'application/json'}, ...options }); const text = await res.text(); const data = text ? JSON.parse(text) : null; if (!res.ok) throw new Error(data && data.detail ? data.detail : text || res.statusText); return data; }
async function refreshAgentStatus() { try { const data = await api('/agent-runtime'); const llm = data.llm || {}; const health = llm.health || {}; const usingLLM = Boolean(llm.last_success_at) && !llm.cooling_down; const mode = data.mode || data.runtime || 'heuristic'; const framework = data.framework || (data.product_loop && data.product_loop.agent_framework) || 'direct'; $('agentStatus').className = usingLLM ? 'status ok' : (llm.last_error || health.error ? 'status warn' : 'status'); $('agentStatus').textContent = data.runtime === 'multi_agent' ? `AI runtime / vLLM：${framework} / ${mode} / ${llm.model || '无模型'}${usingLLM ? ' / LLM 已连接' : (health.ready ? ' / vLLM 就绪' : (llm.last_error || health.error ? ' / 已降级：' + (llm.last_error || health.error) : ' / 等待首次调用'))}` : 'AI runtime / vLLM：启发式 fallback'; } catch(e) { $('agentStatus').className = 'status warn'; $('agentStatus').textContent = 'AI runtime / vLLM：状态读取失败'; } }
function playerName(id) { const p = state.snapshot && state.snapshot.players.find(x => x.id === id); return p ? `${p.id}号 ${p.name}` : `${id}号`; }
function names(ids) { return ids && ids.length ? ids.map(playerName).join('、') : '无'; }
function me(s) { return s && s.players.find(p => p.id === state.viewerId); }
function myRole(s) { const p = me(s); return p && p.role ? p.role : ''; }
function isLivePlay(s=state.snapshot) { return Boolean(s && s.mode === 'play' && s.phase !== 'game_over'); }
function effectiveViewerId(s=state.snapshot) { return isLivePlay(s) ? (s.human_player_id ?? state.viewerId) : state.viewerId; }
function canActPrimary(s) { return state.mode === 'player' && s.pending_actor_id === state.viewerId; }
function canSubmitPublicAction(s) { if (state.mode !== 'player' || !GROUP_PHASES.has(s.phase) || !me(s) || !me(s).alive) return false; const info = publicStatusFor(s); return !info || info.required.includes(state.viewerId); }
function canPlayerAct(s) { return canActPrimary(s) || canSubmitPublicAction(s); }
function canSelfDestruct(s) { const role = myRole(s); return state.mode === 'player' && me(s) && me(s).alive && DAY_INTERRUPT_PHASES.has(s.phase) && ['狼人','狼王','白狼王','狼美人'].includes(role); }
function canKnightChallenge(s) { return state.mode === 'player' && me(s) && me(s).alive && myRole(s) === '骑士' && ['sheriff_speech','day_speech','day_vote'].includes(s.phase); }
function draftKey(s) { return `${s.phase}:${s.pending_actor_id ?? 'public'}:${s.state_seq}`; }
function resetDraftIfNeeded(s) { const key = draftKey(s); if (key !== state.lastDraftKey) { $('speechInput').value = ''; state.lastDraftKey = key; } }
function publicDraftKey(s, viewerId=state.viewerId) { return `${state.gameId || s.game_id}:${s.day}:${s.phase}:${viewerId}`; }
function publicDraftPrefix(s) { return `${state.gameId || s.game_id}:${s.day}:${s.phase}:`; }
function hasMyPublicSubmission(s) { const info = publicStatusFor(s); return Boolean(info && info.mySubmitted); }
function renderViewerOptions(s) { const sel = $('viewer'); const replaySel = $('replayViewer'); const players = s.players || []; const locked = isLivePlay(s); const desired = String(locked ? (s.human_player_id ?? state.viewerId) : state.viewerId); sel.innerHTML = ''; if (replaySel) replaySel.innerHTML = ''; players.forEach(p => { const o = document.createElement('option'); o.value = p.id; o.textContent = `${p.id}号 ${p.name}`; sel.appendChild(o); if (replaySel) { const r = document.createElement('option'); r.value = p.id; r.textContent = `${p.id}号 ${p.name}`; replaySel.appendChild(r); } }); if ([...sel.options].some(o => o.value === desired)) sel.value = desired; state.viewerId = Number(sel.value || desired || 0); if (replaySel && [...replaySel.options].some(o => Number(o.value) === state.viewerId)) replaySel.value = String(state.viewerId); sel.disabled = locked; $('viewerLabel').textContent = locked ? '我的视角（已锁定）' : '我的视角'; $('viewerLockHint').textContent = locked ? '实时游玩固定真人视角，游戏结束后可进入复盘。' : ''; }
function renderStepbar(phase) { const el = $('stepbar'); el.innerHTML = ''; const idx = Math.max(0, FLOW.indexOf(phase)); FLOW.forEach((_, i) => { const d = document.createElement('div'); d.className = `step ${i <= idx ? 'done' : ''}`; el.appendChild(d); }); }
function syncModeButtons() { $('modePlayer').classList.toggle('active', state.mode === 'player'); $('modeSpectator').classList.toggle('active', state.mode === 'spectator'); $('modeTag').textContent = state.mode === 'player' ? '游戏模式' : '观战模式'; $('modeTag').className = state.mode === 'player' ? 'tag green' : 'tag amber'; }
function setMode(mode) { state.mode = mode; syncModeButtons(); }
function actionButtonLabel(s) { if (GROUP_PHASES.has(s.phase) && hasMyPublicSubmission(s)) return '等待其他玩家/AI'; const labels = {cupid_link:'确认连链', wild_child_idol:'确认偶像', wolf_chat:'提交狼聊', wolf_beauty:'确认魅惑', seer_check:'确认查验', witch_heal:'确认救人', witch_poison:'确认毒人', guardian_protect:'确认守护', flutist_charm:'确认迷惑', hunter_choice:'确认枪杀目标', death_shot:'确认死亡开枪', sheriff_election:'提交我的报名', sheriff_speech:'发表竞选发言', sheriff_vote:'提交我的警徽票', day_speech:'发表并过麦', day_vote:'提交我的放逐票', last_words:'发表遗言', badge_transfer:'移交/撕毁警徽'}; return labels[s.phase] || '提交当前行动'; }
function voteTypeFor(phase) { return phase === 'sheriff_vote' ? 'sheriff' : (phase === 'day_vote' ? 'exile' : ''); }
function existingVotesFor(type) { const votes = {}; if (!state.snapshot) return votes; (state.snapshot.votes || []).forEach(v => { if (v.vote_type === type && v.day === state.snapshot.day) votes[v.voter_id] = v.target_id; }); return votes; }
function rawArray(raw, keys) { for (const key of keys) { if (raw && Array.isArray(raw[key])) return raw[key].map(Number); } return []; }
function publicStatusFor(s) {
  if (!GROUP_PHASES.has(s.phase)) return null;
  const raw = s.public_action_status || {};
  let required = rawArray(raw, ['required_actor_ids','required_ids','required','need_submit','missing_or_submitted_ids','eligible_ids','voter_ids']);
  if (!required.length) required = s.players.filter(p => p.alive && (s.phase !== 'day_vote' || p.can_vote)).map(p => p.id);
  const voteType = voteTypeFor(s.phase);
  const voteSubmitted = voteType ? (s.votes || []).filter(v => v.day === s.day && v.vote_type === voteType).map(v => v.voter_id) : [];
  const localSubmitted = Object.keys(state.publicDrafts).filter(k => k.startsWith(publicDraftPrefix(s))).map(k => Number(k.slice(publicDraftPrefix(s).length)));
  const rawSubmitted = rawArray(raw, ['submitted_actor_ids','submitted_ids','submitted','done_ids']);
  let submitted = [...new Set([...rawSubmitted, ...voteSubmitted, ...localSubmitted])].filter(id => required.includes(id));
  let missing = rawArray(raw, ['pending_actor_ids','missing_ids','missing','pending_ids']).filter(id => required.includes(id));
  if (!missing.length) missing = required.filter(id => !submitted.includes(id));
  return { required, submitted, missing, mySubmitted: submitted.includes(state.viewerId) };
}
function renderPublicStatus(s) {
  const el = $('publicStatus');
  const help = $('targetHelp');
  const info = publicStatusFor(s);
  if (!info) { el.style.display = 'none'; help.textContent = ''; return; }
  el.style.display = 'block';
  el.className = `status public-status ${info.missing.length ? 'warn' : 'ok'}`;
  el.textContent = `公共阶段状态：需要 ${names(info.required)}；已提交 ${names(info.submitted)}；缺 ${names(info.missing)}。${info.mySubmitted ? '你已提交，等待其他玩家/AI。' : '你还未提交。'}`;
  help.textContent = PUBLIC_HINT;
}
function renderTargets(ids) { const target = $('targetSelect'); const multi = $('multiTargetSelect'); target.innerHTML = '<option value="">不选择</option>'; multi.innerHTML = ''; ids.forEach(id => { const a = document.createElement('option'); a.value = id; a.textContent = playerName(id); target.appendChild(a); const b = document.createElement('option'); b.value = id; b.textContent = playerName(id); multi.appendChild(b); }); }
function renderSnapshot(s) {
  state.snapshot = s;
  $('gameIdText').textContent = s.game_id ? `game ${s.game_id}` : '未创建对局'; $('phaseText').textContent = `${phaseLabel(s.phase)} / 第 ${s.day} 天`; $('seqText').textContent = `seq ${s.state_seq}`;
  $('phaseName').textContent = phaseLabel(s.phase); $('actorTag').textContent = s.pending_actor_id === null || s.pending_actor_id === undefined ? '公共行动' : `${playerName(s.pending_actor_id)} 行动`; renderStepbar(s.phase);
  renderViewerOptions(s); syncModeButtons(); resetDraftIfNeeded(s);
  const publicInfo = publicStatusFor(s); const publicSubmitted = Boolean(publicInfo && publicInfo.mySubmitted); const myTurn = canPlayerAct(s);
  $('turnHint').textContent = state.mode === 'spectator' ? '观战/复盘模式，只能推进和查看记录。' : (s.phase === 'game_over' ? '游戏已经结束' : (canActPrimary(s) ? '轮到你个人行动' : (canSubmitPublicAction(s) ? (publicSubmitted ? '你已提交公共选择，可托管 AI 补齐其他玩家。' : '公共投票/报名阶段，先提交你的选择。') : `等待 ${s.pending_actor_id === null ? '公共行动' : playerName(s.pending_actor_id)}`)));
  $('actionTag').textContent = state.mode === 'spectator' ? '观战只读' : (myTurn ? (publicSubmitted ? '已提交' : '可操作') : '等待中');
  $('actionTag').className = state.mode === 'spectator' ? 'tag amber' : (myTurn ? 'tag green' : 'tag gray');
  $('actionOwner').textContent = state.mode === 'spectator' ? '观战模式' : (myTurn ? (publicSubmitted ? '等待其他玩家/AI' : '当前视角可行动') : '未轮到当前视角');
  $('actionOwner').className = myTurn && state.mode === 'player' ? 'tag green' : 'tag gray'; $('submitBtn').textContent = actionButtonLabel(s);
  $('skipBtn').textContent = GROUP_PHASES.has(s.phase) ? '弃权/不上警' : '跳过/弃权';
  $('privateMsg').textContent = s.private_message || (state.mode === 'spectator' ? '观战模式只读：显示公开或复盘信息。' : '当前阶段没有私有信息。'); $('spectatorNotice').style.display = state.mode === 'spectator' ? 'block' : 'none'; $('actionControls').style.display = state.mode === 'spectator' ? 'none' : 'grid';
  $('winner').style.display = s.winner ? 'block' : 'none'; $('winner').textContent = s.winner ? `胜利方：${s.winner}。${s.winner_reason || ''}` : '';
  const speechActive = SPEECH_PHASES.has(s.phase); $('speechBox').classList.toggle('active', speechActive); $('speechLabel').textContent = speechActive ? '当前阶段启用' : '仅发言/狼聊/遗言/警上发言阶段启用'; $('speechInput').disabled = !speechActive; $('speechInput').placeholder = speechActive ? '在这里输入本轮发言' : '当前不是发言阶段';
  $('targetLabel').textContent = GROUP_PHASES.has(s.phase) ? '我的选择' : '目标';
  renderTargets(s.target_candidates || []); renderPublicStatus(s); renderBoard(s); renderRecords(s); updateButtons(s);
  if (myTurn && speechActive) setTimeout(() => $('speechInput').focus(), 0);
}
function renderBoard(s) { const board = $('board'); board.innerHTML = ''; s.players.forEach(p => { const div = document.createElement('div'); div.className = `seat ${p.alive ? '' : 'dead'} ${p.id === s.pending_actor_id ? 'current' : ''} ${state.mode === 'player' && p.id === state.viewerId ? 'viewer' : ''}`; div.innerHTML = `<div class="seat-name"><span>${p.id}号 ${p.name}</span>${p.is_sheriff ? '<span class="tag green">警长</span>' : ''}</div><div class="tags">${p.alive ? '<span class="tag green">存活</span>' : '<span class="tag gray">死亡</span>'}${p.can_vote ? '<span class="tag">有票</span>' : '<span class="tag gray">无票</span>'}</div><div class="muted">身份：${p.role || '未知'}</div><div class="muted">阵营：${p.camp || '未知'}</div>`; board.appendChild(div); }); }
function rec(text) { const d = document.createElement('div'); d.className = 'record'; d.textContent = text; return d; }
function fill(id, items) { const el = $(id); el.innerHTML = ''; (items.length ? items.slice().reverse() : ['暂无记录']).forEach(x => el.appendChild(rec(x))); }
function agentDecisionLines() {
  const rows = [];
  (state.replayTimeline || []).forEach(item => {
    const decision = item.agent_decision;
    if (!decision) return;
    const list = Array.isArray(decision) ? decision : [decision];
    list.forEach(d => {
      rows.push(`seq ${item.state_seq} D${item.day} ${phaseLabel(item.phase)} / ${d.actor_id ?? '-'}号 / ${d.source || 'unknown'} / ${d.action_type || '-'} -> ${d.target_id ?? (d.target_ids || []).join(',') || '无'}：${d.content || ''}${d.reason ? '；理由：' + d.reason : ''}`);
    });
  });
  return rows;
}
function renderAgentDecisions() { fill('agentDecisionList', agentDecisionLines()); }
function renderRecords(s) { fill('eventsList', (s.events || []).map(e => `D${e.day} ${e.phase}: ${e.message}`)); fill('speechesList', (s.speeches || []).map(x => `D${x.day} ${playerName(x.player_id)} [${x.speech_type}] ${x.content}`)); fill('votesList', (s.votes || []).map(x => `D${x.day} ${playerName(x.voter_id)} -> ${playerName(x.target_id)} (${x.weight}) [${x.vote_type}]`)); fill('nightsList', (s.night_summaries || []).map(x => `D${x.day} 死亡:${(x.deaths || []).join(',') || '无'}`)); fill('wolvesList', (s.wolf_chat_records || []).map(x => `D${x.day} ${playerName(x.player_id)} 建议刀 ${x.proposed_target_id ?? '无'}：${x.content}`)); renderAgentDecisions(); }
function updateButtons(s) { const publicSubmitted = GROUP_PHASES.has(s.phase) && hasMyPublicSubmission(s); const primaryLocked = !state.gameId || s.phase === 'game_over' || !canPlayerAct(s) || publicSubmitted; ['submitBtn','skipBtn'].forEach(id => $(id).dataset.locked = primaryLocked ? '1' : '0'); $('withdrawBtn').dataset.locked = !canActPrimary(s) || s.phase !== 'sheriff_speech' ? '1' : '0'; $('challengeBtn').dataset.locked = !canKnightChallenge(s) ? '1' : '0'; $('boomBtn').dataset.locked = !canSelfDestruct(s) ? '1' : '0'; $('autoRunBtn').dataset.locked = state.mode !== 'player' || !state.gameId || s.phase === 'game_over' ? '1' : '0'; $('autoWatchBtn').dataset.locked = state.mode !== 'spectator' || !state.gameId || s.phase === 'game_over' ? '1' : '0'; $('autoOneBtn').dataset.locked = state.mode !== 'player' || !state.gameId || s.phase === 'game_over' ? '1' : '0'; $('revealBtn').dataset.locked = isLivePlay(s) ? '1' : '0'; $('modeSpectator').dataset.locked = isLivePlay(s) ? '1' : '0'; setBusy(state.busy); }
function selectedTarget() { const v = $('targetSelect').value; return v === '' ? null : Number(v); }
function selectedMany() { return Array.from($('multiTargetSelect').selectedOptions).map(o => Number(o.value)); }
function rememberPublicSubmission(s, actionType) { const target = selectedTarget(); const targetIds = selectedMany(); state.publicDrafts[publicDraftKey(s)] = { actionType, target_id: target, target_ids: targetIds.length ? targetIds : (target === null ? [] : [target]) }; }
function makePayload(actionType) { const s = state.snapshot; const target = selectedTarget(); const payload = { viewer_id: state.mode === 'player' ? state.viewerId : null, actor_id: s.pending_actor_id, action_type: actionType, target_id: target, target_ids: selectedMany(), content: SPEECH_PHASES.has(s.phase) || s.phase === 'death_shot' || actionType === 'withdraw' ? $('speechInput').value : '', votes: {}, client_seq: s.state_seq, idempotency_key: `${Date.now()}-${Math.random()}` };
  if (s.phase === 'sheriff_election') { payload.actor_id = null; payload.target_ids = payload.target_ids.length ? payload.target_ids : (target === null ? [] : [target]); }
  if (s.phase === 'sheriff_vote' || s.phase === 'day_vote') { payload.actor_id = null; payload.votes = {}; if (target !== null) payload.votes[state.viewerId] = target; }
  if (actionType === 'challenge' || actionType === 'self_destruct') payload.actor_id = state.viewerId;
  return payload;
}
async function createGame() { setBusy(true); try { const n = Number($('playerCount').value); const seed = Number($('seed').value || 0); const names = Array.from({length:n}, (_, i) => `玩家${i + 1}`); const created = await api('/games', {method:'POST', body: JSON.stringify({player_count:n, seed, player_names:names, mode: state.mode === 'spectator' ? 'spectator' : 'play', human_player_id: state.mode === 'spectator' ? null : state.viewerId})}); state.gameId = created.game_id; state.viewerId = created.human_player_id ?? 0; state.autoLogs = []; state.lastDraftKey = ''; state.publicDrafts = {}; state.replayTimeline = []; state.replaySeq = null; state.replayMode = false; renderAutoLog(); const s = state.mode === 'spectator' ? await api(`/games/${state.gameId}/reveal`) : await api(`/games/${state.gameId}?viewer_id=${state.viewerId}`); renderSnapshot(s); await loadReplayTimeline(false); setStatus(state.mode === 'spectator' ? '观战对局已创建。' : `对局已创建，已进入玩家${state.viewerId}视角。`, 'ok'); } catch(e) { setStatus(e.message, 'error'); } finally { setBusy(false); } }
async function refresh(reveal=false) { if (!state.gameId) return; setBusy(true); try { if (isLivePlay() && reveal) { setMode('player'); setStatus('实时游玩固定真人视角，游戏结束后可进入复盘。', 'warn'); return; } const viewer = effectiveViewerId(); const path = reveal || state.mode === 'spectator' ? `/games/${state.gameId}/reveal` : `/games/${state.gameId}?viewer_id=${viewer}`; renderSnapshot(await api(path)); } catch(e) { setStatus(e.message, 'error'); } finally { setBusy(false); } }
async function step(actionType) { if (!state.gameId || !state.snapshot || state.busy) return; if (state.mode !== 'player') { setStatus('观战模式不能提交玩家动作。', 'warn'); return; } if (['challenge','self_destruct'].includes(actionType) && !confirm(actionType === 'challenge' ? '确认发动骑士决斗？' : '确认狼人自爆？')) return; setBusy(true); try { const before = state.snapshot; const result = await api(`/games/${state.gameId}/step`, {method:'POST', body: JSON.stringify(makePayload(actionType))}); if (result.accepted && GROUP_PHASES.has(before.phase) && ['submit','skip'].includes(actionType)) rememberPublicSubmission(before, actionType); renderSnapshot(result.snapshot); setStatus(result.accepted ? `已提交：${actionType}` : result.error, result.accepted ? 'ok' : 'error'); } catch(e) { setStatus(e.message, 'error'); } finally { setBusy(false); } }
function renderAutoLog() { const el = $('autoLog'); el.innerHTML = ''; (state.autoLogs.length ? state.autoLogs.slice().reverse() : ['暂无自动推进记录']).forEach(x => { const d = document.createElement('div'); d.className = 'auto-item'; d.textContent = x; el.appendChild(d); }); }
async function requestAuto(maxSteps, stopForHuman) { const viewer = state.mode === 'player' ? effectiveViewerId() : null; return api(`/games/${state.gameId}/auto-step`, {method:'POST', body: JSON.stringify({viewer_id: viewer, human_player_id: viewer, max_steps:maxSteps, stop_for_human:stopForHuman, fill_missing_public_actions:true})}); }
function applyAutoResult(result, prefix='') { const reason = STOP_LABELS[result.stop_reason] || result.stop_reason; const phases = (result.phases || []).map(phaseLabel).join(' -> ') || '未推进'; $('autoStatus').className = result.stop_reason === 'game_over' ? 'status warn' : 'status ok'; $('autoStatus').textContent = `${prefix}推进 ${result.steps} 步；${reason}`; state.autoLogs.push(`seq ${result.snapshot.state_seq}: ${phases}；${reason}`); state.autoLogs = state.autoLogs.slice(-12); renderAutoLog(); renderSnapshot(result.snapshot); loadReplayTimeline(false); refreshAgentStatus(); }
async function loadReplayTimeline(showStatus=true) {
  if (!state.gameId) return;
  try {
    const data = await api(`/games/${state.gameId}/replay`);
    state.replayTimeline = data.timeline || [];
    renderReplayTimeline();
    renderAgentDecisions();
    if (showStatus) $('replayStatus').textContent = `复盘时间线已加载：${state.replayTimeline.length} 个状态。`;
  } catch(e) {
    $('replayStatus').className = 'status error';
    $('replayStatus').textContent = e.message;
  }
}
function renderReplayTimeline() {
  const el = $('replayList');
  if (!el) return;
  el.innerHTML = '';
  if (!state.replayTimeline.length) { el.appendChild(rec('暂无复盘时间线')); return; }
  state.replayTimeline.slice().reverse().forEach(item => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `replay-item ${state.replaySeq === item.state_seq ? 'active' : ''}`;
    const action = item.action && item.action.action_type ? ` / ${item.action.action_type}` : '';
    const agent = item.agent_decision ? ' / AI摘要' : '';
    btn.textContent = `seq ${item.state_seq} / D${item.day} / ${phaseLabel(item.phase)}${action}${agent}`;
    btn.onclick = () => { state.replaySeq = item.state_seq; renderReplayTimeline(); loadReplaySnapshot(item.state_seq); };
    el.appendChild(btn);
  });
}
async function loadReplaySnapshot(seq=state.replaySeq) {
  if (!state.gameId) return;
  if (seq === null || seq === undefined) {
    if (!state.replayTimeline.length) await loadReplayTimeline(false);
    const last = state.replayTimeline[state.replayTimeline.length - 1];
    if (!last) { $('replayStatus').textContent = '暂无复盘时间线。'; return; }
    seq = last.state_seq;
  }
  const view = $('replayView').value;
  const viewer = Number($('replayViewer').value || state.viewerId || 0);
  const query = view === 'player' ? `viewer_id=${viewer}` : `view=${view}`;
  setBusy(true);
  try {
    state.liveMode = state.replayMode ? state.liveMode : state.mode;
    state.replayMode = true;
    state.replaySeq = seq;
    const snapshot = await api(`/games/${state.gameId}/replay/${seq}?${query}`);
    setMode('spectator');
    renderSnapshot(snapshot);
    renderReplayTimeline();
    $('replayStatus').className = 'status ok';
    $('replayStatus').textContent = `已加载复盘快照 seq ${seq} / ${view === 'player' ? `玩家${viewer}` : view}`;
  } catch(e) {
    $('replayStatus').className = 'status error';
    $('replayStatus').textContent = e.message;
  } finally { setBusy(false); }
}
async function returnLive() {
  if (!state.gameId) return;
  state.replayMode = false;
  setMode(state.liveMode || 'player');
  await refresh(false);
  $('replayStatus').className = 'status';
  $('replayStatus').textContent = '已回到实时对局。';
}
async function autoStep(maxSteps, stopForHuman) {
  if (!state.gameId || state.busy) return;
  const s = state.snapshot;
  if (state.mode === 'player' && !stopForHuman && maxSteps > 1) return;
  if (state.mode === 'player' && !stopForHuman && maxSteps === 1 && s && canPlayerAct(s) && !(canSubmitPublicAction(s) && hasMyPublicSubmission(s)) && !confirm('AI 将代你执行当前可操作动作，确认继续？')) return;
  if (state.mode === 'player' && stopForHuman && s && canSubmitPublicAction(s)) {
    if (!hasMyPublicSubmission(s)) { $('autoStatus').className = 'status warn'; $('autoStatus').textContent = '托管已停在你的公共选择：请先提交或弃权。'; return; }
    setBusy(true);
    try {
      applyAutoResult(await requestAuto(1, false), 'AI 补齐公共阶段；');
      if (state.snapshot && state.snapshot.phase !== 'game_over') applyAutoResult(await requestAuto(maxSteps, true));
    } catch(e) { $('autoStatus').className = 'status error'; $('autoStatus').textContent = e.message; refreshAgentStatus(); } finally { setBusy(false); }
    return;
  }
  setBusy(true);
  try { applyAutoResult(await requestAuto(maxSteps, stopForHuman)); } catch(e) { $('autoStatus').className = 'status error'; $('autoStatus').textContent = e.message; refreshAgentStatus(); } finally { setBusy(false); }
}
$('createBtn').onclick = createGame; $('refreshBtn').onclick = () => refresh(false); $('revealBtn').onclick = () => { if (isLivePlay()) { setStatus('实时游玩固定真人视角，游戏结束后可进入复盘。', 'warn'); return; } setMode('spectator'); refresh(true); }; $('loadReplayBtn').onclick = () => loadReplaySnapshot(); $('liveBtn').onclick = () => returnLive(); $('replayView').onchange = () => { $('replayViewer').disabled = $('replayView').value !== 'player'; }; $('replayViewer').disabled = true; $('submitBtn').onclick = () => step('submit'); $('skipBtn').onclick = () => step('skip'); $('withdrawBtn').onclick = () => step('withdraw'); $('challengeBtn').onclick = () => step('challenge'); $('boomBtn').onclick = () => step('self_destruct'); $('autoOneBtn').onclick = () => autoStep(1, false); $('autoRunBtn').onclick = () => autoStep(32, true); $('autoWatchBtn').onclick = () => autoStep(10, false);
$('viewer').onchange = () => { if (isLivePlay()) { $('viewer').value = String(effectiveViewerId()); setStatus('实时游玩固定真人视角，游戏结束后可进入复盘。', 'warn'); return; } state.viewerId = Number($('viewer').value); refresh(false); };
$('modePlayer').onclick = () => { setMode('player'); refresh(false); };
$('modeSpectator').onclick = () => { if (isLivePlay()) { setStatus('实时游玩固定真人视角，游戏结束后可进入复盘。', 'warn'); return; } setMode('spectator'); refresh(true); };
document.querySelectorAll('.tabs button').forEach(btn => btn.onclick = () => { document.querySelectorAll('.tabs button').forEach(b => b.classList.remove('active')); document.querySelectorAll('.tab-body').forEach(b => b.classList.remove('active')); btn.classList.add('active'); $(btn.dataset.tab).classList.add('active'); });
refreshAgentStatus(); renderAutoLog(); syncModeButtons(); setBusy(false);
</script>
</body>
</html>
"""
