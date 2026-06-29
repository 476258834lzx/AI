import { useEffect, useMemo, useState } from 'react';
import { api } from '../api/client';
import type { Mode, Player, ReplayItem, RuntimeStatus, Snapshot, Tab } from '../types/game';

export const GROUP_PHASES = new Set(['sheriff_election', 'sheriff_vote', 'day_vote']);
export const SPEECH_PHASES = new Set(['wolf_chat', 'sheriff_speech', 'day_speech', 'last_words', 'death_shot']);
export const PHASE_LABELS: Record<string, string> = {
  cupid_link: '丘比特连链', wild_child_idol: '野孩子选偶像', wolf_chat: '狼人夜聊', wolf_beauty: '狼美人魅惑', seer_check: '预言家查验', witch_heal: '女巫救人', witch_poison: '女巫毒人', guardian_protect: '守卫守护', flutist_charm: '吹笛人迷惑', hunter_choice: '猎人选枪', night_settle: '夜晚结算', death_shot: '死亡开枪', sheriff_election: '警长竞选', sheriff_speech: '警上发言', sheriff_vote: '警下投票', day_speech: '日常发言', day_vote: '日常投票', last_words: '遗言', badge_transfer: '警徽移交', game_over: '游戏结束'
};
const STOP_LABELS: Record<string, string> = { waiting_for_human_action: '停在你的个人行动', waiting_for_human_group_action: '停在你的公共行动', human_dead: '你的角色已死亡', game_over: '游戏结束', max_steps: '达到步数上限', llm_unavailable: 'LLM/vLLM 不可用', action_rejected: '自动动作被规则拒绝' };

export function phaseLabel(phase?: string) { return phase ? (PHASE_LABELS[phase] || phase) : '-'; }

function isDecisionList(value: unknown): Array<Record<string, unknown>> {
  if (!value) return [];
  const list = Array.isArray(value) ? value : [value];
  return list.filter((item): item is Record<string, unknown> => typeof item === 'object' && item !== null);
}

export function useGameController() {
  const [mode, setMode] = useState<Mode>('play');
  const [count, setCount] = useState(9);
  const [seed, setSeed] = useState(7);
  const [viewerId, setViewerId] = useState(0);
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [targetId, setTargetId] = useState<number | ''>('');
  const [multiTargetIds, setMultiTargetIds] = useState<number[]>([]);
  const [content, setContent] = useState('');
  const [status, setStatus] = useState('等待创建对局。');
  const [runtime, setRuntime] = useState('AI runtime / vLLM：检测中。');
  const [tab, setTab] = useState<Tab>('events');
  const [replay, setReplay] = useState<ReplayItem[]>([]);
  const [selectedSeq, setSelectedSeq] = useState<number | null>(null);
  const [replayView, setReplayView] = useState('public');
  const [replayViewer, setReplayViewer] = useState(0);
  const [autoLog, setAutoLog] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);

  const humanId = snapshot?.human_player_id ?? viewerId;
  const livePlay = snapshot?.mode === 'play' && snapshot.phase !== 'game_over';
  const effectiveViewer = livePlay ? humanId : viewerId;
  const me = snapshot?.players.find((player) => player.id === effectiveViewer);
  const publicStatus = snapshot?.public_action_status || null;
  const canSubmitPublic = Boolean(snapshot && GROUP_PHASES.has(snapshot.phase) && me?.alive && (!publicStatus || publicStatus.pending_actor_ids.includes(effectiveViewer)));
  const canAct = Boolean(snapshot && (snapshot.pending_actor_id === effectiveViewer || canSubmitPublic));
  const speechActive = Boolean(snapshot && SPEECH_PHASES.has(snapshot.phase));
  const targets = snapshot?.target_candidates || [];

  useEffect(() => { void refreshRuntime(); }, []);

  async function refreshRuntime() {
    try {
      const data = await api<RuntimeStatus>('/agent-runtime');
      const loop = data.product_loop || {};
      const llm = data.llm || {};
      setRuntime(`AI runtime / vLLM：${loop.agent_framework || data.framework || data.mode || 'heuristic'} / ${llm.model || loop.model || '无模型'} / ${loop.vllm_ready ? 'vLLM 就绪' : '等待连接'}`);
    } catch {
      setRuntime('AI runtime / vLLM：状态读取失败');
    }
  }

  async function createGame() {
    setBusy(true);
    try {
      const names = Array.from({ length: count }, (_, index) => `玩家${index + 1}`);
      const data = await api<Snapshot>('/games', { method: 'POST', body: JSON.stringify({ player_count: count, seed, player_names: names, mode: mode === 'spectator' ? 'spectator' : 'play', human_player_id: mode === 'play' ? viewerId : null }) });
      setSnapshot(data);
      setViewerId(data.viewer_id ?? data.human_player_id ?? 0);
      setReplay([]);
      setAutoLog([]);
      setStatus(mode === 'play' ? `游玩模式已创建，真人座位 ${data.human_player_id}。` : '观战模式已创建。');
      await loadReplay(data.game_id, false);
    } catch (error) { setStatus((error as Error).message); }
    finally { setBusy(false); }
  }

  async function refresh(reveal = false) {
    if (!snapshot) return;
    setBusy(true);
    try {
      if (livePlay && reveal) { setStatus('实时游玩固定真人视角，游戏结束后可复盘。'); return; }
      const path = reveal || mode === 'spectator' ? `/games/${snapshot.game_id}/reveal` : `/games/${snapshot.game_id}?viewer_id=${effectiveViewer}`;
      setSnapshot(await api<Snapshot>(path));
    } catch (error) { setStatus((error as Error).message); }
    finally { setBusy(false); }
  }

  function actionPayload(actionType: string, extra: Record<string, unknown> = {}) {
    const targetIds = multiTargetIds.length ? multiTargetIds : (targetId === '' ? [] : [targetId]);
    const body: Record<string, unknown> = {
      viewer_id: effectiveViewer,
      actor_id: snapshot?.pending_actor_id,
      action_type: actionType,
      target_id: targetId === '' ? null : targetId,
      target_ids: targetIds,
      content: speechActive || actionType === 'withdraw' ? content : '',
      votes: {},
      extra,
      client_seq: snapshot?.state_seq,
      idempotency_key: `${Date.now()}-${Math.random()}`
    };
    if (snapshot && GROUP_PHASES.has(snapshot.phase)) {
      body.actor_id = null;
      if (snapshot.phase === 'sheriff_election') body.target_ids = actionType === 'skip' ? [] : [effectiveViewer];
      if (snapshot.phase === 'sheriff_vote' || snapshot.phase === 'day_vote') body.votes = targetId === '' ? {} : { [effectiveViewer]: targetId };
    }
    if (actionType === 'challenge' || actionType === 'self_destruct') {
      body.actor_id = effectiveViewer;
    }
    return body;
  }

  async function submit(actionType = 'submit', extra: Record<string, unknown> = {}) {
    if (!snapshot || mode === 'spectator') return;
    setBusy(true);
    try {
      const result = await api<{ accepted: boolean; error?: string; snapshot: Snapshot }>(`/games/${snapshot.game_id}/step`, { method: 'POST', body: JSON.stringify(actionPayload(actionType, extra)) });
      setSnapshot(result.snapshot);
      setTargetId('');
      setMultiTargetIds([]);
      setContent('');
      setStatus(result.accepted ? '已提交当前行动。' : result.error || '动作被拒绝。');
      await loadReplay(snapshot.game_id, false);
    } catch (error) { setStatus((error as Error).message); }
    finally { setBusy(false); }
  }

  async function autoStep(maxSteps: number, stopForHuman: boolean) {
    if (!snapshot) return;
    setBusy(true);
    try {
      const result = await api<{ steps: number; stop_reason: string; snapshot: Snapshot }>(`/games/${snapshot.game_id}/auto-step`, { method: 'POST', body: JSON.stringify({ viewer_id: mode === 'play' ? effectiveViewer : null, human_player_id: effectiveViewer, max_steps: maxSteps, stop_for_human: stopForHuman, fill_missing_public_actions: true }) });
      setSnapshot(result.snapshot);
      const reason = STOP_LABELS[result.stop_reason] || result.stop_reason;
      setStatus(`自动推进 ${result.steps} 步：${reason}`);
      setAutoLog((items) => [`seq ${result.snapshot.state_seq} / ${phaseLabel(result.snapshot.phase)} / ${reason}`, ...items].slice(0, 8));
      await loadReplay(snapshot.game_id, false);
      await refreshRuntime();
    } catch (error) { setStatus((error as Error).message); }
    finally { setBusy(false); }
  }

  async function loadReplay(gameId = snapshot?.game_id, show = true) {
    if (!gameId) return;
    const data = await api<{ timeline: ReplayItem[] }>(`/games/${gameId}/replay`);
    setReplay(data.timeline || []);
    if (show) setStatus(`复盘时间线已加载：${(data.timeline || []).length} 个状态。`);
  }

  async function loadReplaySnapshot(seq = selectedSeq) {
    if (!snapshot || seq === null) return;
    const query = replayView === 'player' ? `viewer_id=${replayViewer}` : `view=${replayView}`;
    const data = await api<Snapshot>(`/games/${snapshot.game_id}/replay/${seq}?${query}`);
    setMode('spectator');
    setSnapshot(data);
    setStatus(`已加载复盘快照 seq ${seq}。`);
  }

  const records = useMemo(() => ({
    events: snapshot?.events.map((item) => `D${item.day} ${item.phase}: ${item.message}`) || [],
    speeches: snapshot?.speeches.map((item) => `D${item.day} ${item.player_id}号[${item.speech_type}] ${item.content}`) || [],
    votes: snapshot?.votes.map((item) => `D${item.day} ${item.voter_id}号 -> ${item.target_id}号 (${item.weight})`) || [],
    nights: snapshot?.night_summaries.map((item) => `D${item.day} 死亡：${item.deaths?.join('、') || '无'}`) || [],
    wolves: snapshot?.wolf_chat_records.map((item) => `D${item.day} ${item.player_id}号 建议刀 ${item.proposed_target_id ?? '无'}：${item.content}`) || [],
    agents: replay.flatMap((item) => isDecisionList(item.agent_decision).map((decision) => `seq ${item.state_seq} ${decision.actor_id ?? '-'}号 ${decision.source || 'unknown'} -> ${decision.target_id ?? '无'}：${decision.content || ''}`))
  }), [snapshot, replay]);

  const playerOptions: Player[] = snapshot?.players || Array.from({ length: count }, (_, id) => ({ id, name: `玩家${id + 1}`, alive: true, can_vote: true, is_sheriff: false }));

  return { mode, setMode, count, setCount, seed, setSeed, viewerId, setViewerId, snapshot, targetId, setTargetId, multiTargetIds, setMultiTargetIds, content, setContent, status, runtime, tab, setTab, replay, selectedSeq, setSelectedSeq, replayView, setReplayView, replayViewer, setReplayViewer, autoLog, busy, effectiveViewer, livePlay, canAct, speechActive, targets, publicStatus, playerOptions, records, createGame, refresh, submit, autoStep, loadReplay, loadReplaySnapshot };
}

export type GameController = ReturnType<typeof useGameController>;
