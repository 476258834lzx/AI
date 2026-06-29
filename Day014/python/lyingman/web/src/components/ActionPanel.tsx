import { Flag, ShieldQuestion, Swords, Zap } from 'lucide-react';
import type { GameController } from '../hooks/useGameController';
import { GROUP_PHASES } from '../hooks/useGameController';
import { PlayerBoard } from './PlayerBoard';

type Props = { controller: GameController };

export function ActionPanel({ controller }: Props) {
  const publicStatus = controller.publicStatus;
  return (
    <section className="panel tablePanel">
      <div className="panelTitle"><Swords size={18} /><strong>行动桌面</strong><span className={controller.canAct ? 'pill good' : 'pill'}>{controller.canAct ? '可操作' : '等待中'}</span></div>
      {controller.snapshot?.winner && <div className="winner">胜利方：{controller.snapshot.winner}。{controller.snapshot.winner_reason}</div>}
      <pre className="privateBox">{controller.snapshot?.private_message || '创建对局后显示当前视角的私有信息。'}</pre>
      <div className="actionBox">
        <div className="fieldGrid">
          <label>目标<select value={controller.targetId} onChange={(event) => controller.setTargetId(event.target.value === '' ? '' : Number(event.target.value))}><option value="">不选择</option>{controller.targets.map((id) => <option key={id} value={id}>{id}号</option>)}</select></label>
          <label>多目标<select multiple size={5} value={controller.multiTargetIds.map(String)} onChange={(event) => controller.setMultiTargetIds(Array.from(event.currentTarget.selectedOptions).map((option) => Number(option.value)))}>{controller.targets.map((id) => <option key={id} value={id}>{id}号</option>)}</select></label>
        </div>
        <label>发言<textarea disabled={!controller.speechActive} value={controller.content} onChange={(event) => controller.setContent(event.target.value)} placeholder={controller.speechActive ? '输入本轮发言' : '当前不是发言阶段'} /></label>
        {publicStatus && <div className="status warn">公共阶段状态：已提交 {publicStatus.submitted_actor_ids.join('、') || '无'}；待提交 {publicStatus.pending_actor_ids.join('、') || '无'}。公共投票/报名只提交你的选择。</div>}
        <div className="buttonGrid"><button className="primary" disabled={!controller.canAct || controller.busy || controller.mode === 'spectator'} onClick={() => controller.submit('submit')}>{controller.snapshot && GROUP_PHASES.has(controller.snapshot.phase) ? '提交我的公共选择' : '提交当前行动'}</button><button disabled={!controller.canAct || controller.busy || controller.mode === 'spectator'} onClick={() => controller.submit('skip')}>跳过/弃权</button></div>
        <div className="buttonGrid"><button disabled={!controller.canAct || controller.busy || controller.mode === 'spectator' || controller.snapshot?.phase !== 'sheriff_speech'} onClick={() => controller.submit('withdraw')}><Flag size={16} />警上退水</button><button disabled={!controller.canAct || controller.busy || controller.mode === 'spectator'} onClick={() => controller.submit('challenge')}><ShieldQuestion size={16} />骑士决斗</button></div>
        <div className="buttonGrid"><button className="danger" disabled={!controller.canAct || controller.busy || controller.mode === 'spectator'} onClick={() => controller.submit('self_destruct')}><Zap size={16} />狼人自爆</button><button disabled={!controller.canAct || controller.busy || controller.mode === 'spectator' || controller.snapshot?.phase !== 'badge_transfer'} onClick={() => controller.submit('submit', { tear_badge: true })}>撕毁警徽</button></div>
      </div>
      <PlayerBoard snapshot={controller.snapshot} viewerId={controller.effectiveViewer} />
    </section>
  );
}
