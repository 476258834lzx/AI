import { Eye, Play, RefreshCw, Shield } from 'lucide-react';
import { phaseLabel } from '../hooks/useGameController';
import type { GameController } from '../hooks/useGameController';
import { RuntimeStatus } from './RuntimeStatus';

type Props = { controller: GameController };

export function ControlPanel({ controller }: Props) {
  return (
    <section className="panel controlPanel">
      <div className="panelTitle"><Shield size={18} /><strong>控制台</strong></div>
      <div className="segmented"><button className={controller.mode === 'play' ? 'active' : ''} onClick={() => controller.setMode('play')}>游玩模式</button><button className={controller.mode === 'spectator' ? 'active' : ''} onClick={() => controller.setMode('spectator')}>观战模式</button></div>
      <div className="fieldGrid"><label>人数<select value={controller.count} onChange={(event) => controller.setCount(Number(event.target.value))}>{Array.from({ length: 11 }, (_, index) => index + 5).map((count) => <option key={count} value={count}>{count} 人</option>)}</select></label><label>随机种子<input type="number" value={controller.seed} onChange={(event) => controller.setSeed(Number(event.target.value))} /></label></div>
      <label>我的视角<select value={controller.effectiveViewer} disabled={controller.livePlay} onChange={(event) => { controller.setViewerId(Number(event.target.value)); controller.setReplayViewer(Number(event.target.value)); }}>{controller.playerOptions.map((player) => <option key={player.id} value={player.id}>{player.id}号 {player.name}</option>)}</select></label>
      <button className="primary" disabled={controller.busy} onClick={controller.createGame}><Play size={16} />开始新局</button>
      <div className="buttonGrid"><button onClick={() => controller.refresh(false)}><RefreshCw size={16} />同步状态</button><button disabled={controller.livePlay} onClick={() => controller.refresh(true)}><Eye size={16} />揭示身份/复盘视角</button></div>
      <RuntimeStatus runtime={controller.runtime} />
      <div className="phaseBox"><div><span>当前阶段</span><strong>{phaseLabel(controller.snapshot?.phase)}</strong></div><div><span>行动者</span><strong>{controller.snapshot?.pending_actor_id ?? '公共'}</strong></div></div>
      <div className="buttonStack"><button onClick={() => controller.autoStep(1, false)} disabled={!controller.snapshot || controller.busy}>AI 执行下一步</button><button onClick={() => controller.autoStep(80, true)} disabled={!controller.snapshot || controller.busy}>托管到我可操作</button><button onClick={() => controller.autoStep(10, false)} disabled={!controller.snapshot || controller.busy}>观战推进 10 步</button></div>
      <div className="status">{controller.status}</div>
      <div className="miniLog">{controller.autoLog.length ? controller.autoLog.map((item) => <span key={item}>{item}</span>) : <span>暂无自动推进记录</span>}</div>
    </section>
  );
}
