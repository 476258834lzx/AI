import { phaseLabel } from '../hooks/useGameController';
import type { GameController } from '../hooks/useGameController';

type Props = { controller: GameController };

export function ReplayTimeline({ controller }: Props) {
  return (
    <div className="replayPane">
      <div className="fieldGrid"><label>复盘视角<select value={controller.replayView} onChange={(event) => controller.setReplayView(event.target.value)}><option value="public">公共视角</option><option value="god">上帝视角</option><option value="player">玩家私有视角</option></select></label><label>玩家视角<select value={controller.replayViewer} onChange={(event) => controller.setReplayViewer(Number(event.target.value))}>{(controller.snapshot?.players || []).map((player) => <option key={player.id} value={player.id}>{player.id}号 {player.name}</option>)}</select></label></div>
      <button onClick={() => controller.loadReplaySnapshot()}>加载复盘快照</button>
      <div className="recordList">{controller.replay.map((item) => <button className={controller.selectedSeq === item.state_seq ? 'record selected' : 'record'} key={item.state_seq} onClick={() => controller.setSelectedSeq(item.state_seq)}>{`seq ${item.state_seq} / D${item.day} / ${phaseLabel(item.phase)}${item.agent_decision ? ' / AI摘要' : ''}`}</button>)}</div>
    </div>
  );
}
