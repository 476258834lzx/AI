import type { GameController } from '../hooks/useGameController';
import type { Tab } from '../types/game';
import { ReplayTimeline } from './ReplayTimeline';

type Props = { controller: GameController };
const TABS: Tab[] = ['events', 'speeches', 'votes', 'nights', 'wolves', 'agents', 'replay'];
const LABELS: Record<Tab, string> = { events: '事件', speeches: '发言', votes: '票型', nights: '夜晚', wolves: '狼聊', agents: 'AI决策', replay: '复盘' };

export function LogTabs({ controller }: Props) {
  const rows = controller.records[controller.tab as keyof typeof controller.records] || [];
  return (
    <section className="panel recordsPanel">
      <nav className="tabs">{TABS.map((name) => <button key={name} className={controller.tab === name ? 'active' : ''} onClick={() => controller.setTab(name)}>{LABELS[name]}</button>)}</nav>
      {controller.tab === 'replay' ? <ReplayTimeline controller={controller} /> : <div className="recordList">{rows.length ? rows.map((item) => <div className="record" key={item}>{item}</div>) : <div className="record">暂无记录</div>}</div>}
    </section>
  );
}
