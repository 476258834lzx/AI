import type { ReactNode } from 'react';
import { phaseLabel } from '../hooks/useGameController';
import type { Snapshot } from '../types/game';

type Props = { snapshot: Snapshot | null; children: ReactNode };

export function AppShell({ snapshot, children }: Props) {
  return (
    <div className="appShell">
      <header className="topbar">
        <h1>Lyingman Werewolf</h1>
        <div>{snapshot ? `game ${snapshot.game_id} / ${phaseLabel(snapshot.phase)} / seq ${snapshot.state_seq}` : '未创建对局'}</div>
      </header>
      <main className="workspace">{children}</main>
    </div>
  );
}
