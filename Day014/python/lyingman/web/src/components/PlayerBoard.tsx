import type { Snapshot } from '../types/game';
import { SeatCard } from './SeatCard';

type Props = { snapshot: Snapshot | null; viewerId: number };

export function PlayerBoard({ snapshot, viewerId }: Props) {
  return (
    <div className="board">
      {(snapshot?.players || []).map((player) => <SeatCard key={player.id} player={player} current={player.id === snapshot?.pending_actor_id} viewer={player.id === viewerId} />)}
    </div>
  );
}
