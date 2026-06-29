import type { Player } from '../types/game';

type Props = { player: Player; current: boolean; viewer: boolean };

export function SeatCard({ player, current, viewer }: Props) {
  return (
    <div className={`seat ${!player.alive ? 'dead' : ''} ${current ? 'current' : ''} ${viewer ? 'viewer' : ''}`}>
      <div><strong>{player.id}号 {player.name}</strong>{player.is_sheriff && <span className="pill good">警长</span>}</div>
      <span>{player.alive ? '存活' : '死亡'} / {player.can_vote ? '有票' : '无票'}</span>
      <span>身份：{player.role || '未知'}</span>
      <span>阵营：{player.camp || '未知'}</span>
      {player.persona && <span>风格：{player.persona.name} / 风险{player.persona.risk} / 伪装{player.persona.bluff}</span>}
    </div>
  );
}
