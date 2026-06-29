import { Bot } from 'lucide-react';

type Props = { runtime: string };

export function RuntimeStatus({ runtime }: Props) {
  return <div className="status ok"><Bot size={16} />{runtime}</div>;
}
