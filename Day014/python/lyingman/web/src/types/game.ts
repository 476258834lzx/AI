export type Mode = 'play' | 'spectator';
export type Tab = 'events' | 'speeches' | 'votes' | 'nights' | 'wolves' | 'agents' | 'replay';

export type PlayerPersona = { key: string; name: string; speech_style: string; risk: string; bluff: string };

export type Player = {
  id: number;
  name: string;
  alive: boolean;
  can_vote: boolean;
  is_sheriff: boolean;
  role?: string | null;
  camp?: string | null;
  persona?: PlayerPersona;
};

export type Snapshot = {
  game_id: string;
  state_seq: number;
  phase: string;
  day: number;
  winner?: string | null;
  winner_reason?: string;
  pending_actor_id?: number | null;
  target_candidates: number[];
  players: Player[];
  events: Array<{ day: number; phase: string; message: string }>;
  speeches: Array<{ day: number; player_id: number; content: string; speech_type: string }>;
  votes: Array<{ day: number; voter_id: number; target_id: number; weight: number; vote_type: string }>;
  night_summaries: Array<{ day: number; deaths: number[] }>;
  wolf_chat_records: Array<{ day: number; player_id: number; content: string; proposed_target_id?: number | null }>;
  public_action_status?: { required_actor_ids: number[]; submitted_actor_ids: number[]; pending_actor_ids: number[] } | null;
  private_message?: string;
  mode?: Mode;
  human_player_id?: number | null;
  viewer_id?: number | null;
};

export type ReplayItem = {
  state_seq: number;
  day: number;
  phase: string;
  action?: { action_type?: string; target_id?: number | null } | null;
  agent_decision?: unknown;
};

export type RuntimeStatus = {
  runtime?: string;
  framework?: string;
  mode?: string;
  product_loop?: { agent_framework?: string; vllm_ready?: boolean; model?: string };
  llm?: { model?: string };
};
