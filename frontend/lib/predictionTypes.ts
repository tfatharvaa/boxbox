export type Race = {
  year: number;
  event_name: string;
};

export type ReplayRace = {
  year: number;
  round: number;
  event: string;
  event_id: string;
  max_lap: number;
  driver_count: number;
  default_lap: number | null;
  dataset_version: string;
};

export type ReplayDriver = {
  driver_id: string;
  driver_number: number | null;
  completed_lap: number;
  position: number | null;
  lap_time_s: number | null;
  sector1_time_s: number | null;
  sector2_time_s: number | null;
  sector3_time_s: number | null;
  compound: string | null;
  tyre_age: number | null;
  stint_number: number | null;
  pit_stops_to_lap: number | null;
  gap_to_leader_s: number | null;
  interval_to_ahead_s: number | null;
  laps_behind_leader: number | null;
  track_status: string | null;
};

export type ReplayEvent = {
  lap: number;
  kind: "race_control" | "track_status";
  message: string | null;
  status: string | null;
  flag: string | null;
  source: string | null;
  source_time_kind: string | null;
  source_timestamp: string | null;
  driver_number: number | null;
  source_type: string | null;
};

export type ReplaySnapshot = {
  year: number;
  round: number;
  event: string;
  event_id: string;
  lap: number;
  max_lap: number;
  dataset_version: string;
  temporal_dataset_version: string | null;
  drivers: ReplayDriver[];
  events: ReplayEvent[];
  event_data_available: boolean;
};

export type EnsembleSummaryRow = {
  lap: number;
  model: string;
  model_version: string | null;
  predicted_winner: string;
  win_probability: number;
  actual_winner: string | null;
  actual_rank: number | null;
};

export type DriverRow = {
  driver: string;
  driver_number: number;
  win_probability: number;
  position_x: number;
  gap_to_leader_seconds: number;
  compound_x: string;
  tyre_life_x: number;
  stint_x: number;
};

export type EnsembleResult = {
  summary: EnsembleSummaryRow[];
  latest_lap: number;
  final_winner: string;
  decision_reason: string;
  actual_winner: string | null;
  agreement_count: number;
  confidence_value: number;
  confidence_label: string;
  latest_top5: Record<string, DriverRow[]>;
};

export type SingleSummaryRow = {
  lap: number;
  model_version: string | null;
  predicted_winner: string;
  win_probability: number;
  actual_winner: string | null;
  actual_rank: number | null;
};

export type SingleLatest = {
  model: string;
  model_version: string | null;
  lap: number;
  predicted_winner: string;
  predicted_driver_number: number;
  predicted_win_probability: number;
  actual_winner: string | null;
  actual_rank: number | null;
  top5: DriverRow[];
};

export type SingleModelResult = {
  summary: SingleSummaryRow[];
  latest: SingleLatest;
};

export type MainTab = "overview" | "table" | "chart" | "drivers";
