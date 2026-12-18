export type PhaseMetrics = {
  accuracy: number;
  precision: number;
  recall: number;
  per_phase_precision: number[];
  per_phase_recall: number[];
};

export type VideoResult = {
  labels: number[];
  preds: Record<string, number[]>;
  tool_prob?: number[][];
  tool_true?: number[][];
};

export type Report = {
  meta: {
    dataset: string;
    synthetic: boolean;
    n_finetune_videos: number;
    n_eval_videos: number;
    folds: number;
    epochs: number;
    lstm_epochs: number;
    img_size: number;
    pretrained: boolean;
  };
  phases: string[];
  tools: string[];
  models: {
    endonet: { label: string; metrics: Record<string, PhaseMetrics>; tool_ap: Record<string, number> | null };
    resnet_lstm: { label: string; metrics: Record<string, PhaseMetrics> };
  };
  videos: Record<string, VideoResult>;
};
