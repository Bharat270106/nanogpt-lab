export type ModelKind = "char" | "bpe";

export interface ModelInfo {
  vocab_size: number;
  block_size: number;
  n_layer: number;
  n_head: number;
  n_embd: number;
  param_count: number;
}

export interface HealthResponse {
  status: string;
  device: string;
  models: Record<ModelKind, ModelInfo | null>;
}

export interface TokenItem {
  id: number;
  text: string;
}

export interface TopKItem {
  id: number;
  text: string;
  prob: number;
}

export interface PromptEvent {
  tokens: TokenItem[];
  decoded_text?: string;
  attentions: number[][][][];
  effective_max_new_tokens: number;
  clamped: boolean;
}

export interface TokenEvent {
  step: number;
  token: TokenItem;
  decoded_text?: string;
  top_k: TopKItem[];
  attention_rows: number[][][];
}

export interface DoneEvent {
  total_tokens: number;
}

export interface GenerateRequest {
  model: ModelKind;
  prompt: string;
  max_new_tokens: number;
  temperature: number;
  top_k: number;
}

export interface TokenizedView {
  tokens: string[];
  ids: number[];
  count: number;
}

export interface TokenizeCompareResponse {
  char: TokenizedView;
  bpe: TokenizedView;
  compression_ratio: number;
}

export interface BenchmarkHistoryPoint {
  step: number;
  train_loss: number;
  val_loss: number;
  val_ppl: number;
  val_bpc: number;
}

export interface ModelBenchmark {
  tokenizer_type: ModelKind;
  vocab_size: number;
  block_size: number;
  n_layer: number;
  n_head: number;
  n_embd: number;
  param_count: number;
  total_tokens: number;
  train_tokens: number;
  val_tokens: number;
  compression_ratio: number;
  tokens_per_sec: number;
  final_val_loss: number;
  final_val_ppl: number;
  final_val_bpc: number;
  history: BenchmarkHistoryPoint[];
}

export interface BenchmarksResponse {
  corpus: {
    chars: number;
    lines: number;
    train_chars: number;
    val_chars: number;
  };
  models: Partial<Record<ModelKind, ModelBenchmark>>;
}
