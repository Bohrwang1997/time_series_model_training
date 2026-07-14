export type OptimizerName = "adamw" | "adam" | "lion" | "sgd";
export type SchedulerName = "linear" | "cosine" | "none";
export type ModelFamily = "transformer" | "bert";
export type RopeVariant = "none" | "dynamic_ntk" | "yarn";

export interface LoraConfig {
  enabled: boolean;
  r: number;
  alpha: number;
  dropout: number;
  targetModules: string[];
}

export interface MoeConfig {
  enabled: boolean;
  numExperts: number;
  topK: number;
  capacityFactor: number;
  routerType: "topk" | "switch" | "shared";
  loadBalanceLossWeight: number;
  sharedExpert: boolean;
}

export interface AdvancedModuleConfig {
  ropeVariant: RopeVariant;
  gatedMlp: boolean;
  linearAttention: boolean;
  ssmHybrid: boolean;
  sparseAttention: boolean;
}

export interface TrainingConfig {
  experimentName: string;
  datasetPath: string;
  modelFamily: ModelFamily;
  modelName: string;
  learningRate: number;
  weightDecay: number;
  dropout: number;
  epochs: number;
  batchSize: number;
  gradientAccumulationSteps: number;
  optimizer: OptimizerName;
  scheduler: SchedulerName;
  earlyStoppingPatience: number;
  randomSeed: number;
  patchSize: number;
  hiddenDim: number;
  numHeads: number;
  depth: number;
  ffnMultiplier: number;
  numWorkers: number;
  lora: LoraConfig;
  moe: MoeConfig;
  advancedModules: AdvancedModuleConfig;
}

export interface ValidationIssue {
  field: string;
  severity: "error" | "warning";
  message: string;
}

export interface ValidationResponse {
  valid: boolean;
  issues: ValidationIssue[];
  estimatedMemoryGb?: number;
  compatibilitySummary: string[];
}

export interface ModelTemplate {
  name: string;
  family: ModelFamily;
  display_name: string;
  size_label: string;
  scenario: string;
  description: string;
  defaults: Partial<TrainingConfig>;
  supported_extensions: string[];
  ranges?: Record<string, [number, number]>;
  keyParameters?: Array<{ label: string; value: string }>;
  topology?: Array<{ id: string; label: string; detail: string }>;
}

export interface ExtensionItem {
  name: string;
  type: string;
  title: string;
  years: string;
  description: string;
  compatibleFamilies: ModelFamily[];
}

export interface TaskResult {
  taskId: string;
  outputDir: string;
  summary: Record<string, unknown>;
  classificationReport: Record<string, unknown>;
  assets: Record<string, string>;
}

export interface DatasetMetric {
  label: string;
  value: string;
  description: string;
}

export interface EdaChartPoint {
  name: string;
  value: number;
  secondary?: number;
}

export interface DatasetOverview {
  metrics: DatasetMetric[];
  classDistribution: EdaChartPoint[];
  sequenceTrend: EdaChartPoint[];
  varianceBands: EdaChartPoint[];
  anomalySummary: string[];
  qualityChecks: Array<{ label: string; status: "通过" | "警告"; detail: string }>;
}

export interface TrainingLogItem {
  time: string;
  stage: string;
  message: string;
}

export interface TrainingMonitor {
  status: string;
  progress: number;
  currentEpoch: number;
  totalEpochs: number;
  elapsed: string;
  bestEpoch: number;
  logs: TrainingLogItem[];
  lossCurve: EdaChartPoint[];
  metricCurve: EdaChartPoint[];
}
