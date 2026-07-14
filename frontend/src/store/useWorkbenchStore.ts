import { create } from "zustand";

import {
  defaultConfig,
  demoDatasetOverview,
  demoResults,
  demoTrainingMonitor,
  demoValidation,
} from "@/data/demo";
import {
  exportTrainingConfig,
  fetchAdvancedModules,
  fetchLatestResults,
  fetchModelTemplate,
  fetchModels,
  importTrainingConfig,
  startTraining,
  validateTrainingConfig,
} from "@/services/api";
import type {
  DatasetOverview,
  ExtensionItem,
  ModelTemplate,
  TaskResult,
  TrainingMonitor,
  TrainingConfig,
  ValidationResponse,
} from "@/types";

type StoreState = {
  config: TrainingConfig;
  datasetOverview: DatasetOverview;
  trainingMonitor: TrainingMonitor;
  modelTemplates: ModelTemplate[];
  extensions: ExtensionItem[];
  validation: ValidationResponse;
  latestResults: TaskResult;
  activeTaskId: string;
  loading: boolean;
  setConfig: (config: TrainingConfig) => void;
  updateConfig: (partial: Partial<TrainingConfig>) => void;
  updateNestedConfig: (key: "lora" | "moe" | "advancedModules", partial: Record<string, unknown>) => void;
  initialize: () => Promise<void>;
  applyModelTemplate: (modelName: string) => Promise<void>;
  runValidation: () => Promise<void>;
  savePreset: () => Promise<string>;
  loadPreset: (file: File) => Promise<void>;
  submitTraining: () => Promise<boolean>;
  refreshResults: () => Promise<void>;
};

export const useWorkbenchStore = create<StoreState>((set, get) => ({
  config: defaultConfig,
  datasetOverview: demoDatasetOverview,
  trainingMonitor: demoTrainingMonitor,
  modelTemplates: [],
  extensions: [],
  validation: demoValidation,
  latestResults: demoResults,
  activeTaskId: "",
  loading: false,
  setConfig: (config) => set({ config }),
  updateConfig: (partial) => {
    set((state) => ({
      config: { ...state.config, ...partial },
    }));
    void get().runValidation();
  },
  updateNestedConfig: (key, partial) => {
    set((state) => ({
      config: {
        ...state.config,
        [key]: {
          ...state.config[key],
          ...partial,
        },
      },
    }));
    void get().runValidation();
  },
  initialize: async () => {
    set({ loading: true });
    const [modelTemplates, extensions, latestResults] = await Promise.all([
      fetchModels(),
      fetchAdvancedModules(),
      fetchLatestResults(),
    ]);
    set({
      modelTemplates,
      extensions,
      latestResults,
      loading: false,
    });
  },
  applyModelTemplate: async (modelName) => {
    const template = await fetchModelTemplate(modelName);
    set((state) => ({
      config: {
        ...state.config,
        ...template.defaults,
        modelName: template.name,
        modelFamily: template.family,
      },
    }));
    await get().runValidation();
  },
  runValidation: async () => {
    const validation = await validateTrainingConfig(get().config);
    set({ validation });
  },
  savePreset: async () => exportTrainingConfig(get().config),
  loadPreset: async (file) => {
    const config = await importTrainingConfig(file);
    set({ config });
    await get().runValidation();
  },
  submitTraining: async () => {
    const validation = await validateTrainingConfig(get().config);
    set({ validation });
    if (!validation.valid) {
      return false;
    }
    const response = await startTraining(get().config);
    set({ activeTaskId: response.taskId });
    set((state) => ({
      trainingMonitor: {
        ...state.trainingMonitor,
        status: "已提交",
        progress: 5,
      },
    }));
    await get().refreshResults();
    return true;
  },
  refreshResults: async () => {
    const latestResults = await fetchLatestResults();
    set({ latestResults });
  },
}));
