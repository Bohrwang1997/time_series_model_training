import {
  defaultConfig,
  demoExtensions,
  demoResults,
  demoTemplates,
  demoValidation,
} from "@/data/demo";
import type {
  ExtensionItem,
  ModelTemplate,
  TaskResult,
  TrainingConfig,
  ValidationResponse,
} from "@/types";

const API_BASE = "/api";

async function requestJson<T>(path: string, init?: RequestInit, fallback?: T): Promise<T> {
  try {
    const response = await fetch(`${API_BASE}${path}`, init);
    if (!response.ok) {
      throw new Error(`Request failed: ${response.status}`);
    }
    return (await response.json()) as T;
  } catch {
    if (fallback !== undefined) {
      return fallback;
    }
    throw new Error("网络请求失败");
  }
}

export function fetchModels(): Promise<ModelTemplate[]> {
  return requestJson("/models", undefined, demoTemplates);
}

export function fetchModelTemplate(modelName: string): Promise<ModelTemplate> {
  const fallback = demoTemplates.find((item) => item.name === modelName) ?? demoTemplates[0];
  return requestJson(`/models/${modelName}/template`, undefined, fallback);
}

export function fetchAdvancedModules(): Promise<ExtensionItem[]> {
  return requestJson("/advanced-modules", undefined, demoExtensions);
}

export function validateTrainingConfig(
  payload: TrainingConfig,
): Promise<ValidationResponse> {
  return requestJson(
    "/config/validate",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    demoValidation,
  );
}

export async function exportTrainingConfig(payload: TrainingConfig): Promise<string> {
  const fallback = { filePath: "configs/saved_presets/demo.json" };
  const result = await requestJson<{ filePath: string }>(
    "/config/export",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    fallback,
  );
  return result.filePath;
}

export async function importTrainingConfig(file: File): Promise<TrainingConfig> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson(
    "/config/import",
    {
      method: "POST",
      body: formData,
    },
    defaultConfig,
  );
}

export function startTraining(payload: TrainingConfig): Promise<{ taskId: string; outputDir: string }> {
  return requestJson(
    "/train/start",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    {
      taskId: "demo-task",
      outputDir: "outputs/smoke_test",
    },
  );
}

export function fetchLatestResults(): Promise<TaskResult> {
  return requestJson("/results/latest", undefined, demoResults);
}
