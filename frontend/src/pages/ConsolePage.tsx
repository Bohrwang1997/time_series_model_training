import { useEffect, useRef } from "react";
import { AlertTriangle, Download, Play, Upload } from "lucide-react";

import { AccuracyPreviewChart } from "@/components/charts/AccuracyPreviewChart";
import { RangeField } from "@/components/forms/RangeField";
import { Badge } from "@/components/shared/Badge";
import { MetricCard } from "@/components/shared/MetricCard";
import { SectionCard } from "@/components/shared/SectionCard";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

export default function ConsolePage() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const {
    config,
    validation,
    latestResults,
    activeTaskId,
    updateConfig,
    updateNestedConfig,
    runValidation,
    savePreset,
    loadPreset,
    submitTraining,
  } = useWorkbenchStore();

  useEffect(() => {
    void runValidation();
  }, [config.modelName, runValidation]);

  const summary = latestResults.summary;

  return (
    <div className="space-y-6">
      <section className="rounded-[32px] border border-white/10 bg-white/[0.05] p-6 shadow-[0_30px_80px_rgba(0,0,0,0.25)]">
        <div className="grid gap-5 xl:grid-cols-[1.4fr_0.9fr]">
          <div>
            <p className="text-xs uppercase tracking-[0.28em] text-emerald-200/70">实验控制台</p>
            <h1 className="mt-3 text-3xl font-semibold text-white">为微调流程准备一套可复用、可验证的控制面板</h1>
            <p className="mt-4 max-w-3xl text-sm leading-7 text-slate-300">
              所有关键参数支持滑块与手动输入双模式控制，提交前进行字段级校验，并将模型模板、结构扩展、MoE 配置与结果查看统一到一个工作区。
            </p>
            <div className="mt-6 flex flex-wrap gap-3">
              <Badge tone={validation.valid ? "success" : "warning"}>
                {validation.valid ? "参数校验通过" : "存在待修正项"}
              </Badge>
              <Badge>{`活跃任务 ${activeTaskId || "未启动"}`}</Badge>
              <Badge>{`估算显存 ${validation.estimatedMemoryGb ?? 0} GB`}</Badge>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-4">
            <MetricCard
              label="最佳验证准确率"
              value={`${Number(summary.best_validation_accuracy ?? 0).toFixed(4)}`}
              description="来自最近一次可读取实验"
            />
            <MetricCard
              label="最终训练准确率"
              value={`${Number(summary.final_training_accuracy ?? 0).toFixed(4)}`}
              description="用于观察是否出现过拟合"
            />
            <MetricCard
              label="宏平均 F1"
              value={`${Number(summary.macro_avg_f1 ?? 0).toFixed(4)}`}
              description="衡量各类别整体均衡性"
            />
            <MetricCard
              label="配置模板"
              value={config.modelName}
              description="当前使用的基础模型模板"
            />
          </div>
        </div>
      </section>

      <div className="grid gap-6 2xl:grid-cols-[1.3fr_0.9fr]">
        <div className="space-y-6">
          <SectionCard
            eyebrow="LoRA 与优化"
            title="微调核心系数"
            description="支持学习率、权重衰减、LoRA r / α 和 dropout 的实时调整。"
          >
            <div className="grid gap-4 md:grid-cols-2">
              <RangeField
                label="学习率"
                value={config.learningRate}
                min={0.00001}
                max={0.01}
                step={0.00001}
                hint="参考区间 1e-5 ~ 1e-2"
                onChange={(value) => updateConfig({ learningRate: value })}
              />
              <RangeField
                label="权重衰减"
                value={config.weightDecay}
                min={0}
                max={0.1}
                step={0.0001}
                hint="参考区间 0 ~ 0.1"
                onChange={(value) => updateConfig({ weightDecay: value })}
              />
              <RangeField
                label="LoRA 秩 r"
                value={config.lora.r}
                min={1}
                max={64}
                step={1}
                hint="推荐 4 ~ 32"
                onChange={(value) => updateNestedConfig("lora", { r: value })}
              />
              <RangeField
                label="LoRA 缩放 α"
                value={config.lora.alpha}
                min={1}
                max={128}
                step={1}
                hint="推荐 8 ~ 64"
                onChange={(value) => updateNestedConfig("lora", { alpha: value })}
              />
              <RangeField
                label="主干 Dropout"
                value={config.dropout}
                min={0}
                max={0.5}
                step={0.01}
                hint="推荐 0.05 ~ 0.2"
                onChange={(value) => updateConfig({ dropout: value })}
              />
              <RangeField
                label="LoRA Dropout"
                value={config.lora.dropout}
                min={0}
                max={0.5}
                step={0.01}
                hint="推荐 0 ~ 0.2"
                onChange={(value) => updateNestedConfig("lora", { dropout: value })}
              />
            </div>
          </SectionCard>

          <SectionCard eyebrow="训练核心" title="全流程超参数" description="覆盖训练轮次、批大小、梯度累积、优化器与调度策略。">
            <div className="grid gap-4 md:grid-cols-2">
              <RangeField label="Epoch" value={config.epochs} min={1} max={200} step={1} hint="训练轮次" onChange={(value) => updateConfig({ epochs: value })} />
              <RangeField label="Batch Size" value={config.batchSize} min={1} max={256} step={1} hint="每步样本数" onChange={(value) => updateConfig({ batchSize: value })} />
              <RangeField
                label="梯度累积"
                value={config.gradientAccumulationSteps}
                min={1}
                max={64}
                step={1}
                hint="用于等效放大批大小"
                onChange={(value) => updateConfig({ gradientAccumulationSteps: value })}
              />
              <RangeField
                label="早停耐心"
                value={config.earlyStoppingPatience}
                min={1}
                max={30}
                step={1}
                hint="连续无提升 epoch 数"
                onChange={(value) => updateConfig({ earlyStoppingPatience: value })}
              />

              <label className="rounded-3xl border border-white/10 bg-slate-950/50 p-4">
                <span className="text-sm text-slate-200">优化器</span>
                <select
                  className="mt-3 w-full rounded-2xl border border-white/10 bg-slate-900 px-3 py-3 text-sm text-white"
                  value={config.optimizer}
                  onChange={(event) => updateConfig({ optimizer: event.target.value as typeof config.optimizer })}
                >
                  <option value="adamw">AdamW</option>
                  <option value="adam">Adam</option>
                  <option value="lion">Lion</option>
                  <option value="sgd">SGD</option>
                </select>
              </label>

              <label className="rounded-3xl border border-white/10 bg-slate-950/50 p-4">
                <span className="text-sm text-slate-200">学习率调度</span>
                <select
                  className="mt-3 w-full rounded-2xl border border-white/10 bg-slate-900 px-3 py-3 text-sm text-white"
                  value={config.scheduler}
                  onChange={(event) => updateConfig({ scheduler: event.target.value as typeof config.scheduler })}
                >
                  <option value="cosine">余弦退火</option>
                  <option value="linear">线性衰减</option>
                  <option value="none">固定不变</option>
                </select>
              </label>
            </div>
          </SectionCard>
        </div>

        <div className="space-y-6">
          <SectionCard eyebrow="实时校验" title="合法性与兼容性反馈" description="提交训练前自动执行字段级校验并估算资源风险。">
            <div className="space-y-3">
              {validation.compatibilitySummary.map((item) => (
                <div key={item} className="rounded-2xl border border-white/10 bg-white/[0.03] px-4 py-3 text-sm text-slate-300">
                  {item}
                </div>
              ))}
              {validation.issues.map((issue) => (
                <div
                  key={`${issue.field}-${issue.message}`}
                  className="flex items-start gap-3 rounded-2xl border border-amber-300/15 bg-amber-300/5 px-4 py-3 text-sm text-amber-100"
                >
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <div>
                    <p className="font-medium">{issue.field}</p>
                    <p className="mt-1 text-amber-100/80">{issue.message}</p>
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-5 flex flex-wrap gap-3">
              <button
                type="button"
                className="inline-flex items-center gap-2 rounded-full bg-emerald-300 px-4 py-2 text-sm font-medium text-slate-950 transition hover:bg-emerald-200"
                onClick={() => void submitTraining()}
              >
                <Play className="h-4 w-4" />
                启动训练
              </button>
              <button
                type="button"
                className="inline-flex items-center gap-2 rounded-full border border-white/10 px-4 py-2 text-sm text-slate-200 transition hover:bg-white/5"
                onClick={() => void savePreset()}
              >
                <Download className="h-4 w-4" />
                保存方案
              </button>
              <button
                type="button"
                className="inline-flex items-center gap-2 rounded-full border border-white/10 px-4 py-2 text-sm text-slate-200 transition hover:bg-white/5"
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload className="h-4 w-4" />
                导入方案
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="application/json"
                className="hidden"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) {
                    void loadPreset(file);
                  }
                }}
              />
            </div>
          </SectionCard>

          <SectionCard eyebrow="结果概览" title="训练表现预览" description="最近一次实验的准确率曲线与核心指标。">
            <AccuracyPreviewChart />
          </SectionCard>
        </div>
      </div>
    </div>
  );
}
