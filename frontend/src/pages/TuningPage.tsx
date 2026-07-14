import { Download, Play, Upload } from "lucide-react";
import { useRef } from "react";
import { useNavigate } from "react-router-dom";

import { RangeField } from "@/components/forms/RangeField";
import { Badge } from "@/components/shared/Badge";
import { PageFlowActions } from "@/components/shared/PageFlowActions";
import { SectionCard } from "@/components/shared/SectionCard";
import { StepHeader } from "@/components/shared/StepHeader";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

export default function TuningPage() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const navigate = useNavigate();
  const {
    config,
    validation,
    updateConfig,
    updateNestedConfig,
    savePreset,
    loadPreset,
    submitTraining,
  } = useWorkbenchStore();

  const handleStartTraining = async () => {
    const started = await submitTraining();
    if (started) {
      navigate("/training");
    }
  };

  return (
    <div>
      <StepHeader />

      <section className="rounded-[32px] border border-white/10 bg-white/[0.05] p-6 shadow-[0_30px_80px_rgba(0,0,0,0.25)]">
        <p className="text-xs uppercase tracking-[0.28em] text-emerald-200/70">第三页 / 参数调优</p>
        <h1 className="mt-3 text-3xl font-semibold text-white">把训练策略拆成可交互、可解释的参数面板</h1>
        <p className="mt-4 max-w-3xl text-sm leading-7 text-slate-300">
          所有核心参数支持手动输入与滑块调整，页面同时提供推荐区间、合法性校验、显存估算、导入导出和训练触发能力。
        </p>
      </section>

      <div className="mt-6 grid gap-6 xl:grid-cols-[1.15fr_0.85fr]">
        <div className="space-y-6">
          <SectionCard eyebrow="核心参数" title="训练基础超参数" description="控制学习率、正则化、训练轮次和批大小。">
            <div className="grid gap-4 md:grid-cols-2">
              <RangeField label="学习率" value={config.learningRate} min={0.00001} max={0.01} step={0.00001} hint="推荐 1e-5 ~ 1e-2" onChange={(value) => updateConfig({ learningRate: value })} />
              <RangeField label="权重衰减" value={config.weightDecay} min={0} max={0.1} step={0.0001} hint="推荐 0 ~ 0.1" onChange={(value) => updateConfig({ weightDecay: value })} />
              <RangeField label="Dropout" value={config.dropout} min={0} max={0.5} step={0.01} hint="主干正则化系数" onChange={(value) => updateConfig({ dropout: value })} />
              <RangeField label="Epoch" value={config.epochs} min={1} max={200} step={1} hint="训练轮次" onChange={(value) => updateConfig({ epochs: value })} />
              <RangeField label="Batch Size" value={config.batchSize} min={1} max={256} step={1} hint="单步批大小" onChange={(value) => updateConfig({ batchSize: value })} />
              <RangeField
                label="梯度累积"
                value={config.gradientAccumulationSteps}
                min={1}
                max={64}
                step={1}
                hint="等效扩展总 batch"
                onChange={(value) => updateConfig({ gradientAccumulationSteps: value })}
              />
            </div>
          </SectionCard>

          <SectionCard eyebrow="高级参数" title="LoRA / MoE / 结构策略" description="用于控制低秩适配、专家路由和训练稳定性。">
            <div className="grid gap-4 md:grid-cols-2">
              <RangeField label="LoRA r" value={config.lora.r} min={1} max={64} step={1} hint="低秩适配维度" onChange={(value) => updateNestedConfig("lora", { r: value })} />
              <RangeField label="LoRA α" value={config.lora.alpha} min={1} max={128} step={1} hint="缩放因子" onChange={(value) => updateNestedConfig("lora", { alpha: value })} />
              <RangeField label="LoRA Dropout" value={config.lora.dropout} min={0} max={0.5} step={0.01} hint="LoRA 正则化" onChange={(value) => updateNestedConfig("lora", { dropout: value })} />
              <RangeField label="MoE 专家数" value={config.moe.numExperts} min={1} max={16} step={1} hint="专家模块数量" onChange={(value) => updateNestedConfig("moe", { numExperts: value })} />
              <RangeField label="Top-K 路由" value={config.moe.topK} min={1} max={4} step={1} hint="每 token 激活专家数" onChange={(value) => updateNestedConfig("moe", { topK: value })} />
              <RangeField
                label="早停耐心"
                value={config.earlyStoppingPatience}
                min={1}
                max={30}
                step={1}
                hint="连续无提升 epoch 数"
                onChange={(value) => updateConfig({ earlyStoppingPatience: value })}
              />
            </div>
          </SectionCard>
        </div>

        <div className="space-y-6">
          <SectionCard eyebrow="合法性校验" title="提交前自动检查" description="所有参数修改实时同步到本地状态，并在提交前进行合法性验证。">
            <div className="space-y-3">
              <div className="rounded-[24px] border border-white/10 bg-slate-950/50 p-4">
                <p className="text-xs uppercase tracking-[0.24em] text-slate-500">校验状态</p>
                <div className="mt-3 flex flex-wrap gap-2">
                  <Badge tone={validation.valid ? "success" : "warning"}>
                    {validation.valid ? "当前配置可提交" : "存在错误或告警"}
                  </Badge>
                  <Badge>{`显存估算 ${validation.estimatedMemoryGb ?? 0} GB`}</Badge>
                </div>
              </div>

              {validation.compatibilitySummary.map((item) => (
                <div key={item} className="rounded-[22px] border border-white/10 bg-white/[0.03] px-4 py-3 text-sm text-slate-300">
                  {item}
                </div>
              ))}

              {validation.issues.map((issue) => (
                <div key={`${issue.field}-${issue.message}`} className="rounded-[22px] border border-amber-300/15 bg-amber-300/5 px-4 py-3 text-sm text-amber-100">
                  <span className="font-medium">{issue.field}</span>
                  <p className="mt-1 text-amber-100/80">{issue.message}</p>
                </div>
              ))}
            </div>

            <div className="mt-5 flex flex-wrap gap-3">
              <button type="button" className="inline-flex items-center gap-2 rounded-full bg-emerald-300 px-4 py-2 text-sm font-medium text-slate-950" onClick={() => void handleStartTraining()}>
                <Play className="h-4 w-4" />
                启动训练
              </button>
              <button type="button" className="inline-flex items-center gap-2 rounded-full border border-white/10 px-4 py-2 text-sm text-slate-200" onClick={() => void savePreset()}>
                <Download className="h-4 w-4" />
                保存方案
              </button>
              <button type="button" className="inline-flex items-center gap-2 rounded-full border border-white/10 px-4 py-2 text-sm text-slate-200" onClick={() => fileInputRef.current?.click()}>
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

          <SectionCard eyebrow="策略提示" title="调优建议" description="根据当前数值序列任务特点给出简洁建议。">
            <div className="space-y-3 text-sm leading-6 text-slate-300">
              <div className="rounded-[22px] border border-white/10 bg-white/[0.03] p-4">若验证准确率提升缓慢，可先降低学习率并增加训练轮次。</div>
              <div className="rounded-[22px] border border-white/10 bg-white/[0.03] p-4">启用 MoE 时建议优先减小 batch size，避免显存峰值过高。</div>
              <div className="rounded-[22px] border border-white/10 bg-white/[0.03] p-4">BERT 类模型更适合关注 CLS 池化与门控前馈的稳定性组合。</div>
            </div>
          </SectionCard>
        </div>
      </div>

      <PageFlowActions />
    </div>
  );
}
