import { DualMetricChart } from "@/components/charts/DualMetricChart";
import { Badge } from "@/components/shared/Badge";
import { MetricCard } from "@/components/shared/MetricCard";
import { PageFlowActions } from "@/components/shared/PageFlowActions";
import { SectionCard } from "@/components/shared/SectionCard";
import { StepHeader } from "@/components/shared/StepHeader";
import { LogPanel } from "@/components/visuals/LogPanel";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

export default function TrainingPage() {
  const trainingMonitor = useWorkbenchStore((state) => state.trainingMonitor);

  return (
    <div>
      <StepHeader />

      <section className="rounded-[32px] border border-white/10 bg-white/[0.05] p-6 shadow-[0_30px_80px_rgba(0,0,0,0.25)]">
        <p className="text-xs uppercase tracking-[0.28em] text-emerald-200/70">第四页 / 训练过程</p>
        <h1 className="mt-3 text-3xl font-semibold text-white">实时监控训练状态、损失变化和指标趋势</h1>
        <p className="mt-4 max-w-3xl text-sm leading-7 text-slate-300">
          该页面聚合训练进度、日志流和曲线变化，帮助快速判断模型是否收敛、是否过拟合以及当前训练阶段是否健康。
        </p>
      </section>

      <div className="mt-6 grid gap-4 lg:grid-cols-4">
        <MetricCard label="训练状态" value={trainingMonitor.status} description="实时反映当前任务阶段" />
        <MetricCard label="当前 Epoch" value={`${trainingMonitor.currentEpoch}/${trainingMonitor.totalEpochs}`} description="当前迭代轮次" />
        <MetricCard label="已用时" value={trainingMonitor.elapsed} description="训练累计耗时" />
        <MetricCard label="最佳 Epoch" value={`${trainingMonitor.bestEpoch}`} description="当前最优验证表现出现位置" />
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-[0.9fr_1.1fr]">
        <SectionCard eyebrow="训练日志" title="实时进度与日志流" description="便于追踪训练关键事件与状态变更。">
          <div className="mb-4 rounded-[22px] border border-white/10 bg-slate-950/50 p-4">
            <div className="flex items-center justify-between gap-3">
              <p className="text-sm font-medium text-white">任务进度</p>
              <Badge tone="success">{`${trainingMonitor.progress}%`}</Badge>
            </div>
            <div className="mt-4 h-3 overflow-hidden rounded-full bg-white/10">
              <div className="h-full rounded-full bg-gradient-to-r from-emerald-300 via-cyan-300 to-sky-400" style={{ width: `${trainingMonitor.progress}%` }} />
            </div>
          </div>
          <LogPanel logs={trainingMonitor.logs} />
        </SectionCard>

        <div className="space-y-6">
          <SectionCard eyebrow="损失趋势" title="训练 / 验证损失变化" description="判断是否存在震荡、过拟合或收敛停滞。">
            <DualMetricChart data={trainingMonitor.lossCurve} primaryLabel="训练损失" secondaryLabel="验证损失" />
          </SectionCard>
          <SectionCard eyebrow="评估趋势" title="训练 / 验证指标变化" description="动态观察准确率提升与泛化能力变化。">
            <DualMetricChart
              data={trainingMonitor.metricCurve}
              primaryLabel="训练准确率"
              secondaryLabel="验证准确率"
              primaryColor="#34d399"
              secondaryColor="#60a5fa"
            />
          </SectionCard>
        </div>
      </div>

      <PageFlowActions />
    </div>
  );
}
