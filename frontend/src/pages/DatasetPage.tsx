import { DistributionBarChart } from "@/components/charts/DistributionBarChart";
import { DualMetricChart } from "@/components/charts/DualMetricChart";
import { Badge } from "@/components/shared/Badge";
import { MetricCard } from "@/components/shared/MetricCard";
import { PageFlowActions } from "@/components/shared/PageFlowActions";
import { SectionCard } from "@/components/shared/SectionCard";
import { StepHeader } from "@/components/shared/StepHeader";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

export default function DatasetPage() {
  const datasetOverview = useWorkbenchStore((state) => state.datasetOverview);

  return (
    <div>
      <StepHeader />

      <section className="rounded-[32px] border border-white/10 bg-white/[0.05] p-6 shadow-[0_30px_80px_rgba(0,0,0,0.25)]">
        <p className="text-xs uppercase tracking-[0.28em] text-emerald-200/70">第一页 / 数据介绍</p>
        <h1 className="mt-3 text-3xl font-semibold text-white">先理解数据，再决定模型与训练策略</h1>
        <p className="mt-4 max-w-3xl text-sm leading-7 text-slate-300">
          该页面集中展示样本规模、类别分布、序列波动、标准化口径和数据质量检查，帮助用户在训练前建立对数据形态的直观理解。
        </p>
      </section>

      <div className="mt-6 grid gap-4 lg:grid-cols-4">
        {datasetOverview.metrics.map((metric) => (
          <MetricCard key={metric.label} label={metric.label} value={metric.value} description={metric.description} />
        ))}
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-[1.1fr_0.9fr]">
        <SectionCard eyebrow="核心统计" title="类别分布与样本概览" description="通过类别均衡性与数据拆分情况快速判断训练方案。">
          <DistributionBarChart data={datasetOverview.classDistribution} />
        </SectionCard>

        <SectionCard eyebrow="数据质量" title="完整性检查与预处理约束" description="训练前的关键风险点统一在这里呈现。">
          <div className="space-y-4">
            {datasetOverview.qualityChecks.map((item) => (
              <div key={item.label} className="rounded-[22px] border border-white/10 bg-slate-950/50 p-4">
                <div className="flex items-center justify-between gap-3">
                  <p className="text-sm font-medium text-white">{item.label}</p>
                  <Badge tone={item.status === "通过" ? "success" : "warning"}>{item.status}</Badge>
                </div>
                <p className="mt-2 text-sm leading-6 text-slate-400">{item.detail}</p>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-2">
        <SectionCard eyebrow="EDA 可视化" title="典型序列趋势" description="对比均值曲线与代表性波动，观察不同位置的强响应区段。">
          <DualMetricChart
            data={datasetOverview.sequenceTrend}
            primaryLabel="均值趋势"
            secondaryLabel="代表样本"
          />
        </SectionCard>
        <SectionCard eyebrow="EDA 可视化" title="方差与波动带" description="通过不同类别的离散度差异辅助判断训练难点。">
          <DualMetricChart
            data={datasetOverview.varianceBands}
            primaryLabel="方差下界"
            secondaryLabel="方差上界"
            primaryColor="#7dd3fc"
            secondaryColor="#f59e0b"
          />
        </SectionCard>
      </div>

      <SectionCard eyebrow="数据分析摘要" title="异常点与训练建议" description="将 EDA 结论转化为后续模型和参数选择建议。">
        <div className="grid gap-4 md:grid-cols-3">
          {datasetOverview.anomalySummary.map((item) => (
            <div key={item} className="rounded-[24px] border border-white/10 bg-slate-950/40 p-4 text-sm leading-6 text-slate-300">
              {item}
            </div>
          ))}
        </div>
      </SectionCard>

      <PageFlowActions />
    </div>
  );
}
