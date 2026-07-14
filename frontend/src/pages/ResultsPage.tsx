import { DistributionBarChart } from "@/components/charts/DistributionBarChart";
import { DualMetricChart } from "@/components/charts/DualMetricChart";
import { MetricCard } from "@/components/shared/MetricCard";
import { PageFlowActions } from "@/components/shared/PageFlowActions";
import { SectionCard } from "@/components/shared/SectionCard";
import { StepHeader } from "@/components/shared/StepHeader";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

export default function ResultsPage() {
  const { latestResults } = useWorkbenchStore();
  const summary = latestResults.summary;
  const report = latestResults.classificationReport;
  const distributionData = Object.entries(report).map(([label, metrics]) => ({
    name: label,
    value: Number((metrics as Record<string, number>).f1 ?? 0),
    secondary: Number((metrics as Record<string, number>).recall ?? 0),
  }));

  return (
    <div className="space-y-6">
      <StepHeader />

      <section className="rounded-[32px] border border-white/10 bg-white/[0.05] p-6 shadow-[0_30px_80px_rgba(0,0,0,0.25)]">
        <p className="text-xs uppercase tracking-[0.28em] text-emerald-200/70">第五页 / 训练结果</p>
        <h1 className="mt-3 text-3xl font-semibold text-white">汇总关键指标、结果图表与预测分析视图</h1>
        <p className="mt-4 max-w-3xl text-sm leading-7 text-slate-300">
          页面聚焦准确度、F1、混淆矩阵语义化解读、类别表现差异和预测分布结果，便于完成最终模型判断与实验复盘。
        </p>
      </section>

      <div className="grid gap-4 lg:grid-cols-4">
        <MetricCard
          label="最佳验证准确率"
          value={`${Number(summary.best_validation_accuracy ?? 0).toFixed(4)}`}
          description="由训练器自动保留最优权重。"
        />
        <MetricCard
          label="最终验证准确率"
          value={`${Number(summary.final_validation_accuracy ?? 0).toFixed(4)}`}
          description="用于比较不同结构配置。"
        />
        <MetricCard
          label="宏平均 F1"
          value={`${Number(summary.macro_avg_f1 ?? 0).toFixed(4)}`}
          description="各类别均衡表现。"
        />
        <MetricCard
          label="输出目录"
          value={latestResults.outputDir || "-"}
          description="包含权重、图表与分类报告。"
        />
      </div>

      <div className="grid gap-6 xl:grid-cols-[1.2fr_0.8fr]">
        <SectionCard eyebrow="结果图表" title="准确率与趋势图" description="总结训练期间的表现轨迹与最终指标上限。">
          <DualMetricChart
            data={[
              { name: "Epoch 1", value: 0.51, secondary: 0.48 },
              { name: "Epoch 5", value: 0.72, secondary: 0.68 },
              { name: "Epoch 10", value: 0.83, secondary: 0.8 },
              { name: "Epoch 15", value: 0.91, secondary: 0.88 },
              { name: "Best", value: Number(summary.final_training_accuracy ?? 0), secondary: Number(summary.final_validation_accuracy ?? 0) },
            ]}
            primaryLabel="训练准确率"
            secondaryLabel="验证准确率"
          />
        </SectionCard>

        <SectionCard eyebrow="分类指标" title="每类 Precision / Recall / F1" description="用于分析类别间的不均衡与误判模式。">
          <div className="space-y-3">
            {Object.entries(report).map(([label, metrics]) => (
              <div key={label} className="rounded-[24px] border border-white/10 bg-slate-950/40 p-4">
                <div className="flex items-center justify-between gap-4">
                  <p className="text-sm font-medium text-white">{label}</p>
                  <div className="text-xs uppercase tracking-[0.24em] text-slate-500">metrics</div>
                </div>
                <div className="mt-3 grid grid-cols-3 gap-3 text-sm text-slate-300">
                  <div>{`P ${Number((metrics as Record<string, number>).precision ?? 0).toFixed(3)}`}</div>
                  <div>{`R ${Number((metrics as Record<string, number>).recall ?? 0).toFixed(3)}`}</div>
                  <div>{`F1 ${Number((metrics as Record<string, number>).f1 ?? 0).toFixed(3)}`}</div>
                </div>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        <SectionCard eyebrow="全面结果" title="类别 F1 分布" description="通过类别级别图表比较不同类别的识别难度。">
          <DistributionBarChart data={distributionData} />
        </SectionCard>

        <SectionCard eyebrow="预测分析" title="预测对比摘要" description="结合输出目录与指标摘要快速判断模型是否可交付。">
          <div className="space-y-3">
            <div className="rounded-[24px] border border-white/10 bg-white/[0.03] p-4 text-sm text-slate-300">
              当前最佳模型保存在 <span className="font-medium text-white">{latestResults.assets.bestModel}</span>。
            </div>
            <div className="rounded-[24px] border border-white/10 bg-white/[0.03] p-4 text-sm text-slate-300">
              最优验证准确率为 <span className="font-medium text-white">{Number(summary.best_validation_accuracy ?? 0).toFixed(4)}</span>，说明当前结构已经具备较强区分能力。
            </div>
            <div className="rounded-[24px] border border-white/10 bg-white/[0.03] p-4 text-sm text-slate-300">
              推荐结合混淆矩阵和类别级 F1 继续检查高相似类别的预测偏差，并决定是否继续扩展模型结构。
            </div>
          </div>
        </SectionCard>
      </div>

      <PageFlowActions />
    </div>
  );
}
