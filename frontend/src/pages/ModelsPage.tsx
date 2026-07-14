import { CheckCircle2 } from "lucide-react";

import { Badge } from "@/components/shared/Badge";
import { PageFlowActions } from "@/components/shared/PageFlowActions";
import { SectionCard } from "@/components/shared/SectionCard";
import { StepHeader } from "@/components/shared/StepHeader";
import { TopologyDiagram } from "@/components/visuals/TopologyDiagram";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

export default function ModelsPage() {
  const { config, modelTemplates, extensions, updateNestedConfig, applyModelTemplate } = useWorkbenchStore();
  const filteredTemplates = modelTemplates.filter((item) => item.family === config.modelFamily);
  const activeTemplate = modelTemplates.find((item) => item.name === config.modelName) ?? filteredTemplates[0];
  const visibleExtensions = extensions.filter((item) => activeTemplate?.supported_extensions.includes(item.name));

  return (
    <div>
      <StepHeader />

      <section className="rounded-[32px] border border-white/10 bg-white/[0.05] p-6 shadow-[0_30px_80px_rgba(0,0,0,0.25)]">
        <p className="text-xs uppercase tracking-[0.28em] text-emerald-200/70">第二页 / 模型选择与结构</p>
        <h1 className="mt-3 text-3xl font-semibold text-white">通过交互式选型与结构拓扑快速理解模型能力边界</h1>
        <p className="mt-4 max-w-3xl text-sm leading-7 text-slate-300">
          页面将模型卡片、拓扑结构、关键参数与前沿扩展统一在一个视图内，便于对比不同架构的表达能力与工程代价。
        </p>
      </section>

      <div className="mt-6 grid gap-6 xl:grid-cols-[1.05fr_0.95fr]">
        <SectionCard eyebrow="模型选型" title="基础模型列表" description="按家族筛选模型，并自动联动参数模板与结构图。">
          <div className="mb-5 flex flex-wrap gap-3">
            <button
              type="button"
              className={`rounded-full px-4 py-2 text-sm transition ${
                config.modelFamily === "transformer" ? "bg-emerald-300 text-slate-950" : "border border-white/10 text-slate-200"
              }`}
              onClick={() => void applyModelTemplate("numeric-transformer-base")}
            >
              Transformer 系列
            </button>
            <button
              type="button"
              className={`rounded-full px-4 py-2 text-sm transition ${
                config.modelFamily === "bert" ? "bg-emerald-300 text-slate-950" : "border border-white/10 text-slate-200"
              }`}
              onClick={() => void applyModelTemplate("sequence-bert-lite")}
            >
              BERT 类系列
            </button>
          </div>

          <div className="grid gap-4">
            {filteredTemplates.map((template) => (
              <button
                type="button"
                key={template.name}
                className={`rounded-[28px] border p-5 text-left transition ${
                  config.modelName === template.name
                    ? "border-emerald-300/35 bg-emerald-300/10"
                    : "border-white/10 bg-white/[0.03] hover:bg-white/[0.05]"
                }`}
                onClick={() => void applyModelTemplate(template.name)}
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <p className="text-lg font-semibold text-white">{template.display_name}</p>
                    <p className="mt-2 text-sm text-slate-400">{template.description}</p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <Badge>{template.size_label}</Badge>
                    <Badge>{template.scenario}</Badge>
                  </div>
                </div>
              </button>
            ))}
          </div>
        </SectionCard>

        <SectionCard eyebrow="关键参数" title="所选模型摘要" description="直接对照当前模型的关键超参数与兼容扩展。">
          <div className="grid gap-4 sm:grid-cols-2">
            {(activeTemplate?.keyParameters ?? []).map((item) => (
              <div key={item.label} className="rounded-[24px] border border-white/10 bg-slate-950/50 p-4">
                <p className="text-xs uppercase tracking-[0.24em] text-slate-500">{item.label}</p>
                <p className="mt-3 text-2xl font-semibold text-white">{item.value}</p>
              </div>
            ))}
          </div>

          <div className="mt-5 flex flex-wrap gap-2">
            {activeTemplate?.supported_extensions.map((item) => (
              <Badge key={item} tone="success">
                {item}
              </Badge>
            ))}
          </div>
        </SectionCard>
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-[1.1fr_0.9fr]">
        <SectionCard eyebrow="结构拓扑" title="网络结构示意" description="通过流程化拓扑图展示模型主要计算路径与扩展插槽。">
          <TopologyDiagram nodes={activeTemplate?.topology ?? []} />
        </SectionCard>

        <SectionCard eyebrow="扩展模块" title="前沿结构与兼容性" description="启用扩展后会同步写入本地状态，用于后续调参与训练。">
          <div className="space-y-3">
            {visibleExtensions.map((item) => {
              const checked =
                item.name === "dynamic_ntk" || item.name === "yarn"
                  ? config.advancedModules.ropeVariant === item.name
                  : item.name === "swiglu"
                    ? config.advancedModules.gatedMlp
                    : item.name === "ssm_hybrid"
                      ? config.advancedModules.ssmHybrid
                      : config.moe.enabled;

              return (
                <div key={item.name} className="rounded-[24px] border border-white/10 bg-white/[0.03] p-4">
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <p className="text-sm font-medium text-white">{item.title}</p>
                      <p className="mt-2 text-sm leading-6 text-slate-400">{item.description}</p>
                    </div>
                    <button
                      type="button"
                      className={`rounded-full px-4 py-2 text-sm ${
                        checked ? "bg-emerald-300 text-slate-950" : "border border-white/10 text-slate-200"
                      }`}
                      onClick={() => {
                        if (item.name === "dynamic_ntk" || item.name === "yarn") {
                          updateNestedConfig("advancedModules", {
                            ropeVariant: config.advancedModules.ropeVariant === item.name ? "none" : item.name,
                          });
                          return;
                        }
                        if (item.name === "swiglu") {
                          updateNestedConfig("advancedModules", { gatedMlp: !config.advancedModules.gatedMlp });
                          return;
                        }
                        if (item.name === "ssm_hybrid") {
                          updateNestedConfig("advancedModules", { ssmHybrid: !config.advancedModules.ssmHybrid });
                          return;
                        }
                        updateNestedConfig("moe", { enabled: !config.moe.enabled });
                      }}
                    >
                      {checked ? "已启用" : "启用"}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-5 rounded-[24px] border border-emerald-300/15 bg-emerald-300/5 p-4 text-sm text-slate-300">
            <div className="flex items-center gap-3 text-emerald-100">
              <CheckCircle2 className="h-4 w-4" />
              模型结构页已联动所选模板、结构拓扑与扩展开关，可直接进入下一步参数调优。
            </div>
          </div>
        </SectionCard>
      </div>

      <PageFlowActions />
    </div>
  );
}
