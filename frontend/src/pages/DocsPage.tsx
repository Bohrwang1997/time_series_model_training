import { SectionCard } from "@/components/shared/SectionCard";

const sections = [
  {
    title: "数据集说明模块",
    points: [
      "说明四类训练数据的来源、目录结构、格式要求与每个样本的序列长度约束。",
      "给出从原始 .txt 文件整理到训练目录或 zip 包的 step-by-step 操作步骤。",
      "强调仅使用训练集统计量进行标准化，避免验证集信息泄漏。",
    ],
  },
  {
    title: "模型与系统架构模块",
    points: [
      "解释基础模型、BERT 类适配模型、前沿插件和 MoE 的职责边界。",
      "展示前端工作台、FastAPI 编排层、训练核心与结果产物目录之间的交互关系。",
      "补充系统架构图、模块调用链和实验配置流转过程。",
    ],
  },
  {
    title: "全流程操作指南",
    points: [
      "覆盖 Python 与前端环境准备、依赖安装、开发启动与训练启动命令。",
      "说明参数配置、方案导入导出、结果查看、模型部署与常见报错排查。",
      "以零基础用户可执行为目标组织文档顺序。",
    ],
  },
];

export default function DocsPage() {
  return (
    <div className="grid gap-6 xl:grid-cols-[0.8fr_1.2fr]">
      <SectionCard
        eyebrow="README 导航"
        title="把复杂的训练体系整理成清晰、可执行的文档"
        description="该页面展示 README 的核心章节和建议阅读顺序，帮助新用户快速理解系统能力。"
      >
        <div className="space-y-3">
          {sections.map((section, index) => (
            <div key={section.title} className="rounded-[24px] border border-white/10 bg-white/[0.03] p-4">
              <p className="text-xs uppercase tracking-[0.3em] text-emerald-200/70">{`Part 0${index + 1}`}</p>
              <h3 className="mt-2 text-lg font-semibold text-white">{section.title}</h3>
            </div>
          ))}
        </div>
      </SectionCard>

      <div className="space-y-6">
        {sections.map((section) => (
          <SectionCard key={section.title} eyebrow="章节说明" title={section.title}>
            <div className="space-y-3">
              {section.points.map((point) => (
                <div key={point} className="rounded-[22px] border border-white/10 bg-slate-950/40 px-4 py-3 text-sm leading-6 text-slate-300">
                  {point}
                </div>
              ))}
            </div>
          </SectionCard>
        ))}
      </div>
    </div>
  );
}
