export type WorkflowStep = {
  to: string;
  label: string;
};

export const workflowSteps: WorkflowStep[] = [
  { to: "/dataset", label: "数据介绍" },
  { to: "/models", label: "模型结构" },
  { to: "/tuning", label: "参数调优" },
  { to: "/training", label: "训练过程" },
  { to: "/results", label: "训练结果" },
];

const lockedStatusKeywords = ["已提交", "排队", "初始化", "训练中", "运行中", "保存中", "终止中"];

export function normalizePath(pathname: string): string {
  return pathname === "/" ? "/dataset" : pathname;
}

export function getCurrentStepIndex(pathname: string): number {
  const normalizedPath = normalizePath(pathname);
  return workflowSteps.findIndex((step) => step.to === normalizedPath);
}

export function getNextStep(pathname: string): WorkflowStep | null {
  const currentIndex = getCurrentStepIndex(pathname);
  if (currentIndex < 0 || currentIndex >= workflowSteps.length - 1) {
    return null;
  }
  return workflowSteps[currentIndex + 1];
}

export function isTrainingNavigationLocked(status: string): boolean {
  return lockedStatusKeywords.some((keyword) => status.includes(keyword));
}
