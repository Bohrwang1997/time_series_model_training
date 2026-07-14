import { useEffect, type ReactNode } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { BarChart3, Database, GitBranch, PanelLeft, ScanSearch, SlidersHorizontal } from "lucide-react";

import { isTrainingNavigationLocked, normalizePath, workflowSteps } from "@/navigation/workflow";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

const navItems = workflowSteps.map((item) => ({
  ...item,
  icon:
    item.to === "/dataset"
      ? Database
      : item.to === "/models"
        ? GitBranch
        : item.to === "/tuning"
          ? SlidersHorizontal
          : item.to === "/training"
            ? ScanSearch
            : BarChart3,
}));

export function AppShell({ children }: { children: ReactNode }) {
  const location = useLocation();
  const navigate = useNavigate();
  const trainingStatus = useWorkbenchStore((state) => state.trainingMonitor.status);
  const currentPath = normalizePath(location.pathname);
  const navigationLocked = isTrainingNavigationLocked(trainingStatus);

  useEffect(() => {
    if (navigationLocked && currentPath !== "/training") {
      navigate("/training", { replace: true });
    }
  }, [currentPath, navigate, navigationLocked]);

  return (
    <div className="min-h-screen bg-[radial-gradient(circle_at_top,_rgba(81,201,183,0.18),_transparent_28%),linear-gradient(180deg,_#0c1118,_#091017_42%,_#060b12)] text-slate-100">
      <div className="mx-auto flex min-h-screen max-w-[1680px] gap-6 px-4 py-6 lg:px-6">
        <aside className="hidden w-72 shrink-0 rounded-[28px] border border-white/10 bg-white/5 p-6 shadow-[0_24px_80px_rgba(0,0,0,0.35)] backdrop-blur xl:block">
          <div className="mb-8 flex items-center gap-3">
            <div className="rounded-2xl border border-emerald-300/30 bg-emerald-300/10 p-3 text-emerald-200">
              <PanelLeft className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs uppercase tracking-[0.3em] text-emerald-200/70">Workbench</p>
              <h1 className="text-lg font-semibold text-white">训练实验工作台</h1>
            </div>
          </div>

          <nav className="space-y-2">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = currentPath === item.to;
              const disabled = navigationLocked && !active;
              return (
                <button
                  type="button"
                  key={item.to}
                  onClick={() => {
                    if (!disabled) {
                      navigate(item.to);
                    }
                  }}
                  disabled={disabled}
                  aria-label={`侧边导航-${item.label}`}
                  className={`flex items-center justify-between rounded-2xl px-4 py-3 transition ${
                    active
                      ? "bg-emerald-300/15 text-white shadow-[inset_0_0_0_1px_rgba(110,231,183,0.25)]"
                      : disabled
                        ? "cursor-not-allowed text-slate-500"
                        : "text-slate-300 hover:bg-white/5 hover:text-white"
                  }`}
                >
                  <span className="flex items-center gap-3">
                    <Icon className="h-4 w-4" />
                    <span className="text-sm">{item.label}</span>
                  </span>
                  <span className="text-[11px] uppercase tracking-[0.24em] text-slate-500">Go</span>
                </button>
              );
            })}
          </nav>

          <div className="mt-8 rounded-3xl border border-cyan-300/15 bg-cyan-300/5 p-5">
            <p className="text-xs uppercase tracking-[0.3em] text-cyan-200/70">设计理念</p>
            <p className="mt-3 text-sm leading-6 text-slate-300">
              五阶段实验流程围绕数据理解、模型结构、参数调优、训练监控与结果分析展开，保持统一的科研可视化体验。
            </p>
          </div>
        </aside>

        <main className="min-w-0 flex-1">{children}</main>
      </div>
    </div>
  );
}
