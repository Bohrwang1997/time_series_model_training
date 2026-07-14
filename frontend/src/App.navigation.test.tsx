import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import App from "@/App";
import {
  defaultConfig,
  demoDatasetOverview,
  demoResults,
  demoTrainingMonitor,
  demoValidation,
} from "@/data/demo";
import { useWorkbenchStore } from "@/store/useWorkbenchStore";

function resetWorkbenchState() {
  useWorkbenchStore.setState((state) => ({
    ...state,
    config: defaultConfig,
    datasetOverview: demoDatasetOverview,
    trainingMonitor: {
      ...demoTrainingMonitor,
      status: "已完成",
      progress: 100,
      currentEpoch: 20,
    },
    validation: demoValidation,
    latestResults: demoResults,
    activeTaskId: "",
    loading: false,
  }));
}

describe("导航流程", () => {
  beforeEach(() => {
    resetWorkbenchState();
  });

  afterEach(() => {
    cleanup();
    window.history.pushState({}, "", "/");
  });

  it("支持通过下一步按钮完成五页递进导航", async () => {
    const user = userEvent.setup();
    window.history.pushState({}, "", "/dataset");

    render(<App />);

    await screen.findByText("第一页 / 数据介绍");

    await user.click(screen.getByRole("button", { name: "下一步" }));
    await screen.findByText("第二页 / 模型选择与结构");

    await user.click(screen.getByRole("button", { name: "下一步" }));
    await screen.findByText("第三页 / 参数调优");

    await user.click(screen.getByRole("button", { name: "下一步" }));
    await screen.findByText("第四页 / 训练过程");

    await user.click(screen.getByRole("button", { name: "下一步" }));
    await screen.findByText("第五页 / 训练结果");

    const finalNextButton = screen.getByRole("button", { name: "下一步" }) as HTMLButtonElement;
    expect(finalNextButton.disabled).toBe(true);
    expect(finalNextButton.textContent).toContain("已是最后一步");
  });

  it("在第三页启动训练后直接跳到第四页，并在训练中锁定跨页面跳转", async () => {
    const user = userEvent.setup();
    window.history.pushState({}, "", "/tuning");

    render(<App />);

    await screen.findByText("第三页 / 参数调优");
    await user.click(screen.getByRole("button", { name: "启动训练" }));

    await screen.findByText("第四页 / 训练过程");
    await waitFor(() => {
      expect(window.location.pathname).toBe("/training");
    });

    const nextButton = screen.getByRole("button", { name: "下一步" }) as HTMLButtonElement;
    const headerResultsButton = screen.getByRole("button", { name: "步骤导航-训练结果" }) as HTMLButtonElement;
    const sidebarDatasetButton = screen.getByRole("button", { name: "侧边导航-数据介绍" }) as HTMLButtonElement;

    expect(nextButton.disabled).toBe(true);
    expect(headerResultsButton.disabled).toBe(true);
    expect(sidebarDatasetButton.disabled).toBe(true);

    await user.click(headerResultsButton);
    await user.click(sidebarDatasetButton);

    expect(window.location.pathname).toBe("/training");
    expect(screen.getByText(/已锁定跨页面跳转/)).toBeTruthy();
  });
});
