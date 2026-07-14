import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { RangeField } from "@/components/forms/RangeField";

describe("RangeField", () => {
  it("supports slider and numeric input updates", async () => {
    const user = userEvent.setup();
    const handleChange = vi.fn();

    render(
      <RangeField
        label="学习率"
        value={0.001}
        min={0}
        max={0.01}
        step={0.001}
        hint="测试提示"
        onChange={handleChange}
      />,
    );

    const numberInput = screen.getAllByDisplayValue("0.001")[0];
    await user.clear(numberInput);
    await user.type(numberInput, "0.002");
    expect(handleChange).toHaveBeenCalled();

    const slider = screen.getByLabelText("学习率");
    await user.click(slider);
    expect(slider).toBeTruthy();
  });
});
