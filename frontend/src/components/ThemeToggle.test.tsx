import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, beforeEach } from "vitest";
import { SettingsProvider } from "../lib/settings/SettingsProvider";
import { ThemeToggle } from "./ThemeToggle";

describe("ThemeToggle", () => {
  beforeEach(() => localStorage.clear());

  it("switches the page theme both ways, also where the browser has no page transitions", async () => {
    const user = userEvent.setup();
    render(<SettingsProvider><ThemeToggle /></SettingsProvider>);
    const before = document.documentElement.dataset.theme;
    const other = before === "dark" ? "light" : "dark";
    await user.click(screen.getByRole("button", { name: `Switch to ${other} theme` }));
    expect(document.documentElement.dataset.theme).toBe(other);
    await user.click(screen.getByRole("button", { name: `Switch to ${before} theme` }));
    expect(document.documentElement.dataset.theme).toBe(before);
  });
});
