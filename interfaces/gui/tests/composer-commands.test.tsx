// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { AssistantRuntimeProvider, ThreadPrimitive } from "@assistant-ui/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Incoming, Outgoing } from "@rade/protocol/internal";
import type { SessionSocketOptions } from "../src/session";
import { Composer } from "../src/chat/Composer";
import { useSessionRuntime } from "../src/chat/useSessionRuntime";

const sent: Outgoing[] = [];
let connection: SessionSocketOptions;
const onTurnEnd = vi.fn();
const onSessionAvailable = vi.fn();
const noop = () => {};
const session = { session_id: "commands", items: [] };
const providers = [{ id: "test", model: "test/model" }];

vi.mock("../src/session", () => ({
  SessionSocket: class {
    constructor(options: SessionSocketOptions) { connection = options; }
    send(message: Outgoing) { sent.push(message); }
    async sendSceneTask(message: Outgoing) { sent.push(message); }
    close() {}
  },
}));

function TestComposer() {
  const runtime = useSessionRuntime({
    session, selected: true, contextWindow: null, backgroundActive: false,
    providers, provider: "test", onProviderChange: noop, onBusyChange: noop,
    onContextWindowChange: noop, onSessionAvailable, onTurnEnd,
  });
  return <AssistantRuntimeProvider runtime={runtime.assistantRuntime}><ThreadPrimitive.Root className="thread">
    <Composer runtime={runtime} />
  </ThreadPrimitive.Root></AssistantRuntimeProvider>;
}

describe("Scene composer", () => {
  let container: HTMLDivElement;
  let root: Root;
  const snapshot: Incoming = {
    type: "runtime_state", phase: "idle", turn_id: null, provider: "test",
    context_window: null, cache_usage: null,
    jobs: [], plan: null,
  };

  beforeEach(async () => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    vi.stubGlobal("fetch", vi.fn(async (path: string) => ({
      ok: true,
      json: async () => path === "/api/input-scenes"
        ? ["scene1_0_2_2.json", "scene2_0_2_2.json"]
        : { text: '{"P":[[0.5]],"v":[1]}', truncated: false },
    })));
    sent.length = 0;
    onTurnEnd.mockClear();
    onSessionAvailable.mockClear();
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
    await act(async () => root.render(<TestComposer />));
    await receive(snapshot);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  });

  async function receive(message: Incoming) {
    await act(async () => connection.onMessage(message));
  }

  async function select(filename: string) {
    const input = container.querySelector<HTMLSelectElement>('[aria-label="选择 input 场景"]')!;
    input.value = filename;
    await act(async () => input.dispatchEvent(new Event("change", { bubbles: true })));
  }

  const refresh = () => container.querySelector<HTMLButtonElement>('[aria-label="重新加载运行环境"]')!;
  const run = () => container.querySelector<HTMLButtonElement>(".json-run")!;

  it.each([
    { status: "failed", label: "失败", error: "invalid response" },
    { status: "timed_out", label: "超时", error: "Experience extraction exceeded 60 seconds" },
  ] as const)("restores experience $status separately from a delivered result", async ({ status, label, error }) => {
    await receive({ ...snapshot, scene_task: {
      task_id: "task", filename: "scene1_0_2_2.json", mode: "rethink", status: "completed",
      elapsed_seconds: 12, solving_elapsed_seconds: 10, output_path: "output/rethink/scene1_0_2_2.json",
      expected_value: 17, experiment_id: "best", baseline_experiment_id: "base", baseline_expected_value: 10,
      experience: { status, memory_ids: ["measured-observation"], elapsed_seconds: 2, error },
    } });
    expect(container.textContent).toContain("output/rethink/scene1_0_2_2.json");
    expect(container.textContent).toContain(`经验提取：${label}`);
    expect(container.textContent).toContain(error);
    expect(container.textContent).toContain("求解 10.0 秒");
  });

  it.each([true, false])("restores a timed out task with exported result: %s", async (exported) => {
    await receive({ ...snapshot, scene_task: {
      task_id: "task", filename: "scene1_0_2_2.json", mode: "rethink", status: "timed_out",
      elapsed_seconds: 5, error: { type: "TimeoutError", message: "Scene budget expired", details: {} },
      ...(exported ? {
        output_path: "output/rethink/scene1_0_2_2.json", expected_value: 8, experiment_id: "candidate",
        baseline_experiment_id: "baseline", baseline_expected_value: 7.5,
      } : {}),
    } });
    expect(container.textContent?.includes("output/rethink/scene1_0_2_2.json")).toBe(exported);
    expect(container.textContent?.includes("期望值 8.0000000")).toBe(exported);
  });

  it("previews a listed scene and keeps the selection during runtime refresh", async () => {
    await select("scene1_0_2_2.json");
    expect(container.querySelector('input[type="file"]')).toBeNull();
    expect(container.querySelector("pre")?.textContent).toBe('{"P":[[0.5]],"v":[1]}');
    await act(async () => refresh().click());
    expect(sent).toEqual([{ type: "runtime_refresh" }]);
    expect(run().disabled).toBe(true);
    await receive({ type: "runtime_refreshed", provider: "test", model: "test/model" });
    await receive(snapshot);
    await act(async () => run().click());
    expect(sent.at(-1)).toEqual({
      type: "scene_task_start", turn_id: "turn-1",
      scene_input: "scene1_0_2_2.json", mode: "rethink",
    });
  });

  it("requires a selection and only submits it while idle", async () => {
    expect(run().disabled).toBe(true);
    await receive({ ...snapshot, phase: "running", turn_id: "active" });
    await select("scene2_0_2_2.json");
    expect(run().disabled).toBe(true);
    await act(async () => run().click());
    expect(sent).toEqual([]);
    await receive(snapshot);
    const mode = container.querySelector<HTMLSelectElement>('[aria-label="反思模式"]')!;
    mode.value = "norethink";
    await act(async () => mode.dispatchEvent(new Event("change", { bubbles: true })));
    await act(async () => run().click());
    expect(sent).toEqual([{
      type: "scene_task_start", turn_id: "turn-1",
      scene_input: "scene2_0_2_2.json", mode: "norethink",
    }]);
  });
});
