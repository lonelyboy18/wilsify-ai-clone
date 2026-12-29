/** A server that was restarted doesn't know the job any more and answers "waiting" for ever. */
import { expect, it } from "vitest";
import { installFakeFetch } from "../../test/fakeNetwork";
import { followSheet } from "./sheetJob";

const json = (body: unknown) => new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } });

it("says the job is lost after a restart, but waits for a job that hasn't started yet", async () => {
  const answers = ["waiting", "processing", "waiting"];
  let asked = 0;
  installFakeFetch({ "/api/sheet/progress/j": () => json({ status: answers[Math.min(asked++, 2)], stage: "notes", percent: 5 }) });
  await expect(followSheet("j", () => {}, AbortSignal.timeout(6000))).rejects.toThrow("The server was restarted");
  expect(asked).toBe(3);
}, 10_000);
