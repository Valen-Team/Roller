// Run from a scratch directory with @earendil-works/pi-coding-agent@1.6.1 installed.
// Pi, not this script, serializes the session and reopens the reference branch.
import assert from "node:assert/strict";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { AssistantMessageEventStream } from "@earendil-works/pi-ai";
import {
  createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager,
} from "@earendil-works/pi-coding-agent";

const version = JSON.parse(readFileSync(new URL(
  "./node_modules/@earendil-works/pi-coding-agent/package.json", import.meta.url,
))).version;
assert.equal(version, "1.6.1");

const root = resolve(process.argv[2] ?? "pi-import-check");
const cwd = join(root, "pi-demo");
const agentDir = join(root, "agent");
const sessionsDir = join(root, "sessions");
mkdirSync(cwd, { recursive: true });
writeFileSync(join(cwd, "note.txt"), "Pi read this file.\n");
const sessionManager = SessionManager.create(cwd, sessionsDir);
const settingsManager = SettingsManager.inMemory({
  compaction: { enabled: false }, retry: { enabled: false, provider: { maxRetries: 0 } },
  enableInstallTelemetry: false, enableAnalytics: false,
});
const resourceLoader = new DefaultResourceLoader({
  cwd, agentDir, settingsManager, noExtensions: true, noSkills: true,
  noPromptTemplates: true, noThemes: true, noContextFiles: true,
});
await resourceLoader.reload();

const modelRuntime = await ModelRuntime.create({
  authPath: join(agentDir, "auth.json"), modelsPath: null,
  modelsStorePath: join(agentDir, "models-store.json"), allowModelNetwork: false,
  refreshOnCreate: false,
});
const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
modelRuntime.registerProvider("pi-fixture", {
  api: "openai-completions", baseUrl: "http://127.0.0.1:1",
  // Only a placeholder for Pi's provider abstraction. The stub does no I/O.
  apiKey: "local-fixture",
  models: [{
    id: "fixture", name: "fixture", reasoning: false, input: ["text"],
    cost, contextWindow: 4096, maxTokens: 256,
  }],
});
const model = modelRuntime.getModel("pi-fixture", "fixture");

function stub(model, context) {
  const last = context.messages.at(-1);
  let content, stopReason = "stop";
  if (last.role === "toolResult") {
    assert.equal(last.toolCallId, "call_fixture_read");
    assert.ok(last.content.some(({ text }) => text?.includes("Pi read this file.")));
    content = [{ type: "text", text: "kept reply" }];
  } else if (last.content === "kept prompt" || last.content[0]?.text === "kept prompt") {
    content = [
      { type: "text", text: "reading note.txt" },
      { type: "toolCall", id: "call_fixture_read", name: "read", arguments: { path: "note.txt" } },
    ];
    stopReason = "toolUse";
  } else {
    const prompt = typeof last.content === "string" ? last.content : last.content[0].text;
    content = [{ type: "text", text: prompt === "root prompt" ? "root reply" : "sibling reply" }];
  }
  const stream = new AssistantMessageEventStream();
  stream.push({
    type: "done", reason: stopReason, message: {
      role: "assistant", content, stopReason, timestamp: Date.now(),
      api: model.api, provider: model.provider, model: model.id,
      usage: { input: 3, output: 2, cacheRead: 0, cacheWrite: 0, totalTokens: 5, cost: { ...cost, total: 0 } },
    },
  });
  return stream;
}

const { session } = await createAgentSession({
  cwd, agentDir, modelRuntime, model, settingsManager, resourceLoader, sessionManager,
  thinkingLevel: "off", tools: ["read"],
});
try {
  session.agent.streamFunction = stub;
  await session.prompt("root prompt");
  const fork = sessionManager.getLeafId();
  await session.prompt("kept prompt");
  const kept = sessionManager.getLeafId();
  await session.navigateTree(fork);
  await session.prompt("sibling prompt");
  assert.equal(session.getLastAssistantText(), "sibling reply");
  // The last message on disk is from the sibling. A final metadata record
  // linked to the kept leaf selects the other branch when Pi reopens the file.
  sessionManager.branch(kept);
  sessionManager.appendSessionInfo("Pi branch import fixture");
} finally {
  session.dispose();
}

const raw = sessionManager.getSessionFile();
const reopened = SessionManager.open(raw);
assert.equal(reopened.getHeader().version, 3);
const branch = reopened.getBranch();
assert.equal(branch.at(-1).type, "session_info");
assert.ok(branch.some(entry => entry.message?.role === "toolResult"));
assert.ok(reopened.getEntries().some(entry => entry.message?.content?.[0]?.text === "sibling reply"));
assert.ok(!branch.some(entry => entry.message?.content?.[0]?.text === "sibling reply"));
writeFileSync(join(root, "reference.json"), JSON.stringify({ raw, branch }, null, 2) + "\n");
console.log(raw);
