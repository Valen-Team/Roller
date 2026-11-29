// Pi v1.6.1 integration fixture. A loopback Chat Completions server records
// the actual HTTP inputs. Pi's unmodified provider code sends every request
// and the AgentSession/SessionManager write the native JSONL.
import assert from "node:assert/strict";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { join, resolve } from "node:path";
import {
  createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager,
} from "@earendil-works/pi-coding-agent";

const version = JSON.parse(readFileSync(new URL(
  "./node_modules/@earendil-works/pi-coding-agent/package.json", import.meta.url,
))).version;
assert.equal(version, "1.6.1");
assert.ok(process.argv[2], "pass a new scratch directory");
const root = resolve(process.argv[2]);
const cwd = join(root, "pi-demo");
const agentDir = join(root, "agent");
mkdirSync(root);
mkdirSync(cwd);
writeFileSync(join(cwd, "note.txt"), "Native tool result from the Pi fixture.\n");
const sessionManager = SessionManager.create(cwd, join(root, "positive"));
const captured = [];
const text = (message) => typeof message.content === "string"
  ? message.content
  : message.content.map((part) => part.text).join("\n");
const server = createServer(async (req, res) => {
  try {
    assert.equal(req.url, "/v1/chat/completions");
    const chunks = [];
    for await (const bytes of req) chunks.push(bytes);
    const context = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    const last = context.messages.at(-1);
    const index = captured.length + 1;
    let finish_reason = "stop";
    let message = { role: "assistant", content: "" };
    const responses = {
      "first prompt before compaction": "first reply",
      "kept prompt before edit": "reply to the original kept prompt",
      "post-compaction prompt": "post-compaction reply",
      "sibling prompt": "sibling reply",
    };
    if (last.role === "tool") {
      assert.equal(last.tool_call_id, "call_pi_fixture_read");
      assert.equal(last.content, "Native tool result from the Pi fixture.\n");
      message.content = "finished reading note.txt";
    } else if (text(last).startsWith("<conversation>\n")) {
      message.content = "A note was read.";
    } else if (text(last) === "read the note") {
      finish_reason = "tool_calls";
      message.content = "reading note.txt";
      message.tool_calls = [{
        id: "call_pi_fixture_read", type: "function",
        function: { name: "read", arguments: '{"path":"note.txt"}' },
      }];
    } else {
      assert.ok(responses[text(last)], `unexpected prompt: ${text(last)}`);
      message.content = responses[text(last)];
    }
    const response = { id: `chatcmpl-pi-fixture-${index}`, model: context.model };
    captured.push({
      schema_version: "roller.call/v1", call_id: `fixture-call-${index}`, request_seq: index,
      protocol: "openai-chat-completions", http_status: 200, output_source: "model",
      execution_status: "completed", response_capture_status: "complete",
      context, output: { ...response, choices: [{ message, finish_reason }] },
    });
    const delta = { ...message };
    if (delta.tool_calls) delta.tool_calls = delta.tool_calls.map((call, index) => ({ ...call, index }));
    const frame = (choices) => `data: ${JSON.stringify({
      ...response, object: "chat.completion.chunk", created: 1, choices,
    })}\n\n`;
    res.writeHead(200, { "Content-Type": "text/event-stream" });
    res.end(
      frame([{ index: 0, delta, finish_reason: null }]) +
      frame([{ index: 0, delta: {}, finish_reason }]) + "data: [DONE]\n\n",
    );
  } catch (err) {
    console.error(err);
    res.writeHead(500).end(String(err));
  }
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));

try {
  const settingsManager = SettingsManager.inMemory({
    compaction: { enabled: false, keepRecentTokens: 15 },
    retry: { enabled: false, provider: { maxRetries: 0 } },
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
  modelRuntime.registerProvider("pi-wire-fixture", {
    api: "openai-completions",
    baseUrl: `http://127.0.0.1:${server.address().port}/v1`,
    apiKey: "loopback-placeholder",
    models: [{
      id: "fixture", name: "fixture", reasoning: false, input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 8192, maxTokens: 256,
    }],
  });
  const model = modelRuntime.getModel("pi-wire-fixture", "fixture");
  const { session } = await createAgentSession({
    cwd, agentDir, modelRuntime, model, settingsManager, resourceLoader,
    sessionManager, thinkingLevel: "off", tools: ["read", "ls"],
  });
  try {
    session.setActiveToolsByName(["read"]);
    await session.prompt("first prompt before compaction");
    const fork = sessionManager.getLeafId();
    await session.prompt("read the note");
    assert.equal(session.getLastAssistantText(), "finished reading note.txt");
    session.setActiveToolsByName(["ls"]);
    await session.prompt("kept prompt before edit");
    const kept = sessionManager.getBranch().findLast(
      (entry) => entry.type === "message" && entry.message.role === "user",
    );
    // Manual compaction makes a separate real model request via the endpoint.
    // Only the resulting checkpoint and summary are native session entries.
    const compacted = await session.compact();
    assert.equal(compacted.firstKeptEntryId, kept.id);
    sessionManager.appendContextEdit(kept.id, { content: "kept prompt after edit" });
    await session.prompt("post-compaction prompt");
    assert.equal(session.getLastAssistantText(), "post-compaction reply");
    const leaf = sessionManager.getLeafId();
    await session.navigateTree(fork);
    await session.prompt("sibling prompt");
    assert.equal(session.getLastAssistantText(), "sibling reply");
    sessionManager.branch(leaf);
    sessionManager.appendSessionInfo("Pi wire SFT fixture");
  } finally {
    session.dispose();
  }

  const native = sessionManager.getSessionFile();
  const reopened = SessionManager.open(native);
  const branch = reopened.getBranch();
  const ids = branch.filter((entry) => entry.message?.role === "assistant")
    .map((entry) => entry.message.responseId);
  assert.deepEqual(ids, [1, 2, 3, 4, 6].map((seq) => captured[seq - 1].output.id));
  assert.equal(captured[4].output.choices[0].message.content, "A note was read.");
  assert.equal(captured[6].output.choices[0].message.content, "sibling reply");
  const raw = readFileSync(native, "utf8");
  const calls = captured.map((call) => JSON.stringify(call)).join("\n") + "\n";
  writeFileSync(native + ".calls.jsonl", calls);
  writeFileSync(join(root, "reference.json"), JSON.stringify({ native, branch, captured }, null, 2) + "\n");

  // Preserve the tree and the independent endpoint capture. Remove just one
  // necessary native input from the copy, after several otherwise valid Calls.
  const negative = join(root, "negative", "missing-checkpoint.jsonl");
  mkdirSync(join(root, "negative"));
  const damaged = raw.trimEnd().split("\n").map((line) => JSON.parse(line));
  const compaction = damaged.find((entry) => entry.type === "compaction");
  assert.ok(compaction.systemMessage);
  delete compaction.systemMessage;
  writeFileSync(negative, damaged.map((entry) => JSON.stringify(entry)).join("\n") + "\n");
  writeFileSync(negative + ".calls.jsonl", calls);
  console.log(`Pi ${version}: ${ids.length} selected Calls, one compaction Call, one sibling Call`);
} finally {
  server.closeAllConnections();
  server.close();
}
