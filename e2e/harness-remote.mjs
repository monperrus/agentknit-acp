// One session with the real Harness Remote launcher, the real agentknit-acp and a real model, over
// the public HTTP API: a turn, Stop, a daemon restart, and a turn that continues. Costs three short
// turns of the default model (see $AGENTKNIT_ACP_MODELS in the README).
//
//   node e2e/harness-remote.mjs HARNESS_REMOTE_CHECKOUT DIR_OF_AGENTKNIT_ACP SCRATCH_DIR PORT
import { spawn, execFileSync } from "node:child_process"
import { mkdtempSync, writeFileSync, realpathSync } from "node:fs"
import path from "node:path"
const [checkout, bin, scratch, port] = process.argv.slice(2)
const state = mkdtempSync(path.join(scratch, "state-")), work = realpathSync(mkdtempSync(path.join(scratch, "work-")))
writeFileSync(path.join(work, "secret.txt"), "marmalade-42\n")
const env = { ...process.env, PATH: `${bin}:${process.env.PATH}`, AGENTKNIT_ACP_STATE: path.join(state, "ak") }
execFileSync("agentknit-acp", ["install-harness-remote", "--state-dir", state], { env, stdio: "inherit" })
const base = `http://127.0.0.1:${port}`, results = []
const check = (ok, what, detail = "") => { results.push(Boolean(ok)); console.log(ok ? "ok  " : "FAIL", what, detail) }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const call = async (p, body, method) => {
  const r = await fetch(base + p, { method: method ?? (body ? "POST" : "GET"), headers: { authorization: "Basic " + btoa("h:p"), "content-type": "application/json" }, body: body && JSON.stringify(body) })
  const t = await r.text(); if (!r.ok) throw new Error(`${p} ${r.status} ${t}`); return t ? JSON.parse(t) : null
}
let child, log = ""
const start = async () => {
  child = spawn(process.execPath, [`${checkout}/bridge/src/launcher.js`, "--backend", "agentknit", "--state-dir", state, "--root", work, "--host", "127.0.0.1", "--port", port, "--username", "h", "--password", "p"], { detached: true, env, stdio: ["ignore", "pipe", "pipe"] })
  for (const s of [child.stdout, child.stderr]) s.on("data", (d) => { log += d })
  for (let i = 0; i < 100; i++) { const m = await call("/v1/machine").catch(() => null); if (m) return m; await sleep(200) }
  throw new Error("daemon did not start")
}
const stop = async () => { const gone = new Promise((r) => child.once("exit", r)); process.kill(-child.pid, "SIGTERM"); await Promise.race([gone, sleep(8000)]) }
const a = "/v1/agents/agentknit"
const messages = async (id) => { const m = await call(`${a}/session/${id}/message`); return m.messages ?? m }
const idle = async (id, ms = 60000) => { const t = Date.now(); await sleep(400); while ((await call(`${a}/session/status`))[id]?.type === "busy") { if (Date.now() - t > ms) throw new Error("still busy"); await sleep(300) } }
const say = (id, text) => call(`${a}/session/${id}/prompt_async`, { parts: [{ type: "text", text }] })
const texts = (ms) => ms.map((m) => `${m.info.role}: ${m.parts.map((p) => p.type === "text" ? p.text : `[${p.type}${p.tool ? " " + p.tool + " " + p.state?.status : ""}]`).join(" ")}`)
try {
  const machine = await start()
  console.log("agents:", machine.agents.map((x) => x.id).join(", "))
  check(machine.agents.some((x) => x.id === "agentknit"), "agentknit is hosted")
  const s = await call(`${a}/session?directory=${encodeURIComponent(work)}`, { title: "e2e", directory: work })
  await say(s.id, "Read secret.txt with a relative path in the current directory and reply with its content only."); await idle(s.id)
  let m = await messages(s.id); console.log(texts(m).join("\n"))
  check(m.some((x) => x.info.role === "assistant" && x.parts.some((p) => p.type === "text" && p.text.includes("marmalade-42"))), "a real turn reads a file of its project")
  check(m.some((x) => x.parts.some((p) => p.type === "tool" && p.state.status === "completed")), "the tool call is shown as completed")
  await say(s.id, "Run the shell command: sleep 50"); 
  for (let i = 0; i < 100 && !(await messages(s.id)).at(-1)?.parts.some((p) => p.type === "tool" && p.state.status === "running"); i++) await sleep(300)
  const t = Date.now(); await call(`${a}/session/${s.id}/abort`, {}); await idle(s.id, 10000)
  check(Date.now() - t < 10000, "Stop ends a running command", `${Date.now() - t} ms`)
  const before = texts(await messages(s.id))
  await stop(); await start()
  const list = await call(`${a}/session?directory=${encodeURIComponent(work)}`); const all = list.sessions ?? list
  check(all.some((x) => x.id === s.id), "the session is listed after a restart", JSON.stringify(all.map((x) => x.title)))
  // The bridge saves a stopped command as incomplete, whatever the adapter reports afterwards.
  const after = texts(await messages(s.id)).map((x) => x.replace(" incomplete]", " completed]"))
  check(JSON.stringify(after) === JSON.stringify(before), "the transcript is unchanged after a restart"); if (JSON.stringify(after) !== JSON.stringify(before)) console.log({ before, after })
  await say(s.id, "What was the content of secret.txt? Answer from memory, no tools."); await idle(s.id)
  m = await messages(s.id); console.log(texts(m).at(-1))
  check(m.at(-1).parts.some((p) => p.type === "text" && p.text.includes("marmalade-42")), "the conversation continues after a restart")
} catch (e) { check(false, "exception", e.stack) } finally { await stop().catch(() => {}) }
const pass = results.every(Boolean); console.log(pass ? "PASS" : "FAIL"); if (!pass) console.log(log.replace(/Password.*/g, "Password …").slice(-3500)); process.exit(pass ? 0 : 1)
