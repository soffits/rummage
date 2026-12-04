import { execFile } from "node:child_process"
import { readFileSync } from "node:fs"

const KEY = "rummage.recall"

function recall(command, args, prompt, sessionID, cwd, timeout) {
  return new Promise((resolve) => {
    const child = execFile(
      command,
      ["recall", "--hook", ...args],
      { timeout, maxBuffer: 1 << 20, windowsHide: true },
      (error, stdout) => {
        if (error || !stdout.trim()) return resolve("")
        try {
          resolve(JSON.parse(stdout).hookSpecificOutput?.additionalContext ?? "")
        } catch {
          resolve("")
        }
      },
    )
    child.stdin.on("error", () => {})
    child.stdin.end(JSON.stringify({ prompt, session_id: sessionID, cwd, harness: "opencode" }))
  })
}

function bundledSkill() {
  try {
    const path = new URL("./skills/rummage/SKILL.md", import.meta.url)
    const text = readFileSync(path, "utf8")
    const [, front = "", body = text] = text.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/) ?? []
    const field = (name) => front.match(new RegExp(`^${name}:\\s*(.*)$`, "m"))?.[1].trim()
    return { id: field("name") ?? "rummage", description: field("description"), path: path.pathname, content: body }
  } catch {
    return undefined
  }
}

export default {
  id: "rummage",
  async setup(ctx) {
    const options = ctx.options ?? {}
    const command = options.command ?? "rummage"
    const args = options.args ?? []
    const timeout = options.timeout ?? 5000

    await ctx.session.hook("prompt", async (event) => {
      const text = event.prompt.text ?? ""
      if (!text.trim()) return
      const cwd = ctx.location?.directory ?? process.cwd()
      const block = await recall(command, args, text, String(event.sessionID), cwd, timeout)
      if (block) event.metadata = { ...event.metadata, [KEY]: block }
    })

    await ctx.session.hook("context", (event) => {
      event.messages.forEach((message, index) => {
        const block = message.role === "user" && message.metadata?.[KEY]
        if (typeof block !== "string") return
        event.messages[index] = Object.assign(Object.create(Object.getPrototypeOf(message)), message, {
          content: [...message.content, { type: "text", text: block }],
        })
      })
    })

    const skill = options.skill === false ? undefined : bundledSkill()
    if (skill) {
      await ctx.skill.transform((editor) => {
        if (!editor.get(skill.id)) editor.add({ ...skill, name: skill.id })
      })
    }
  },
}
