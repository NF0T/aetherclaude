#!/usr/bin/env node
/**
 * gemini-runner.js — Gemini provider shim for aetherclaude
 *
 * Mirrors the interface of `claude -p` for use from run-agent.sh.
 * Uses the Gemini REST API directly (no npm deps — built-in https only).
 * Connects to github-mcp-server.js via stdio for GitHub tools.
 *
 * Usage (called by run_gemini() in run-agent.sh):
 *   node gemini-runner.js \
 *     --prompt "..." \
 *     --model gemini-2.5-pro \
 *     --session-id <uuid> \
 *     --tool-surface default|mention
 *
 * Tool surfaces (mirrors CLAUDE_ALLOWED_TOOLS_* in run-agent.sh):
 *   default  — read + write files, git read+write, all GitHub MCP tools
 *   mention  — read-only files, git read-only, 4 safe GitHub MCP tools
 */

'use strict';

const fs       = require('fs');
const path     = require('path');
const https    = require('https');
const readline = require('readline');
const { spawn, execFileSync } = require('child_process');

// ── Arg parsing ──────────────────────────────────────────────────────────────

function parseArgs(argv) {
  const args = {
    prompt:      null,
    model:       process.env.GEMINI_MODEL || 'gemini-2.5-pro',
    sessionId:   null,
    toolSurface: 'default',
  };
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case '--prompt':       args.prompt      = argv[++i]; break;
      case '--model':        args.model       = argv[++i]; break;
      case '--session-id':   args.sessionId   = argv[++i]; break;
      case '--tool-surface': args.toolSurface = argv[++i]; break;
    }
  }
  if (!args.prompt)    throw new Error('--prompt is required');
  if (!args.sessionId) throw new Error('--session-id is required');
  return args;
}

// ── JSONL usage writer ───────────────────────────────────────────────────────
// Writes a record compatible with bot-cost.py's read_usage_for_session().
// Gemini usageMetadata fields → Anthropic-style token names:
//   promptTokenCount       → input_tokens
//   candidatesTokenCount   → output_tokens
//   cachedContentTokenCount→ cache_read_input_tokens
//   (no explicit cache creation in our flow) → cache_creation_input_tokens = 0

function writeUsageJSONL(sessionId, model, usageMeta) {
  const sessionRoot = path.join(process.env.HOME, '.claude', 'projects');
  // Replicate the path logic from run-agent.sh:
  //   session_dir=".../.claude/projects/$(pwd -P | sed 's|/|-|g')"
  const cwdDashes = process.cwd().replace(/\//g, '-');
  const sessionDir = path.join(sessionRoot, cwdDashes);
  const jsonlPath  = path.join(sessionDir, `${sessionId}.jsonl`);

  try {
    fs.mkdirSync(sessionDir, { recursive: true });
    const record = {
      message: {
        model,
        usage: {
          input_tokens:                usageMeta.promptTokenCount      || 0,
          output_tokens:               usageMeta.candidatesTokenCount  || 0,
          cache_read_input_tokens:     usageMeta.cachedContentTokenCount || 0,
          cache_creation_input_tokens: 0,
        },
      },
    };
    fs.appendFileSync(jsonlPath, JSON.stringify(record) + '\n');
  } catch (e) {
    process.stderr.write(`gemini-runner: JSONL write failed: ${e.message}\n`);
  }
}

// ── Gemini REST API ───────────────────────────────────────────────────────────

function geminiRequest(apiKey, model, body) {
  return new Promise((resolve, reject) => {
    const payload = JSON.stringify(body);
    const options = {
      hostname: 'generativelanguage.googleapis.com',
      path:     `/v1beta/models/${model}:generateContent?key=${apiKey}`,
      method:   'POST',
      headers:  {
        'Content-Type':   'application/json',
        'Content-Length': Buffer.byteLength(payload),
      },
      timeout: 120000,
    };

    const req = https.request(options, (res) => {
      let data = '';
      res.on('data', chunk => { data += chunk; });
      res.on('end', () => {
        try {
          const parsed = JSON.parse(data);
          if (parsed.error) {
            reject(new Error(`Gemini API ${parsed.error.code}: ${parsed.error.message}`));
          } else {
            resolve(parsed);
          }
        } catch (e) {
          reject(new Error(`Gemini response parse failed: ${data.slice(0, 300)}`));
        }
      });
    });

    req.on('timeout', () => { req.destroy(new Error('Gemini request timed out after 120s')); });
    req.on('error', reject);
    req.write(payload);
    req.end();
  });
}

// ── MCP stdio client ──────────────────────────────────────────────────────────
// Spawns github-mcp-server.js as a child process and communicates via
// newline-delimited JSON-RPC, mirroring how Claude Code uses MCP servers.

class MCPClient {
  constructor(serverScript) {
    this._nextId  = 1;
    this._pending = new Map();

    this._proc = spawn('node', [serverScript], { stdio: ['pipe', 'pipe', 'inherit'] });

    readline.createInterface({ input: this._proc.stdout }).on('line', (line) => {
      let msg;
      try { msg = JSON.parse(line); } catch { return; }
      const cb = this._pending.get(msg.id);
      if (!cb) return;
      this._pending.delete(msg.id);
      if (msg.error) cb.reject(new Error(msg.error.message || JSON.stringify(msg.error)));
      else           cb.resolve(msg.result);
    });

    this._proc.on('exit', (code) => {
      if (code !== 0 && code !== null) {
        process.stderr.write(`gemini-runner: MCP server exited ${code}\n`);
      }
      // Reject any pending calls so the loop doesn't hang
      for (const [, cb] of this._pending) {
        cb.reject(new Error(`MCP server exited with code ${code}`));
      }
      this._pending.clear();
    });
  }

  _rpc(method, params) {
    return new Promise((resolve, reject) => {
      const id = this._nextId++;
      this._pending.set(id, { resolve, reject });
      const line = JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n';
      this._proc.stdin.write(line);
    });
  }

  async initialize() {
    await this._rpc('initialize', {
      protocolVersion: '2024-11-05',
      capabilities:    {},
      clientInfo:      { name: 'gemini-runner', version: '1.0.0' },
    });
    this._proc.stdin.write(
      JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized', params: {} }) + '\n'
    );
  }

  async listTools() {
    const result = await this._rpc('tools/list', {});
    return result.tools || [];
  }

  async callTool(name, args) {
    const result = await this._rpc('tools/call', { name, arguments: args });
    return (result.content || []).map(c => c.text || '').join('\n');
  }

  close() {
    try { this._proc.stdin.end(); } catch {}
  }
}

// ── Built-in tool definitions ─────────────────────────────────────────────────
// These replace the Read/Glob/Grep/Edit/Write/Bash(git ...) tools that
// Claude Code provides. Gemini only has access to what we declare here.

const BUILTIN_TOOLS_BOTH = [
  {
    name: 'read_file',
    description: 'Read the contents of a file. Returns line-numbered output (max 2000 lines).',
    parameters: {
      type: 'object',
      properties: {
        path:        { type: 'string',  description: 'Absolute or workspace-relative file path' },
        offset_line: { type: 'integer', description: 'First line to return (0-indexed, default 0)' },
        limit_lines: { type: 'integer', description: 'Maximum lines to return (default 2000)' },
      },
      required: ['path'],
    },
  },
  {
    name: 'list_files',
    description: 'List files matching a glob pattern (** supported). Skips .git and node_modules.',
    parameters: {
      type: 'object',
      properties: {
        pattern:   { type: 'string', description: 'Glob pattern, e.g. "src/**/*.ts" or "*.md"' },
        directory: { type: 'string', description: 'Base directory (default: workspace root)' },
      },
      required: ['pattern'],
    },
  },
  {
    name: 'search_files',
    description: 'Search file contents with a regex. Returns matching lines with optional context.',
    parameters: {
      type: 'object',
      properties: {
        pattern:       { type: 'string',  description: 'Regex pattern (ripgrep syntax)' },
        path:          { type: 'string',  description: 'File or directory to search (default: cwd)' },
        file_pattern:  { type: 'string',  description: 'File glob filter, e.g. "*.ts"' },
        context_lines: { type: 'integer', description: 'Lines of context around each match (default 0)' },
        ignore_case:   { type: 'boolean', description: 'Case-insensitive search (default false)' },
      },
      required: ['pattern'],
    },
  },
  {
    name: 'run_git',
    description: 'Run an allowlisted read-only git command: log, status, diff, branch.',
    parameters: {
      type: 'object',
      properties: {
        args: {
          type:  'array',
          items: { type: 'string' },
          description: 'Git arguments, e.g. ["log", "--oneline", "-10"] or ["diff", "HEAD~1"]',
        },
      },
      required: ['args'],
    },
  },
];

const BUILTIN_TOOLS_DEFAULT_ONLY = [
  {
    name: 'write_file',
    description: 'Write content to a file, creating parent directories as needed.',
    parameters: {
      type: 'object',
      properties: {
        path:    { type: 'string', description: 'File path to write' },
        content: { type: 'string', description: 'Full file content' },
      },
      required: ['path', 'content'],
    },
  },
  {
    name: 'edit_file',
    description: 'Replace an exact string in a file. old_string must match exactly once.',
    parameters: {
      type: 'object',
      properties: {
        path:       { type: 'string', description: 'File path to edit' },
        old_string: { type: 'string', description: 'Exact text to find and replace' },
        new_string: { type: 'string', description: 'Replacement text' },
      },
      required: ['path', 'old_string', 'new_string'],
    },
  },
  {
    name: 'run_git_write',
    description: 'Run an allowlisted git write command: add, commit, push, checkout.',
    parameters: {
      type: 'object',
      properties: {
        args: {
          type:  'array',
          items: { type: 'string' },
          description: 'Git arguments, e.g. ["add", "src/foo.ts"] or ["commit", "-m", "fix: ..."]',
        },
      },
      required: ['args'],
    },
  },
];

// ── Simple glob matcher ───────────────────────────────────────────────────────

function matchGlob(pattern, str) {
  const re = pattern
    .replace(/[.+^${}()|[\]\\]/g, '\\$&')
    .replace(/\*\*/g, '\x00')          // placeholder for **
    .replace(/\*/g,   '[^/]*')         // * → any non-separator run
    .replace(/\x00/g, '.*')            // ** → anything including /
    .replace(/\?/g,   '[^/]');         // ? → single non-separator char
  return new RegExp(`^${re}$`).test(str);
}

function globWalk(baseDir, pattern, results = [], rel = '') {
  const dir = rel ? path.join(baseDir, rel) : baseDir;
  let entries;
  try { entries = fs.readdirSync(dir, { withFileTypes: true }); }
  catch { return results; }

  for (const e of entries) {
    if (e.name === '.git' || e.name === 'node_modules') continue;
    const relPath = rel ? `${rel}/${e.name}` : e.name;
    if (matchGlob(pattern, relPath)) results.push(path.join(baseDir, relPath));
    if (e.isDirectory()) globWalk(baseDir, pattern, results, relPath);
  }
  return results;
}

// ── Built-in tool handlers ────────────────────────────────────────────────────

const GIT_READ_CMDS  = new Set(['log', 'status', 'diff', 'branch']);
const GIT_WRITE_CMDS = new Set(['add', 'commit', 'push', 'checkout']);

function makeBuiltins(toolSurface) {
  const cwd = process.cwd();

  return {
    read_file({ path: filePath, offset_line = 0, limit_lines = 2000 }) {
      try {
        const lines = fs.readFileSync(filePath, 'utf8').split('\n');
        return lines
          .slice(offset_line, offset_line + limit_lines)
          .map((l, i) => `${offset_line + i + 1}\t${l}`)
          .join('\n');
      } catch (e) { return `Error: ${e.message}`; }
    },

    list_files({ pattern, directory }) {
      try {
        const base = directory || cwd;
        const hits = globWalk(base, pattern);
        return hits.length ? hits.join('\n') : '(no files matched)';
      } catch (e) { return `Error: ${e.message}`; }
    },

    search_files({ pattern, path: searchPath, file_pattern, context_lines = 0, ignore_case = false }) {
      try {
        const args = ['-rn'];
        if (ignore_case)    args.push('-i');
        if (context_lines)  args.push(`-C${context_lines}`);
        if (file_pattern)   args.push(`--include=${file_pattern}`);
        args.push('--', pattern, searchPath || cwd);
        const out = execFileSync('grep', args, { encoding: 'utf8', timeout: 15000 });
        return out.trim() || '(no matches)';
      } catch (e) {
        if (e.status === 1) return '(no matches)';
        return `Error: ${e.message}`;
      }
    },

    run_git({ args }) {
      const sub = args[0];
      if (!GIT_READ_CMDS.has(sub)) {
        return `Error: git ${sub} is not in the read-only allowlist for surface "${toolSurface}". Use run_git_write for write operations.`;
      }
      try {
        return execFileSync('git', args, { encoding: 'utf8', timeout: 30000 }) || '(no output)';
      } catch (e) { return `Error: ${e.message}`; }
    },

    // Default surface only
    write_file({ path: filePath, content }) {
      try {
        fs.mkdirSync(path.dirname(filePath), { recursive: true });
        fs.writeFileSync(filePath, content, 'utf8');
        return `Wrote ${content.length} bytes to ${filePath}`;
      } catch (e) { return `Error: ${e.message}`; }
    },

    edit_file({ path: filePath, old_string, new_string }) {
      try {
        const content = fs.readFileSync(filePath, 'utf8');
        const count   = content.split(old_string).length - 1;
        if (count === 0) return 'Error: old_string not found in file';
        if (count > 1)   return `Error: old_string matches ${count} times — must be unique`;
        fs.writeFileSync(filePath, content.replace(old_string, new_string), 'utf8');
        return `Replaced 1 occurrence in ${filePath}`;
      } catch (e) { return `Error: ${e.message}`; }
    },

    run_git_write({ args }) {
      const sub = args[0];
      if (!GIT_WRITE_CMDS.has(sub)) {
        return `Error: git ${sub} is not in the write allowlist. Allowed: ${[...GIT_WRITE_CMDS].join(', ')}`;
      }
      try {
        return execFileSync('git', args, { encoding: 'utf8', timeout: 30000 }) || '(no output)';
      } catch (e) { return `Error: ${e.message}`; }
    },
  };
}

// ── GitHub MCP tool surface filter ───────────────────────────────────────────
// Mirrors CLAUDE_ALLOWED_TOOLS_MENTION for the mention surface.

const MENTION_MCP_TOOLS = new Set([
  'read_issue', 'list_issue_comments', 'comment_on_issue', 'search_issues',
]);

// ── Agentic loop ──────────────────────────────────────────────────────────────

async function run(args, apiKey, mcpClient, mcpTools) {
  const isDefault    = args.toolSurface === 'default';
  const builtinDefs  = isDefault
    ? [...BUILTIN_TOOLS_BOTH, ...BUILTIN_TOOLS_DEFAULT_ONLY]
    : BUILTIN_TOOLS_BOTH;
  const handlers     = makeBuiltins(args.toolSurface);

  // Filter MCP tools by surface
  const activeMCPTools = isDefault
    ? mcpTools
    : mcpTools.filter(t => MENTION_MCP_TOOLS.has(t.name));

  // Translate MCP JSON schemas to Gemini function declarations.
  // Prefix with "github__" — Gemini function names must be [a-zA-Z0-9_]+
  const mcpDeclarations = activeMCPTools.map(t => ({
    name:        `github__${t.name}`,
    description: t.description,
    parameters:  t.inputSchema || { type: 'object', properties: {} },
  }));

  const allDeclarations = [
    ...builtinDefs.map(t => ({ name: t.name, description: t.description, parameters: t.parameters })),
    ...mcpDeclarations,
  ];

  const systemInstruction = {
    parts: [{
      text: [
        'You are aethersdr-agent[bot], an automated AI assistant that triages GitHub issues',
        'and implements fixes for the AetherSDR project. Be precise and efficient.',
        'When calling GitHub tools, always use the github__* prefixed function names.',
        'For file operations, use read_file, list_files, search_files, write_file, edit_file.',
        'For git operations, use run_git (read-only) and run_git_write (write).',
      ].join(' '),
    }],
  };

  let contents = [{ role: 'user', parts: [{ text: args.prompt }] }];
  const totalUsage = { promptTokenCount: 0, candidatesTokenCount: 0, cachedContentTokenCount: 0 };
  const MAX_ITERS  = 50;

  for (let iter = 0; iter < MAX_ITERS; iter++) {
    let response;
    try {
      response = await geminiRequest(apiKey, args.model, {
        contents,
        tools:              [{ functionDeclarations: allDeclarations }],
        systemInstruction,
        generationConfig:   { temperature: 0.1, maxOutputTokens: 8192 },
      });
    } catch (e) {
      process.stderr.write(`gemini-runner: API error on iteration ${iter + 1}: ${e.message}\n`);
      throw e;
    }

    // Accumulate token usage across all turns
    if (response.usageMetadata) {
      totalUsage.promptTokenCount       += response.usageMetadata.promptTokenCount       || 0;
      totalUsage.candidatesTokenCount   += response.usageMetadata.candidatesTokenCount   || 0;
      totalUsage.cachedContentTokenCount += response.usageMetadata.cachedContentTokenCount || 0;
    }

    const candidate = response.candidates?.[0];
    if (!candidate) throw new Error('Gemini returned no candidates');

    const finishReason = candidate.finishReason;
    const parts        = candidate.content?.parts || [];
    const fnCalls      = parts.filter(p => p.functionCall);
    const textParts    = parts.filter(p => p.text);

    // Always add the model turn to history before processing
    contents.push({ role: 'model', parts });

    if (fnCalls.length === 0) {
      // Terminal turn — output the text response
      if (finishReason === 'SAFETY') {
        process.stderr.write('gemini-runner: response blocked by Gemini safety filters\n');
        process.exit(1);
      }
      process.stdout.write(textParts.map(p => p.text).join('\n') + '\n');
      break;
    }

    // Execute all function calls, collect responses for the next turn
    const fnResponses = [];
    for (const part of fnCalls) {
      const { name, args: fnArgs } = part.functionCall;
      let result;
      try {
        if (name.startsWith('github__')) {
          const mcpName = name.slice('github__'.length);
          result = await mcpClient.callTool(mcpName, fnArgs || {});
        } else if (handlers[name]) {
          result = handlers[name](fnArgs || {});
        } else {
          result = `Error: Unknown tool "${name}"`;
        }
      } catch (e) {
        result = `Error: ${e.message}`;
      }

      process.stderr.write(`gemini-runner: tool ${name} → ${String(result).slice(0, 120)}\n`);

      fnResponses.push({
        functionResponse: {
          name,
          response: { content: String(result) },
        },
      });
    }

    contents.push({ role: 'user', parts: fnResponses });
  }

  // Write accumulated token usage for bot-cost.py
  writeUsageJSONL(args.sessionId, args.model, totalUsage);
}

// ── Entry point ───────────────────────────────────────────────────────────────

async function main() {
  const args   = parseArgs(process.argv.slice(2));
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) throw new Error('GEMINI_API_KEY is not set in environment');

  const mcpScript = path.join(__dirname, 'github-mcp-server.js');
  const mcp       = new MCPClient(mcpScript);
  await mcp.initialize();
  const mcpTools = await mcp.listTools();

  try {
    await run(args, apiKey, mcp, mcpTools);
  } finally {
    mcp.close();
  }
}

main().catch(e => {
  process.stderr.write(`gemini-runner: fatal: ${e.message}\n${e.stack || ''}\n`);
  process.exit(1);
});
