import { readFileSync } from "node:fs";
import { join } from "node:path";

/**
 * `JSON.parse` for a file Antigravity reads. agy loads JSON saved with a UTF-8 byte order mark
 * (Notepad, PowerShell `Set-Content`): `config.json` since 1.2.16, plugin manifests and
 * `mcp_config.json` since 1.3.1. Such a file must not read as malformed here when agy accepts it.
 */
export function parseAgyJson(raw: string): unknown {
  return JSON.parse(raw.replace(/^\uFEFF/, ""));
}

/**
 * The CLI's `settings.json`, parsed. The caller names the `.gemini` root it belongs to: the real
 * home for Default, an account's shadow home otherwise (`accountGeminiRoot`). A missing, unreadable
 * or malformed file is not an error: `null` means the caller has no settings to read, and
 * Antigravity's own defaults apply.
 */
export function readSettingsFile(geminiRoot: string): Record<string, unknown> | null {
  const path = join(geminiRoot, "antigravity-cli", "settings.json");
  try {
    const parsed: unknown = parseAgyJson(readFileSync(path, "utf8"));
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) return null;
    return parsed as Record<string, unknown>;
  } catch {
    return null;
  }
}

/**
 * The Antigravity setting that decides how tool calls are approved (`always-proceed`,
 * `request-review`, `agent-decides`, `turbo` in agy 1.2.9). Read on each config build so the
 * composer can name the value a launch would actually use; only this preference is read, never
 * any credential. An absent value is not an error: the value is simply unknown and Antigravity's
 * own default applies.
 */
export function readToolPermission(geminiRoot: string): string | null {
  const value = readSettingsFile(geminiRoot)?.toolPermission;
  return typeof value === "string" && value.trim().length > 0 ? value.trim() : null;
}

export interface OrchestratorSettings {
  readonly planner?: string;
  readonly executor?: string;
}

/**
 * Reads any saved `orchestrator` planner/executor slugs from Antigravity's `settings.json`
 * (`{ "orchestrator": { "planner": "...", "executor": "..." } }`). Returns `null` when absent
 * or malformed so callers can fall back to account model defaults.
 */
export function readOrchestratorSettings(geminiRoot: string): OrchestratorSettings | null {
  const raw = readSettingsFile(geminiRoot)?.orchestrator;
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return null;
  const record = raw as Record<string, unknown>;
  const planner =
    typeof record.planner === "string" && record.planner.trim().length > 0
      ? record.planner.trim()
      : undefined;
  const executor =
    typeof record.executor === "string" && record.executor.trim().length > 0
      ? record.executor.trim()
      : undefined;
  if (!planner && !executor) return null;
  return {
    ...(planner ? { planner } : {}),
    ...(executor ? { executor } : {}),
  };
}
