import { execFile } from "node:child_process";
import { statSync } from "node:fs";
import { promisify } from "node:util";
import type {
  ProviderCatalog,
  ProviderMode,
  ProviderModel,
  ProviderThinkingOption,
} from "@getpaseo/plugin/server/provider";
import { accountHome } from "./accounts";
import { type OrchestratorSettings } from "./agysettings";
import { resolveAgyBinary } from "./agy";

const execFileAsync = promisify(execFile);

/** The flash family, whose default tier is the model the CLI prefers out of the box. */
export const DEFAULT_MODEL_ID = "gemini-3.8-flash";
export const DEFAULT_MODE_ID = "default";
/** Synthetic catalog model id that collapses all `gemini-pro-orchestrator*` variants into one entry. */
export const ORCHESTRATOR_MODEL_ID = "orchestrator";
const ORCHESTRATOR_SLUG = /^gemini-pro-orchestrator(?:$|-)/;

/** Whether `id` selects Orchestrator (either the synthetic catalog id or a persisted backend slug). */
export function isOrchestratorModelId(id: string | undefined): boolean {
  return id === ORCHESTRATOR_MODEL_ID || (id !== undefined && ORCHESTRATOR_SLUG.test(id));
}

/** The tier a family defaults to when it has one, as `agy models` lists it first. */
const DEFAULT_TIER = "high";

/**
 * The reasoning tiers Antigravity encodes in the model id itself (`gemini-3.8-flash-high`). The
 * CLI rejects `--model X --effort Y` for those ids, so a tier is chosen as a thinking option and
 * resolved back into the slug the CLI accepts. `max` and `xhigh` (which `--effort` accepts since
 * 1.3.0) are here for a model that lists one — no model on `agy models` 1.3.1 does, which the
 * composer shows by offering the tiers the ids carry.
 */
const TIERS = ["max", "xhigh", "high", "medium", "low"] as const;
type Tier = (typeof TIERS)[number];

const TIER_ID = /^(?<base>.+)-(?<tier>max|xhigh|high|medium|low)$/;
const TIER_LABEL = /\s*\((?:max|x-?high|high|medium|low)\)$/i;
const TIER_LABELS: Record<Tier, string> = {
  max: "Max",
  xhigh: "XHigh",
  high: "High",
  medium: "Medium",
  low: "Low",
};

/** `default` is implicit: omitting --mode gives review-before-write behaviour. */
export const MODES: readonly ProviderMode[] = [
  { id: "default", label: "Default", description: "Review file writes before they run" },
  { id: "accept-edits", label: "Accept edits", description: "Accept file edits automatically" },
  // Added in agy 1.3.5 and only for some accounts: the rest get a stderr warning and the default
  // mode, which the provider reports back to the selector (`AGY_MODE_UNAVAILABLE`). How it asks
  // before an irreversible action without a terminal is unprobed: no account here has it.
  {
    id: "auto",
    label: "Auto",
    description: "Approve edits and safe commands automatically; ask before irreversible actions",
  },
  { id: "plan", label: "Plan", description: "Plan without applying edits" },
];

/**
 * Captured verbatim from `agy models` on Antigravity CLI 1.2.9, used when live discovery is
 * unavailable. It is parsed and grouped exactly like a live list, so the composer shows the same
 * models either way.
 */
const FALLBACK_MODELS_OUTPUT = [
  "gemini-3.8-flash-high\tGemini 3.8 Flash (High)",
  "gemini-3.8-flash-medium\tGemini 3.8 Flash (Medium)",
  "gemini-3.8-flash-low\tGemini 3.8 Flash (Low)",
  "gemini-3.7-flash-high\tGemini 3.7 Flash (High)",
  "gemini-3.7-flash-medium\tGemini 3.7 Flash (Medium)",
  "gemini-3.7-flash-low\tGemini 3.7 Flash (Low)",
  "gemini-3.6-flash-high\tGemini 3.6 Flash (High)",
  "gemini-3.6-flash-medium\tGemini 3.6 Flash (Medium)",
  "gemini-3.6-flash-low\tGemini 3.6 Flash (Low)",
  "gemini-3.1-pro-high\tGemini 3.1 Pro (High)",
  "gemini-3.1-pro-low\tGemini 3.1 Pro (Low)",
  "claude-sonnet-4-6\tClaude Sonnet 4.6 (Thinking)",
  "claude-opus-4-6-thinking\tClaude Opus 4.6 (Thinking)",
  "gpt-oss-120b-medium\tGPT-OSS 120B (Medium)",
].join("\n");

export const FALLBACK_MODELS: readonly ProviderModel[] = groupModels(
  parseModels(FALLBACK_MODELS_OUTPUT),
);

const CACHE_TTL_MS = 10 * 60 * 1000;
const MODELS_TIMEOUT_MS = 20_000;

/**
 * One entry per account, not one global slot: the list belongs to the account whose `HOME` the CLI
 * was run with, and switching the active account has to show that account's list immediately rather
 * than after the 10-minute TTL, or a rediscovery under the previous account.
 */
const cache = new Map<
  string,
  { key: string; at: number; models: readonly ProviderModel[]; orchestratorSlug?: string }
>();

/**
 * Identity of the CLI whose model list is cached. A different binary, a rebuilt one, and a
 * different account can each report a different list, so the resolved path, its modification time
 * and the account all belong in the key that Paseo uses to decide whether to rediscover — and in
 * the key this module caches under.
 */
export function catalogCacheKey(accountId: string, binary?: string): string {
  const resolved = resolveAgyBinary(binary);
  let mtime = "unknown";
  try {
    mtime = String(statSync(resolved).mtimeMs);
  } catch {
    // A PATH-resolved or deleted binary has no build identity; the path still keys the cache.
  }
  return `${resolved}|${mtime}|${process.env.PASEO_ANTIGRAVITY_BIN ?? ""}|${accountId}`;
}

/** Drops the discovered lists so the next catalog request runs `agy models` again. */
export function invalidateCatalogCache(): void {
  cache.clear();
}

/**
 * Synchronous view of the last list discovered for an account, for `session.config` where an async
 * lookup would stall the provider. The catalog request path is what refreshes the cache.
 */
export function currentModels(accountId: string): readonly ProviderModel[] {
  return cache.get(accountId)?.models ?? FALLBACK_MODELS;
}

export async function buildCatalog(
  accountId: string,
  binary?: string,
): Promise<ProviderCatalog> {
  const models = await loadModels(accountId, binary);
  return {
    models,
    modes: MODES,
    // The tier axis belongs to each model (see `groupModels`), so there is no catalog-wide list.
    thinkingOptions: [],
    defaultModel: models.find((model) => model.id === DEFAULT_MODEL_ID)?.id ?? models[0]?.id,
    defaultMode: DEFAULT_MODE_ID,
  };
}

async function loadModels(
  accountId: string,
  binary?: string,
): Promise<readonly ProviderModel[]> {
  const key = catalogCacheKey(accountId, binary);
  const cached = cache.get(accountId);
  if (cached && cached.key === key && Date.now() - cached.at < CACHE_TTL_MS) return cached.models;

  // `agy models` is login-gated, so it has to run under the same `HOME` its sessions will. Default
  // is the real home and adds no override: its env is exactly the daemon's.
  const home = accountHome(accountId);
  let models: readonly ProviderModel[] = [];
  let orchestratorSlug: string | undefined;
  try {
    const { stdout } = await execFileAsync(resolveAgyBinary(binary), ["models"], {
      timeout: MODELS_TIMEOUT_MS,
      maxBuffer: 4 * 1024 * 1024,
      ...(home === null ? {} : { env: { ...process.env, HOME: home } }),
    });
    const parsed = parseModels(stdout);
    orchestratorSlug = parsed.find((row) => ORCHESTRATOR_SLUG.test(row.id))?.id;
    models = groupModels(parsed);
  } catch (error) {
    console.error(
      `[antigravity] falling back to bundled model list for account ${accountId}: ${describe(error)}`,
    );
  }

  const resolved = models.length > 0 ? models : FALLBACK_MODELS;
  cache.set(accountId, { key, at: Date.now(), models: resolved, orchestratorSlug });
  return resolved;
}

/**
 * `agy models` prints a header line and then tab-separated `slug<TAB>label` rows. Anything
 * that does not match that shape is skipped, so a progress banner cannot become a model.
 */
export function parseModels(stdout: string): readonly ProviderModel[] {
  const models: ProviderModel[] = [];
  const seen = new Set<string>();

  for (const line of stdout.split("\n")) {
    const [rawId, rawLabel] = line.split("\t");
    if (rawId === undefined || rawLabel === undefined) continue;
    const id = rawId.trim();
    const label = rawLabel.trim();
    if (id.length === 0 || label.length === 0) continue;
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(id)) continue;
    if (seen.has(id)) continue;
    seen.add(id);
    models.push({
      id,
      label,
      // A tier slug is the default model too: `gemini-3.8-flash-high` is the default family's
      // default tier, and the list is grouped afterwards.
      isDefault: id === DEFAULT_MODEL_ID || splitTier(id)?.base === DEFAULT_MODEL_ID,
    });
  }

  return models;
}

function splitTier(id: string): { base: string; tier: Tier } | null {
  const match = TIER_ID.exec(id);
  if (!match?.groups) return null;
  return { base: match.groups.base, tier: match.groups.tier as Tier };
}

export function orchestratorModelEntry(aliases?: readonly string[]): ProviderModel {
  return {
    id: ORCHESTRATOR_MODEL_ID,
    ...(aliases && aliases.length > 0 ? { aliases: [...aliases] } : {}),
    label: "Orchestrator",
    description:
      "Plan with one model and execute with another — configure Planner & Executor in session settings",
    isDefault: false,
  };
}

/**
 * Collapses `<family>-high|medium|low` rows into one model with a thinking option per tier, which
 * is the shape Paseo renders as a tier picker. A tier suffix with no sibling stays part of the id
 * (`gpt-oss-120b-medium`, `claude-opus-4-6-thinking`), and a persisted full slug still launches
 * unchanged through `resolveThinking`.
 */
export function groupModels(rows: readonly ProviderModel[]): readonly ProviderModel[] {
  const families = new Map<string, Set<Tier>>();
  for (const row of rows) {
    if (ORCHESTRATOR_SLUG.test(row.id)) continue;
    const split = splitTier(row.id);
    if (!split) continue;
    const tiers = families.get(split.base) ?? new Set<Tier>();
    tiers.add(split.tier);
    families.set(split.base, tiers);
  }

  const orchestratorAliases = rows.filter((r) => ORCHESTRATOR_SLUG.test(r.id)).map((r) => r.id);
  const models: ProviderModel[] = [];
  const emitted = new Set<string>();
  let emittedOrchestrator = false;
  for (const row of rows) {
    if (ORCHESTRATOR_SLUG.test(row.id)) {
      if (!emittedOrchestrator) {
        emittedOrchestrator = true;
        models.push(orchestratorModelEntry(orchestratorAliases));
      }
      continue;
    }
    const split = splitTier(row.id);
    const tiers = split ? families.get(split.base) : undefined;
    if (!split || !tiers || tiers.size < 2) {
      models.push(row);
      continue;
    }
    if (emitted.has(split.base)) continue;
    emitted.add(split.base);

    const ordered = TIERS.filter((tier) => tiers.has(tier));
    const chosen = ordered.includes(DEFAULT_TIER) ? DEFAULT_TIER : ordered[0];
    models.push({
      id: split.base,
      label: row.label.replace(TIER_LABEL, ""),
      isDefault: split.base === DEFAULT_MODEL_ID,
      thinkingOptions: ordered.map((tier) => ({
        id: tier,
        label: TIER_LABELS[tier],
        isDefault: tier === chosen,
      })),
      defaultThinkingOptionId: chosen,
    });
  }
  return models;
}

export interface OrchestratorRoleOption {
  readonly label: string;
  readonly value: string;
}

/**
 * Resolves the concrete `gemini-pro-orchestrator*` CLI slug for Orchestrator. Preserves a
 * persisted backend slug (`gemini-pro-orchestrator-neon`, etc.) if already selected, otherwise
 * uses the first orchestrator slug discovered for this account (falling back to
 * `gemini-pro-orchestrator`).
 */
export function resolveOrchestratorBackendSlug(
  modelId: string | undefined,
  accountId: string,
): string {
  if (modelId && ORCHESTRATOR_SLUG.test(modelId)) return modelId;
  return cache.get(accountId)?.orchestratorSlug ?? "gemini-pro-orchestrator";
}

/**
 * Expands all non-orchestrator models for `accountId` into combined `Model (Effort)` options for
 * Orchestrator's Planner and Executor selects.
 */
export function orchestratorRoleOptions(accountId: string): readonly OrchestratorRoleOption[] {
  const options: OrchestratorRoleOption[] = [];
  for (const model of currentModels(accountId)) {
    if (isOrchestratorModelId(model.id)) continue;
    const tiers = model.thinkingOptions ?? [];
    if (tiers.length > 0) {
      for (const tier of tiers) {
        options.push({
          label: `${model.label} (${tier.label})`,
          value: `${model.id}-${tier.id}`,
        });
      }
    } else {
      options.push({ label: model.label, value: model.id });
    }
  }
  return options;
}

function defaultSlugForFamily(model: ProviderModel): string {
  const tiers = model.thinkingOptions ?? [];
  if (tiers.length === 0) return model.id;
  const high = tiers.find((t) => t.id === DEFAULT_TIER);
  const chosen = high?.id ?? model.defaultThinkingOptionId ?? tiers[0].id;
  return `${model.id}-${chosen}`;
}

function nonEmptyString(value: unknown): string | undefined {
  return typeof value === "string" && value.trim().length > 0 ? value.trim() : undefined;
}

function legacyPlannerPattern(selectedModelId: string | undefined): RegExp | null {
  if (selectedModelId === "gemini-pro-orchestrator-neon") return /neon/i;
  if (selectedModelId === "gemini-pro-orchestrator-argon") return /argon/i;
  if (selectedModelId === "gemini-pro-orchestrator") return /carbon/i;
  return null;
}

/**
 * Resolves active Planner & Executor slugs, display labels, and selectable options for an
 * Orchestrator session, preferring explicit session settings, then saved `settings.json` values,
 * then account defaults (`high` effort first).
 */
export function resolveOrchestratorConfig(
  accountId: string,
  settings: Readonly<Record<string, unknown>>,
  saved?: OrchestratorSettings | null,
  selectedModelId?: string,
): {
  planner: string;
  executor: string;
  plannerLabel: string;
  executorLabel: string;
  options: readonly OrchestratorRoleOption[];
} {
  const baseOptions = [...orchestratorRoleOptions(accountId)];
  const eligible = currentModels(accountId).filter((m) => !isOrchestratorModelId(m.id));
  const plannerHint = legacyPlannerPattern(selectedModelId);
  const plannerModel =
    (plannerHint ? eligible.find((m) => plannerHint.test(m.id)) : undefined) ?? eligible[0];
  const defaultPlanner = plannerModel ? defaultSlugForFamily(plannerModel) : DEFAULT_MODEL_ID;

  const executorModel =
    eligible.find(
      (m) => m.id !== plannerModel?.id && /(?:hydrogen|flash|sonnet)/i.test(m.id),
    ) ??
    eligible.find((m) => m.id !== plannerModel?.id) ??
    plannerModel;
  const defaultExecutor = executorModel ? defaultSlugForFamily(executorModel) : defaultPlanner;

  const planner =
    nonEmptyString(settings.orchestratorPlanner) ?? saved?.planner ?? defaultPlanner;
  const executor =
    nonEmptyString(settings.orchestratorExecutor) ?? saved?.executor ?? defaultExecutor;

  for (const slug of [planner, executor]) {
    if (slug && !baseOptions.some((opt) => opt.value === slug)) {
      baseOptions.push({ label: slug, value: slug });
    }
  }

  const labelFor = (slug: string) => baseOptions.find((opt) => opt.value === slug)?.label ?? slug;
  return {
    planner,
    executor,
    plannerLabel: labelFor(planner),
    executorLabel: labelFor(executor),
    options: baseOptions,
  };
}

/** Formats the `--settings` JSON payload overriding `orchestrator.planner` and `executor`. */
export function orchestratorSettingsJson(config: { planner: string; executor: string }): string {
  return JSON.stringify({ orchestrator: { planner: config.planner, executor: config.executor } });
}

/**
 * The `(model, thinkingOption)` pair a session holds, resolved to what the CLI is launched with.
 * `model` may be a catalog family (`gemini-3.8-flash`) or a persisted full slug; a tier the model
 * does not have is ignored rather than turned into a slug the CLI would reject. The tiers come from
 * the account's own discovered list, which is the only one that can have reported this model.
 */
export function resolveThinking(
  model: string | undefined,
  thinkingOption: string | undefined,
  accountId: string,
): { slug?: string; options: readonly ProviderThinkingOption[]; option?: string } {
  if (!model || model.length === 0) return { options: [] };
  if (isOrchestratorModelId(model)) {
    return { slug: resolveOrchestratorBackendSlug(model, accountId), options: [] };
  }
  const models = currentModels(accountId);
  const direct = models.find((entry) => entry.id === model);
  const family =
    direct && (direct.thinkingOptions?.length ?? 0) > 0
      ? direct
      : models.find(
          (entry) =>
            entry.id === splitTier(model)?.base && (entry.thinkingOptions?.length ?? 0) > 0,
        );
  const options = family?.thinkingOptions ?? [];
  if (!family || options.length === 0) return { slug: model, options: [] };

  const own = splitTier(model)?.tier;
  const chosen =
    (thinkingOption !== undefined && options.some((entry) => entry.id === thinkingOption)
      ? thinkingOption
      : undefined) ??
    (own !== undefined && options.some((entry) => entry.id === own) ? own : undefined) ??
    family.defaultThinkingOptionId ??
    options[0].id;
  return { slug: `${family.id}-${chosen}`, options, option: chosen };
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
