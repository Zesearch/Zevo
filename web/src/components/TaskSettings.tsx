import { levelOf } from "../lib/autonomy";
import { useFileDisplayPath } from "../lib/useFileDisplayPath";
import { useEffect, useState } from "react";
import useSWR from "swr";
import { ChevronRight, Folder, Pencil, Plus, Trash2 } from "lucide-react";
import { shortModel, splitDatasetPath } from "../lib/format";
import {
  MODEL_ID_HINT,
  TRAINING_METHOD_OPTIONS,
  ScoringSuiteEditor,
  RunSummaryTable,
  ScoringSuiteManifest,
  TrainingDataField,
  emptyScoringSet,
  normalizeScoringSuite,
  scoringSuiteMissing,
  trainingMethodSupportsLora,
  useLoraLabel,
} from "./RunInputs";
import { api } from "../lib/api";
import type { TaskSettingDTO, TaskTestSet } from "../lib/api";
import { toast } from "../lib/toast";
import { ThemedSelect } from "./ThemedSelect";
import { SettingNavigation } from "./SettingNavigation";
import { Note } from "./zevo/primitives";

/**
 * A task's settings, read back from the runs it has had.
 *
 * A task is the PROBLEM — an objective and the files that score it. A setting
 * is one way of attacking it: which base model, which training method, whether
 * the training data is handed over. The autonomy level counts user-pinned decisions, which is why it belongs here and not on the task.
 *
 * Settings are stored explicitly and run history is joined back onto each
 * matching configuration. A saved setting may therefore have run_count=0.
 */

export const LEVEL_BLURB: Record<string, string> = {
  L1: "Data, model and method are pinned; Zevo optimizes only inside that branch.",
  L2: "Any two decisions are pinned by the user; Zevo chooses the remaining one.",
  L3: "Any one decision is pinned by the user; Zevo chooses the remaining two.",
  L4: "No decisions are pinned by the user; Zevo chooses data, model and method.",
};

export const LEVEL_TONE: Record<string, string> = {
  L1: "border-phosphor-500/40 bg-phosphor-500/10 text-phosphor-300",
  L2: "border-skyx-500/40 bg-skyx-500/10 text-skyx-300",
  L3: "border-brass-500/40 bg-brass-500/10 text-brass-300",
  L4: "border-lilac-500/40 bg-lilac-500/10 text-lilac-300",
};


export function LevelBadge({ level, title }: { level: string; title?: string }) {
  return (
    <span
      title={title ?? LEVEL_BLURB[level]}
      className={`w-fit shrink-0 rounded-full border px-2.5 py-0.5 font-mono text-2xs ${LEVEL_TONE[level] || "border-hair text-slate-400"}`}
    >
      {level}
    </span>
  );
}

/** What a setting trains on and validates on, as one fact or two.
 *
 *  One when they come out of the same dataset folder. Two when they genuinely have
 *  two origins, because then the row is describing two decisions and collapsing
 *  them would hide one.
 */
function dataRows(s: TaskSettingDTO, displayPath: (path: string) => string): {
  label: "train" | "val"; value: string; slice: string; split: string;
  folder: string; packaged: boolean; file: string; title: string;
}[] {
  const of = (
    label: "train" | "val", raw: string, split: string, config: string,
    src: TaskSettingDTO["data_source"], empty: string,
  ) => {
    if (!raw) {
      return { label, value: empty, slice: "", split: "", folder: "", packaged: false, file: "", title: empty };
    }
    const named = src && src.kind !== "none" ? src.name : "";
    // Inside the catalogue, the name is the DATASET and the leaf is the whole
    // path under it: `capybara-if` + `train/train.json`. Taking only the last
    // segment dropped the subfolder, which both hid which of three same-named
    // files this is and broke the link — the drawer is opened with this value.
    const inCatalogue = splitDatasetPath(raw);
    const leaf = inCatalogue ? inCatalogue.file : (raw.split("/").pop() || raw);
    // The slice is a field of its own rather than part of the name: it is what
    // tells two entries of one repo apart, so it must not be the part that
    // truncation eats when the path is long.
    //
    // A local file has no slice at all. `remote` is the flag that means "this
    // file is fetched, not on disk" — a catalogued hub entry comes back as kind
    // `registered` with the DATASET's name, so the kind alone does not tell you
    // it is a repo.
    //
    // Blank means different things on the two lanes, so only the training lane
    // fills it in: there, blank IS `train` to the loader, and a row that says
    // nothing reads as unspecified. On the validation lane blank is resolved at
    // launch to whichever slice looks validation-like, which for the repos we
    // see is usually `test` — printing `train` there would name the one slice
    // the loader refuses to pick.
    const isHub = !!src && (src.kind === "huggingface" || src.remote);
    const shown = split || (label === "train" ? "train" : "");
    const slice = isHub ? [config, shown].filter(Boolean).join("/") : "";
    return {
      label,
      value: inCatalogue ? displayPath(raw) : named ? `${named}/${leaf}` : leaf,
      slice,
      folder: named,
      packaged: !!named,
      // A hub entry names the repo: the drawer cannot preview it, but it can
      // mark which of the bundle's entries you arrived for.
      file: isHub ? raw : leaf,
      split,
      title: displayPath(raw) + (slice ? ` (${slice})` : ""),
    };
  };
  const validationSuite = s.validation_sets ?? [];
  const validation = validationSuite.length ? {
    label: "val" as const,
    value: `${validationSuite.length} independent datasets`,
    slice: "",
    split: "",
    folder: "",
    packaged: false,
    file: "",
    title: validationSuite.map((item) => `${item.name}: ${displayPath(item.test_set)}`).join("\n"),
  } : {
    label: "val" as const,
    value: "From Test suite · 20% per eligible set · minimum 200 Validation rows",
    slice: "", split: "", folder: "", packaged: false, file: "",
    title: "From Test suite · 20% per eligible set · minimum 200 Validation rows",
  };
  return [
    of("train", s.dataset, s.dataset_split, s.dataset_config, s.data_source,
       "Zevo decides"),
    validation,
  ];
}

/** One `label value` pair inside a setting row — used where the settings are a
 *  line rather than a table (the launch dialog picks from them). */
function Fact({ label, value, title, tone = "text-slate-100", big = false }: {
  label: string; value: string; title?: string; tone?: string; big?: boolean;
}) {
  // Nothing shrinks and nothing truncates: the row scrolls instead. Every fact
  // on it is one of the decisions the setting IS, and a row that cuts the last
  // two off describes a different setting than the one you are picking.
  return (
    <span className="flex shrink-0 items-baseline gap-1.5 whitespace-nowrap">
      <span className="font-mono text-[0.62rem] uppercase tracking-[0.12em] text-slate-500">
        {label}
      </span>
      <span className={`font-mono ${big ? "text-sm leading-none" : "text-2xs"} ${tone}`}
        title={title ?? value}>
        {value}
      </span>
    </span>
  );
}

type SettingDataRow = ReturnType<typeof dataRows>[number];

function SettingDatasetValue({
  row, onOpenDataset,
}: {
  row: SettingDataRow;
  onOpenDataset?: (name: string, file?: string, split?: string) => void;
}) {
  const value = (
    <>
      <span className="min-w-0 break-words">{row.value}</span>
      {row.slice && (
        <span className="shrink-0 rounded border border-hair px-1 py-px text-[0.58rem] text-slate-400">
          {row.slice}
        </span>
      )}
    </>
  );

  return row.packaged ? (
    <button
      type="button"
      onClick={(event) => {
        event.stopPropagation();
        onOpenDataset?.(row.folder, row.file, row.slice ? row.split : "");
      }}
      title={row.title}
      className="flex min-w-0 max-w-full items-start gap-1.5 text-left font-mono text-xs text-slate-100 transition hover:text-brass-300 hover:underline"
    >
      <Folder size={11} className="mt-0.5 shrink-0 text-slate-500" />
      {value}
    </button>
  ) : (
    <div
      title={row.title}
      className={`flex min-w-0 items-start gap-1.5 font-mono text-xs ${
        row.folder ? "text-slate-100" : "text-brass-300"
      }`}
    >
      {value}
    </div>
  );
}

function SettingChoice({
  label, value, title, query, zevo = false, children,
}: {
  label: string;
  value: string;
  title?: string;
  query?: string;
  zevo?: boolean;
  children?: React.ReactNode;
}) {
  const [queryExpanded, setQueryExpanded] = useState(false);
  const compactQuery = query?.replace(/\s+/g, " ").trim() || "";
  const queryTruncated = compactQuery.length > 120;
  const queryPreview = queryTruncated
    ? compactQuery.slice(0, 120).replace(/\s+\S*$/, "").trimEnd()
    : compactQuery;

  return (
    <div className="setting-choice min-w-0 py-2">
      <div className="table-label">{label}</div>
      <div
        title={title || value}
        className={`mt-1.5 min-w-0 break-words font-mono text-xs leading-relaxed ${
          zevo ? "text-brass-300" : "text-slate-100"
        }`}
      >
        {children ?? value}
      </div>
      {query?.trim() && (
        <div className="mt-4">
          <span className="setting-query-label">
            query
          </span>
          <p
            title={query || "No query set"}
            className={`setting-query mt-2 break-words ${
              queryExpanded ? "whitespace-pre-wrap" : ""
            } ${query ? "text-slate-400" : "text-slate-600"}`}
          >
            {queryExpanded ? query : queryPreview || "not set"}
            {queryTruncated && (
              <button
                type="button"
                onClick={(event) => {
                  event.stopPropagation();
                  setQueryExpanded((expanded) => !expanded);
                }}
                aria-expanded={queryExpanded}
                aria-label={`${queryExpanded ? "Show less of" : "Show more of"} ${label} query`}
                className="ml-2 whitespace-nowrap text-sm text-brass-300 transition hover:text-brass-200"
              >
                {queryExpanded ? "less" : `${/[.!?。！？]$/.test(queryPreview) ? "" : "… "}more`}
              </button>
            )}
          </p>
        </div>
      )}
    </div>
  );
}

/** The Validation decision occupies the same two columns as Data + Model.
 * Its body can be much taller than the neighbouring budget facts, so keep it
 * folded until the user asks for the per-dataset scoring contracts. */
function SettingValidationCard({
  setting,
  row,
  onOpenDataset,
}: {
  setting: TaskSettingDTO;
  row: SettingDataRow;
  onOpenDataset?: (name: string, file?: string, split?: string) => void;
}) {
  const [open, setOpen] = useState(true);
  const count = setting.validation_sets?.length ?? 0;
  return (
    <div className="setting-validation min-w-0 py-5">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        className="flex w-full min-w-0 items-center justify-between gap-3 text-left"
        aria-expanded={open}
      >
        <span className="flex min-w-0 items-center gap-1.5">
          <ChevronRight
            size={12}
            className={`shrink-0 text-slate-400 transition-transform ${open ? "rotate-90" : ""}`}
          />
          <span className="setting-detail-heading !mb-0">Validation</span>
        </span>
        {count > 0 && <span className="min-w-0 truncate font-mono text-xs text-brass-300" title={row.title}>
          {count} {count === 1 ? "dataset" : "datasets"}
        </span>}
      </button>
      {open && (
        <div className="mt-5">
          {count ? (
            <ScoringSuiteManifest
              items={setting.validation_sets}
              showHeader={false}
              setLabel="Validation set"
              summaryLayout="stacked"
            />
          ) : <SettingDatasetValue row={row} onOpenDataset={onOpenDataset} />}
        </div>
      )}
    </div>
  );
}

/**
 * The settings this task can be attacked with, most-run first.
 *
 * `onPick` turns each row into a button that fills a form with it — the next
 * run is almost always a small edit of an old one, and that is what the launch
 * dialog wants. `onRun` gives the table a launch button per row instead: a run
 * needs a setting, so the setting IS the thing you start.
 */
export function TaskSettingHistory({
  task, taskId, onPick, onRun, onOpenDataset, onAddingChange,
  readOnly = false, busy = false, selectedId = "", initialSettingId = "", modified = false, compact = false, onClear,
}: {
  task: string;
  taskId?: string;
  onPick?: (s: TaskSettingDTO) => void;
  onRun?: (s: TaskSettingDTO) => void;
  /** Given, the training data opens where you are instead of navigating to
   *  Files — you are checking what it is, not going somewhere. */
  /** `file` names which entry inside the dataset to open on: a filename on
   *  disk, or a hub id, with `split` telling two entries of one repo apart. */
  onOpenDataset?: (name: string, file?: string, split?: string) => void;
  /** Lets the containing Task dialog hide its own "Saved settings" heading
   *  while the add form has replaced that saved-settings view. */
  onAddingChange?: (adding: boolean) => void;
  /** A reference copy: no delete, no way to add. Used where the table explains
   *  what the settings ARE rather than being the place you manage them. */
  readOnly?: boolean;
  busy?: boolean;
  /** The row whose values are in the form. Marked, because a form that filled
   *  itself in should say what filled it. */
  selectedId?: string;
  initialSettingId?: string;
  compact?: boolean;
  onClear?: () => void;
  modified?: boolean;
}) {
  const { data, isLoading, mutate } = useSWR<TaskSettingDTO[]>(
    task ? `/api/tasks/${encodeURIComponent(taskId || task)}/settings` : null,
  );
  // "" = nothing open, "new" = the blank form, an id = that row being edited.
  const [open, setOpen] = useState("");
  const [selectedSetting, setSelectedSetting] = useState(initialSettingId);
  useEffect(() => { setSelectedSetting(initialSettingId); }, [initialSettingId, task]);
  const settings = data ?? [];
  const activeSetting = settings.some(setting => setting.id === selectedSetting) ? selectedSetting : settings[0]?.id || "";
  const displayPath = useFileDisplayPath();

  useEffect(() => {
    onAddingChange?.(!!open);
    return () => onAddingChange?.(false);
  }, [open, onAddingChange]);

  async function remove(s: TaskSettingDTO) {
    if (!window.confirm(
      `Remove this ${s.level} setting from ${task}? Runs already made with it are not affected.`,
    )) return;
    try {
      await api(`/tasks/${encodeURIComponent(taskId || task)}/settings/${encodeURIComponent(s.id)}`, { method: "DELETE" });
    } catch (e) {
      toast(`Remove failed: ${e instanceof Error ? e.message : e}`, "error");
    }
    await mutate();
  }

  if (!task) return null;
  if (isLoading && !data) {
    return <p className="text-2xs text-slate-500">loading…</p>;
  }

  // The launch dialog: a list you pick from, not a table you edit.
  if (onPick) {
    if (!settings.length) {
      return <p className="text-2xs text-slate-500">No setting recorded for this task yet.</p>;
    }
    if (compact) {
      return <div className="space-y-1.5">
        <ThemedSelect value={selectedId} onClear={onClear} ariaLabel="Saved setting" placeholder="Choose a saved setting"
          options={settings.map(setting => {
            const train = dataRows(setting, displayPath).find(row => row.label === "train");
            const details = [
              `Model: ${shortModel(setting.base_model) || "Zevo decides"}`,
              `Data: ${train?.value || "Zevo decides"}`,
              `Method: ${setting.training_method || "Zevo decides"}`,
              ...(setting.validation_sets?.length ? [`${setting.validation_sets.length} validation benchmarks`] : []),
            ];
            return {
              value: setting.id,
              label: <span className="inline-flex max-w-full items-center gap-3"><span className="truncate">{setting.name}</span><LevelBadge level={setting.level} /></span>,
              description: <span className="line-clamp-2 [overflow-wrap:anywhere]" title={details.join(" · ")}>{details.join(" · ")}</span>,
            };
          })}
          onChange={id => { const setting = settings.find(item => item.id === id); if (setting) onPick(setting); }}
          buttonClassName="w-full rounded-md border border-hair bg-canvas p-2.5 text-sm text-slate-200" />
        {modified && <p className="font-mono text-2xs text-brass-300">Modified from the selected setting</p>}
      </div>;
    }
    return (
      <div className="space-y-1.5">
        {settings.map((s) => (
          <button
            key={s.id}
            type="button"
            onClick={() => onPick(s)}
            title="Fill the form with this setting"
            className={`flex w-full items-center gap-4 overflow-x-auto rounded-lg border px-3 py-2 text-left transition ${
              s.id === selectedId
                ? "border-brass-500/60 bg-brass-500/10 shadow-glow-brass"
                : "border-hair bg-canvas/50 hover:border-brass-500/40 hover:bg-raised"
            }`}
          >
            <span className="shrink-0 font-mono text-2xs text-slate-100">
              {s.name}
              {s.id === selectedId && modified && (
                <span className="ml-2 text-brass-300">· Modified</span>
              )}
            </span>
            <LevelBadge level={s.level} />
            {/* The row scrolls rather than truncating: every fact on it is one
                of the decisions the setting IS, and a row that cuts the last
                two off describes a different setting than the one you picked. */}
            {/* One fact when both come out of one folder, two when they do
                not: which rows a setting tunes against is part of what makes it
                a different attempt, and two settings alike but for their
                validation split produced two scores never comparable. */}
            {dataRows(s, displayPath).map((r) => r.label === "train" ? (
              <span key={r.label} className="shrink-0 space-y-1">
                <Fact label="data"
                  value={r.slice ? `${r.value} · ${r.slice}` : r.value} title={r.title}
                  tone={r.packaged || r.folder ? "text-slate-100" : "text-brass-300"} />
                <Fact label="query" value={s.data_query || "not set"}
                  title={s.data_query || "No data query set"} />
              </span>
            ) : (
              <Fact key={r.label} label="val"
                value={r.slice ? `${r.value} · ${r.slice}` : r.value} title={r.title} />
            ))}
            <Fact label="model" value={shortModel(s.base_model) || "Zevo decides"}
              title={s.base_model || "Zevo decides"}
              tone={s.base_model ? "text-slate-100" : "text-brass-300"} />
            <Fact label="model query" value={s.model_query || "not set"}
              title={s.model_query || "No model query set"} />
            <Fact label="method" value={s.training_method || "Zevo decides"}
              title={
                s.training_method === "gkd"
                  ? `${s.training_method} · teacher ${String(s.method_config?.teacher_model || "missing")}`
                  : s.training_method === "online_dpo"
                  ? `${s.training_method} · reward ${String(s.method_config?.reward_model || "missing")}`
                  : s.training_method || "Zevo decides"
              }
              tone={s.training_method ? "text-slate-100" : "text-brass-300"} />
            {trainingMethodSupportsLora(s.training_method) && (
              <Fact label="use LoRA" value={useLoraLabel(s.method_config?.use_peft)} />
            )}
            <Fact label="method query" value={s.method_query || "not set"}
              title={s.method_query || "No method query set"} />
            <Fact label="iters" value={s.iteration_budget ? String(s.iteration_budget) : "∞"}
              big={!s.iteration_budget} />
            <Fact label="budget" value={s.max_cost_usd ? `$${s.max_cost_usd}` : "∞"}
              big={!s.max_cost_usd} />
            <Fact label="stop at" value={s.stop_threshold != null ? String(s.stop_threshold) : "not set"}
              big={s.stop_threshold == null} />
          </button>
        ))}
      </div>
    );
  }

  // Adding is a separate form state, not another row in the saved-settings
  // table. Showing the table heading and its old rows above it made the form
  // look like an expansion of the list and left two competing page titles.
  if (!readOnly && open) {
    return (
      <SettingForm
        key={open}
        task={taskId || task}
        existing={settings.find(setting => setting.id === open)}
        onDone={async () => { setOpen(""); await mutate(); }}
        onCancel={() => setOpen("")}
      />
    );
  }

  return (
    <SettingNavigation
      label="Saved settings" numbered={false} active={activeSetting} onSelect={setSelectedSetting}
      items={settings.map((setting, index) => {
        const level = setting.level || levelOf(setting.dataset, setting.base_model, setting.training_method);
        return { id: setting.id, label: setting.name || "Untitled setting",
          description: <span className="setting-autonomy-badge"><LevelBadge level={level} /></span>,
          accessory: index === 0 ? <Note to="/levels" size={13}>{LEVEL_BLURB[level] || "Autonomy level details."}</Note> : undefined,
        };
      })}
      action={!readOnly && <button type="button" onClick={() => setOpen("new")} className="launch-next"><Plus size={16} /> Add setting</button>}
    >
    <div className="settings-detail min-w-0 space-y-6">
      {settings.length === 0 && !open && (
        <div className="rounded-lg border border-dashed border-hair px-3 py-4 text-2xs text-slate-400">
          {readOnly
            ? "No setting recorded for this task yet."
            : "No setting recorded for this task yet, because nothing has been run. You can write one down now and run it from here."}
        </div>
      )}

      {settings.filter(setting => setting.id === activeSetting).map((s) => {
        const [training, validation] = dataRows(s, displayPath);
        const methodTitle = s.training_method === "gkd"
          ? `${s.training_method} · teacher ${String(s.method_config?.teacher_model || "missing")}`
          : s.training_method === "online_dpo"
          ? `${s.training_method} · reward ${String(s.method_config?.reward_model || "missing")}`
          : s.training_method || "Zevo decides";

        return (
          <div key={s.id} data-setting-section={s.id} tabIndex={-1} className="setting-detail-card min-w-0">
            <div className="setting-detail-header flex flex-wrap items-center justify-between gap-4 pb-4">
              <div className="flex min-w-0 flex-wrap items-center gap-2.5">
                <h5 className="creation-card-title">{s.name || "—"}</h5>
              </div>
              <div className="flex shrink-0 items-center gap-1.5">
                {onRun && (
                  <button
                    type="button"
                    onClick={() => onRun(s)}
                    disabled={busy}
                    title="Start a run with this setting"
                    className="launch-next launch-next-compact"
                  >
                    Launch run
                  </button>
                )}
                {!readOnly && (
                  <>
                    <button
                      type="button"
                      onClick={() => setOpen(s.id)}
                      title="Change this setting"
                      className="rounded-md p-1.5 text-slate-500 transition hover:bg-raised hover:text-brass-300"
                    >
                      <Pencil size={13} />
                    </button>
                    <button
                      type="button"
                      onClick={() => void remove(s)}
                      title="Remove this setting"
                      className="rounded-md p-1.5 text-slate-500 transition hover:bg-raised hover:text-coral-300"
                    >
                      <Trash2 size={13} />
                    </button>
                  </>
                )}
              </div>
            </div>

            <section className="setting-detail-section">
              <SettingValidationCard
                setting={s}
                row={validation}
                onOpenDataset={onOpenDataset}
              />

            </section>
            <details open className="setting-detail-section setting-detail-disclosure">
            <summary className="setting-detail-heading"><ChevronRight size={12} />Training</summary>
            <div className="grid min-w-0 gap-6 md:grid-cols-3">
              <SettingChoice label="Data" value={training.value} title={training.title} query={s.data_query}>
                <SettingDatasetValue row={training} onOpenDataset={onOpenDataset} />
              </SettingChoice>
              <SettingChoice
                label="Model"
                value={shortModel(s.base_model) || "Zevo decides"}
                title={s.base_model || "Zevo decides"}
                query={s.model_query}
                zevo={!s.base_model}
              />
              <SettingChoice
                label="Method"
                value={s.training_method || "Zevo decides"}
                title={methodTitle}
                query={s.method_query}
                zevo={!s.training_method}
              />
            </div>

            </details>
            <details open className="setting-detail-section setting-detail-disclosure">
              <summary className="setting-detail-heading"><ChevronRight size={12} />Limits</summary>
              <div className="grid grid-cols-3 gap-6">
                {[
                  ["iterations", s.iteration_budget ? String(s.iteration_budget) : "∞"],
                  ["budget", s.max_cost_usd ? `$${s.max_cost_usd}` : "∞"],
                  ["stop at", s.stop_threshold != null ? String(s.stop_threshold) : "not set"],
                ].map(([label, value]) => (
                  <div key={label} className="min-w-0 text-left">
                    <div className="font-mono text-2xs uppercase tracking-[0.1em] text-slate-500">{label}</div>
                    <div
                      className={`mt-1.5 truncate font-mono text-slate-100 ${
                        value === "∞" ? "text-base leading-none" : "text-xs leading-relaxed"
                      }`}
                      title={value}
                    >
                      {value}
                    </div>
                  </div>
                ))}
              </div>
            </details>
          </div>
        );
      })}


    </div>
    </SettingNavigation>
  );
}
/** Write a setting down before running it — the only way onto the list for a
 *  task nobody has run yet. */
function SettingForm({ task, existing, onDone, onCancel }: {
  task: string;
  /** The row being changed, or undefined to write a new one. Editing keeps the
   *  row's NAME: `s2` is what this task's runs are labelled by, and giving the
   *  same line of attack a new name after a typo fix orphans every reading. */
  existing?: TaskSettingDTO;
  onDone: () => void; onCancel: () => void;
}) {
  const [step, setStep] = useState("basics");
  const steps = ["basics", "validation", "train", "limits", "checklist"];
  const [v, setV] = useState({
    name: existing?.name ?? "",
    dataset: existing?.dataset ?? "",
    dataset_split: existing?.dataset_split ?? "",
    dataset_config: existing?.dataset_config ?? "",
    data_query: existing?.data_query ?? "",
    model_query: existing?.model_query ?? "",
    method_query: existing?.method_query ?? "",
    validation_sets: (existing?.validation_sets ?? []) as TaskTestSet[],
    base_model: existing?.base_model ?? "",
    training_method: existing?.training_method ?? "",
    teacher_model: String(existing?.method_config?.teacher_model ?? ""),
    reward_model: String(existing?.method_config?.reward_model ?? ""),
    use_peft: typeof existing?.method_config?.use_peft === "boolean" ? String(existing.method_config.use_peft) : "",
    iteration_budget: existing?.iteration_budget ? String(existing.iteration_budget) : "",
    max_cost_usd: existing?.max_cost_usd ? String(existing.max_cost_usd) : "",
    stop_threshold: existing?.stop_threshold != null ? String(existing.stop_threshold) : "",
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const put = (k: keyof typeof v) => (value: string) => setV((x) => ({ ...x, [k]: value }));
  const set = (k: keyof typeof v) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setV((x) => ({ ...x, [k]: e.target.value }));
  const cls = "w-full min-w-0 rounded border border-hair bg-canvas px-2 py-1 font-mono text-2xs text-slate-200 placeholder:text-slate-600 placeholder:opacity-100 focus:border-brass-500/50 focus:outline-none";
  const updateValidationSuite = (items: TaskTestSet[]) =>
    setV((x) => ({ ...x, validation_sets: items }));
  const useValidationSuite = () => updateValidationSuite([emptyScoringSet()]);
  const auxiliaryModelMissing =
    (v.training_method === "gkd" && !v.teacher_model.trim())
    || (v.training_method === "online_dpo" && !v.reward_model.trim());
  const validationSuiteGaps = v.validation_sets.length
    ? scoringSuiteMissing(v.validation_sets, "Validation") : [];

  const go = (next: string) => {
    if (next === "checklist") {
      if (!v.name.trim()) { setStep("basics"); return; }
      if (validationSuiteGaps.length) { setStep("validation"); return; }
      if (auxiliaryModelMissing) { setStep("train"); return; }
    }
    setStep(next);
  };

  async function submit() {
    setBusy(true);
    setError("");
    try {
      const threshold = v.stop_threshold.trim() ? Number(v.stop_threshold) : null;
      if (threshold != null && !Number.isFinite(threshold)) {
        throw new Error("Stop threshold must be a finite number.");
      }
      const base = `/tasks/${encodeURIComponent(task)}/settings`;
      const method_config: Record<string, unknown> = v.training_method === "gkd"
        ? { teacher_model: v.teacher_model.trim() }
        : v.training_method === "online_dpo"
        ? { reward_model: v.reward_model.trim() }
        : {};
      if (trainingMethodSupportsLora(v.training_method)) {
        method_config.use_peft = v.use_peft === "true";
      }
      await api(existing ? `${base}/${encodeURIComponent(existing.id)}` : base, {
        method: existing ? "PATCH" : "POST",
        body: JSON.stringify({
          name: v.name.trim(),
          dataset: v.dataset.trim(),
          dataset_split: v.dataset_split.trim(),
          dataset_config: v.dataset_config.trim(),
          data_query: v.data_query.trim(),
          model_query: v.model_query.trim(),
          method_query: v.method_query.trim(),
          validation_sets: normalizeScoringSuite(v.validation_sets),
          base_model: v.base_model.trim(),
          training_method: v.training_method.trim(),
          method_config,
          iteration_budget: Math.max(0, Number(v.iteration_budget) || 0),
          max_cost_usd: Math.max(0, Number(v.max_cost_usd) || 0),
          stop_threshold: threshold,
        }),
      });
      onDone();
    } catch (e) {
      setError(String((e as Error).message || e));
    } finally {
      setBusy(false);
    }
  }

  // A panel, not a row in the table above. The two data fields are file
  // pickers — the catalogue, the hub, or an upload — and none of those fits in
  // a table cell. Typing the path by hand was the only route the inline row
  // left, which meant a file already sitting in the catalogue had to be
  // transcribed, and a typo in it surfaced hours later as a failed run.
  return (
    <SettingNavigation label={existing ? "Edit setting" : "Add setting"} active={step} onSelect={go}
      top={<button type="button" onClick={onCancel} disabled={busy} className="launch-back">← Saved settings</button>}
      items={[
      { id: "basics", label: "Basic information", group: "Required", complete: !!v.name.trim() },
      { id: "validation", label: "Validation", group: "Optional", complete: !validationSuiteGaps.length },
      { id: "train", label: "Training", group: "Optional", complete: !auxiliaryModelMissing },
      { id: "limits", label: "Limits", group: "Optional", complete: true },
      { id: "checklist", label: "Checklist" },
    ]}>
    <div className="setting-form space-y-8">
      <section hidden={step !== "basics"} className="space-y-4">
      <label className="block">
        <span className="field-label mb-2 block">
          Setting name
        </span>
        {/* Named, not numbered. `sN` is only the default: it looks like a
            position in a list and is not one — names are never reused, so
            deleting s3 and s4 leaves s1, s2, s5 and the reader counting five.
            What this setting IS cannot be derived either: these three all pin
            the same model and method, and differ only in where the data came
            from. */}
        <input
          value={v.name}
          onChange={set("name")}
          placeholder="what to call this line of attack"
          spellCheck={false}
          className="w-full min-w-0 rounded border border-hair bg-canvas px-2 py-1 font-mono text-xs text-slate-100 placeholder:text-slate-600 placeholder:opacity-100 focus:border-brass-500/50 focus:outline-none"
        />
      </label>

      </section>
      <section hidden={step !== "validation"} className="creation-section-heading space-y-6">

      <div className="space-y-6">
        {v.validation_sets.length ? (
          <div className="min-w-0 self-start space-y-3">
            <ScoringSuiteEditor
              items={v.validation_sets}
              lane="Validation"
              flat
              onChange={updateValidationSuite}
            />
          </div>
        ) : (
          <div className="space-y-3 py-2">
            <button type="button" onClick={useValidationSuite} className="launch-add-set">
              <Plus size={16} /> Add Validation set
            </button>
          </div>
        )}

      </div>

      </section>
      <section hidden={step !== "train"} className="creation-section-heading space-y-6">

        <div className="space-y-3">
          <TrainingDataField
            value={v.dataset} label="Data" tag={false}
            onChange={put("dataset")}
            split={v.dataset_split}
            onSplit={put("dataset_split")}
            config={v.dataset_config}
            onConfig={put("dataset_config")}
            note="Examples used for training; blank lets Zevo acquire and prepare them"
          />
          <label className="block">
            <span className="field-label mb-1 block">Data query</span>
            <input
              className={cls}
              value={v.data_query}
              onChange={set("data_query")}
              placeholder="optional guidance for data discovery and preparation"
            />
          </label>
        </div>
      <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
        <label className="block">
          <span className="field-label mb-1 block">Base model</span>
          <input className={cls} value={v.base_model} onChange={set("base_model")} placeholder={MODEL_ID_HINT} />
        </label>
        <label className="block">
          <span className="field-label mb-1 block">Model query</span>
          <input
            className={cls}
            value={v.model_query}
            onChange={set("model_query")}
            placeholder="optional guidance; does not pin an exact model"
          />
        </label>
        <div className="block">
          <span className="field-label mb-1 block">Method</span>
          <ThemedSelect
            value={v.training_method}
            onChange={(value) => setV((x) => ({ ...x, training_method: value }))}
            options={TRAINING_METHOD_OPTIONS.map((value) => ({ value, label: value }))}
            placeholder="Optimization method used to train the model; blank lets Zevo choose"
            ariaLabel="Method"
            buttonClassName={cls}
          />
          {trainingMethodSupportsLora(v.training_method) && (
            <label className="mt-3 block">
              <span className="field-label mb-1 block">Use LoRA</span>
              <ThemedSelect
                value={v.use_peft || "false"}
                onChange={put("use_peft")}
                options={[
                  { value: "false", label: "No · full parameters" },
                  { value: "true", label: "Yes · LoRA adapter" },
                ]}
                placeholder="No · full parameters"
                ariaLabel="Use LoRA"
                buttonClassName={cls}
              />
            </label>
          )}
        </div>
        <label className="block">
          <span className="field-label mb-1 block">Method query</span>
          <input
            className={cls}
            value={v.method_query}
            onChange={set("method_query")}
            placeholder="optional guidance; does not pin an exact method"
          />
        </label>
        {v.training_method === "gkd" && (
          <label className="block lg:col-span-2">
            <span className="field-label mb-1 block">Teacher model</span>
            <input className={cls} value={v.teacher_model} onChange={set("teacher_model")} placeholder="Frozen GKD teacher: Hugging Face owner/model id" />
          </label>
        )}
        {v.training_method === "online_dpo" && (
          <label className="block lg:col-span-2">
            <span className="field-label mb-1 block">Reward model</span>
            <input className={cls} value={v.reward_model} onChange={set("reward_model")} placeholder="Online DPO reward model: Hugging Face owner/model id" />
          </label>
        )}
      </div>
      </section>
      <section hidden={step !== "limits"} className="creation-section-heading space-y-6">
        <div className="grid grid-cols-1 gap-6 sm:grid-cols-3">
        <label className="block">
          <span className="field-label mb-1 block">Iterations</span>
          <input className={cls} value={v.iteration_budget} onChange={set("iteration_budget")} placeholder="Maximum optimization rounds; blank is unlimited" />
        </label>
        <label className="block">
          <span className="field-label mb-1 block">Budget</span>
          <input className={cls} value={v.max_cost_usd} onChange={set("max_cost_usd")} placeholder="Maximum cost in USD; blank is unlimited" />
        </label>
        <label className="block">
          <span className="field-label mb-1 block">Stop threshold</span>
          <input className={cls} type="text" inputMode="decimal" value={v.stop_threshold} onChange={set("stop_threshold")} placeholder="Validation score on this Setting metric's own scale; blank disables it" />
        </label>
      </div>

      </section>

      <section hidden={step !== "checklist"}>
        <RunSummaryTable optionalValues={[]} requiredValues={[
            ["Setting name", v.name || "Not set"],
            ["Autonomy level", `Level ${levelOf(v.dataset, v.base_model, v.training_method).replace("L", "")}`],
            ["Validation", v.validation_sets.length ? v.validation_sets.map((item, index) => item.name || `Validation set ${index + 1}`).join(", ") : "Automatic · 20% per eligible Test set, minimum 200 rows"],
            ["Training data", v.dataset || "Zevo decides"],
            ["Data split", v.dataset_split || "Automatic"],
            ["Data configuration", v.dataset_config || "Automatic"],
            ["Data query", v.data_query || "Not specified"],
            ["Base model", v.base_model || "Zevo decides"],
            ["Model query", v.model_query || "Not specified"],
            ["Training method", v.training_method || "Zevo decides"],
            ["Method query", v.method_query || "Not specified"],
            ...(trainingMethodSupportsLora(v.training_method) ? [["LoRA", v.use_peft === "true" ? "Enabled" : "Disabled"]] : []),
            ...(v.training_method === "gkd" ? [["Teacher model", v.teacher_model || "Not set"]] : []),
            ...(v.training_method === "online_dpo" ? [["Reward model", v.reward_model || "Not set"]] : []),
            ["Iterations", v.iteration_budget || "Unlimited"],
            ["Budget", v.max_cost_usd ? `$${v.max_cost_usd}` : "Unlimited"],
            ["Stop threshold", v.stop_threshold || "Not set"],
          ].map(([name, value]) => ({ name, value }))} />
      </section>

      {/* Detailed prompt, loss, and inference pins are deliberately not a
          generic Setting form. They are entered under their consuming Agent
          in Launch Run → Customized → Agent Configuration. */}

      {error && <p role="alert" className="text-sm text-coral-300">{error}</p>}
      {step === "checklist" && (!v.name.trim() || validationSuiteGaps.length > 0 || auxiliaryModelMissing) && (
        <p className="text-sm text-coral-300" role="status">
          Complete before saving: {[
            !v.name.trim() ? "setting name in Basic information" : "",
            validationSuiteGaps.length ? "fields in Validation" : "",
            auxiliaryModelMissing ? "auxiliary model in Training" : "",
          ].filter(Boolean).join("; ")}.
        </p>
      )}
      <div className="creation-actions">
        <button type="button" onClick={() => step === "basics" ? onCancel() : setStep(steps[steps.indexOf(step) - 1])} disabled={busy} className="launch-back">{step === "basics" ? "Cancel" : "← Back"}</button>
        {step !== "checklist" ? <button type="button" onClick={() => go(steps[steps.indexOf(step) + 1])} className="launch-next">Continue →</button> : <button
          type="button"
          onClick={() => void submit()}
          disabled={busy || !v.name.trim() || validationSuiteGaps.length > 0 || auxiliaryModelMissing}
          title={
            !v.name.trim()
              ? "Name it first"
              : validationSuiteGaps.length
              ? `Complete the Validation suite: ${validationSuiteGaps.join(", ")}`
              : auxiliaryModelMissing
              ? `${v.training_method} needs its Hugging Face auxiliary model id`
              : ""
          }
          className="launch-next"
        >
          {busy ? "Saving…" : "Save setting"}
        </button>}

      </div>
    </div>
    </SettingNavigation>
  );
}
