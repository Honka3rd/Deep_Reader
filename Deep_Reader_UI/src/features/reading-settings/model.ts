import type { BookApply, BookPreferences, LearningSelection, ModeSelection, ProficiencyScheme, ReadingOptions } from "../../services/ReadingPreferencesService";

export interface SettingsDraft { mode: string; override: string | null; learning: LearningSelection | null; candidateLanguage?: string | null }
export interface SettingsContext { book: BookPreferences; options: ReadingOptions }
export function initialDraft(book: BookPreferences, mode = book.active_mode): SettingsDraft {
  return { mode, override: book.source_language_override,
    learning: book.saved_settings.find(s => s.mode_id === "language_learning")?.selection ?? null };
}
export function sourceLanguage(draft: SettingsDraft, book: BookPreferences) {
  // An overridden response does not expose the hidden profile language.
  return draft.override ?? (book.source_origin === "profile" ? book.source_language : null);
}
export function needsProfileCheck(draft: SettingsDraft, book: BookPreferences) {
  return draft.override === null && book.source_origin === "override";
}
// A candidate is a form value only. It never replaces the resolved source above.
export function learningLanguage(draft: SettingsDraft, book: BookPreferences) {
  return sourceLanguage(draft, book) ?? (needsProfileCheck(draft, book)
    ? draft.candidateLanguage ?? draft.learning?.language_code ?? null : null);
}
export function withSource(draft: SettingsDraft, override: string | null): SettingsDraft {
  return { ...draft, override }; // Preserve the draft; never rebind its level to another language.
}
export function withCandidateLanguage(draft: SettingsDraft, language: string | null): SettingsDraft {
  return { ...draft, candidateLanguage: language, learning: draft.learning?.language_code === language ? draft.learning : null };
}
export function schemeFor(draft: SettingsDraft, context: SettingsContext): ProficiencyScheme | undefined {
  return context.options.proficiency_schemes.find(s => s.language_code === learningLanguage(draft, context.book));
}
export function languageLabel(code: string): string {
  try { return `${new Intl.DisplayNames(["en"], { type: "language" }).of(code) || code} (${code})`; }
  catch { return code; }
}
export function learningProblems(draft: SettingsDraft, { book, options }: SettingsContext): string[] {
  const problems: string[] = [];
  const source = sourceLanguage(draft, book), native = book.workspace.native_language;
  if (!native || !options.language_codes.includes(native)) problems.push("Set a supported native language in Workspace preferences.");
  if ((!source && !needsProfileCheck(draft, book)) || (source && !options.language_codes.includes(source)))
    problems.push("Choose the book’s original language. The saved profile has no supported language.");
  if (source && source === native) problems.push("Language learning is unavailable because the original language matches your native language.");
  const language = learningLanguage(draft, book);
  if (!source && language && language === native) problems.push("Choose a learning language different from your native language. The server will check the saved profile.");
  const scheme = schemeFor(draft, { book, options }), value = draft.learning;
  if (!language || !options.language_codes.includes(language) || !scheme || !value
    || value.mode_id !== "language_learning" || value.version !== "1" || value.language_code !== language || value.scheme_id !== scheme.scheme_id
    || value.scheme_version !== scheme.version || !scheme.levels.some(l => l.level_id === value.level_id)) problems.push("Choose your reading level for this book’s original language.");
  return problems;
}
export function selectedLevel(draft: SettingsDraft, context: SettingsContext) {
  const scheme = schemeFor(draft, context), value = draft.learning;
  return scheme && value?.language_code === scheme.language_code && value.scheme_id === scheme.scheme_id && value.scheme_version === scheme.version
    && scheme.levels.some(l => l.level_id === value.level_id) ? value.level_id : "";
}
export function withLevel(draft: SettingsDraft, context: SettingsContext, level: string): SettingsDraft {
  const scheme = schemeFor(draft, context);
  return { ...draft, learning: scheme && scheme.levels.some(l => l.level_id === level) ? {
    mode_id: "language_learning", version: "1", language_code: scheme.language_code,
    scheme_id: scheme.scheme_id, scheme_version: scheme.version, level_id: level,
  } : null };
}
function sameLearning(left: LearningSelection | null, right: LearningSelection | null) {
  if (!left || !right) return left === right;
  return left.mode_id === right.mode_id && left.version === right.version && left.language_code === right.language_code
    && left.scheme_id === right.scheme_id && left.scheme_version === right.scheme_version && left.level_id === right.level_id;
}
export function draftChanged(draft: SettingsDraft, book: BookPreferences) {
  const initial = initialDraft(book);
  return draft.mode !== initial.mode || draft.override !== initial.override
    || (draft.mode === "language_learning" && (!sameLearning(draft.learning, initial.learning)
      || (needsProfileCheck(draft, book) && draft.candidateLanguage !== undefined && draft.candidateLanguage !== initial.learning?.language_code)));
}
export interface SettingsFeaturePolicy {
  version: string;
  problems(draft: SettingsDraft, context: SettingsContext): string[];
  selection(draft: SettingsDraft): ModeSelection;
}

// These server reasons can be resolved by the form fields before applying. Other
// Unknown policy remains blocking. The API has verified canonical book existence;
// explicit CAS apply can reactivate preferences after same-name reimport.
const editableReasons = new Set(["profile_missing", "profile_invalid", "profile_unavailable", "source_language_required", "source_language_invalid",
  "native_language_required", "native_language_invalid", "same_language", "proficiency_required", "proficiency_language_mismatch", "proficiency_invalid", "settings_unsupported"]);
export function serverBlockers(book: BookPreferences, mode: string): string[] {
  const reasons = book.modes.find(m => m.mode_id === mode)?.reasons ?? [];
  return reasons.filter(r => r.code !== "book_deleted" && (mode !== "language_learning" || !editableReasons.has(r.code))).map(r => r.message);
}

export const settingsPolicies: Readonly<Record<string, SettingsFeaturePolicy>> = {
  normal: { version: "1", problems: () => [], selection: () => ({ mode_id: "normal", version: "1" }) },
  language_learning: { version: "1", problems: learningProblems,
    selection: draft => { if (!draft.learning) throw new Error("Missing learning selection"); return draft.learning; } },
};
export function policyFor(draft: SettingsDraft, book: BookPreferences) {
  const mode = book.modes.find(m => m.mode_id === draft.mode), policy = settingsPolicies[draft.mode];
  return mode && policy?.version === mode.settings_version ? policy : undefined;
}
export function draftProblems(draft: SettingsDraft, context: SettingsContext): string[] {
  const policy = policyFor(draft, context.book);
  return policy ? [...policy.problems(draft, context), ...serverBlockers(context.book, draft.mode),
    ...(draft.override && !context.options.language_codes.includes(draft.override) ? ["Choose a supported original language."] : [])]
    : ["This mode is not supported by this client. Saved settings are preserved."];
}
export function bookApplyCommand(draft: SettingsDraft, context: SettingsContext): Omit<BookApply, "mutation_id"> {
  if (draftProblems(draft, context).length) throw new Error("Invalid preference draft");
  return { doc_name: context.book.doc_name, expected_revision: context.book.revision,
    expected_workspace_revision: context.book.workspace.revision, selection: policyFor(draft, context.book)!.selection(draft),
    source_language_override: draft.override };
}
export function matchesAppliedDraft(draft: SettingsDraft, previous: BookPreferences, applied: BookPreferences) {
  // Candidate-only form state is not a saved setting; the response resolves the source.
  return applied.effective_mode === draft.mode
    && !draftChanged({ ...draft, candidateLanguage: undefined }, applied) && applied.revision >= previous.revision;
}
