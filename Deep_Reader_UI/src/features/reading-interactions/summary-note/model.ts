import type { ReadingInteractionTargetRequest } from "../../../types/api";
import type { NoteResponse, SummaryResponse } from "../../../services/SummaryNoteService";

export interface SummaryNoteSelection {
  kind: "summary" | "note";
  target: ReadingInteractionTargetRequest;
  breadcrumb: string[];
}
export interface SummaryNoteState {
  summary: SummaryResponse | null;
  note: NoteResponse | null;
  draft: string;
  busy: boolean;
  error: string;
}
export const initialSummaryNoteState = (): SummaryNoteState => ({
  summary: null, note: null, draft: "", busy: false, error: "",
});
export function summaryNoteIdentity(selection: SummaryNoteSelection) {
  return JSON.stringify([selection.kind, selection.target]);
}
export function summaryNotePresentation(kind: SummaryNoteSelection["kind"], state: SummaryNoteState) {
  return {
    dirty: kind === "note" && state.draft !== (state.note?.note?.text || ""),
    canRefreshSummary: Boolean(state.summary?.payload) || state.summary?.envelope.status === "stale_target",
    count: Array.from(state.draft).length,
    limit: state.note?.max_chars ?? 10000,
  };
}
