import type { EnhancementPreflightResponse, ReparseDocumentStructureResponse, TocHint } from '../../types/api';
import { cleanupConsentValid, cleanupMessage, confirmedChange, type EnhancementChange } from './outcome';
export type Phase = "checking" | "confirm" | "pending" | "preparing" | "failed" | "unknown" | "reload" | "resume" | "retry" | "done";
export type Operation = { phase: Phase; data: EnhancementPreflightResponse | null; message: string;
  hint: TocHint; change?: EnhancementChange; layoutPrepared?: boolean; localCleared?: boolean;
  result?: Partial<ReparseDocumentStructureResponse>; contentReloaded?: boolean; submitted?: boolean };
export const initial: Operation = { phase: "checking", data: null, message: "", hint: "auto" };


export function validConfirmation(data: EnhancementPreflightResponse | null, now: number) {
  return data?.ready === true && data.execution_available === true
    && data.capacity?.status === "fits" && data.capacity.full_source === true
    && data.cleanup_scope === "all_document_interactions_and_local_drafts"
    && data.cleanup_condition === "structure_changed_only"
    && cleanupConsentValid(data)
    && Boolean(data.confirmation_token) && data.expires_at !== null && data.expires_at * 1000 > now;
}

export function acceptedOperation(name: string, operation: Operation, result: Partial<ReparseDocumentStructureResponse>, hasReadingReady: boolean): Operation | null {
    const change = confirmedChange(result, name);
    if (!change || (operation.data?.ocr_cleanup?.enabled && !result.phase)) return null;
    if (result.phase) {
      const superseded = result.phase === "superseded";
      const needsReload = !superseded && (change !== "unchanged" || result.cleanup?.reading_content_changed === true || hasReadingReady);
      const phase = superseded ? "done" : result.phase === "layout" ? "resume" : needsReload ? "reload" : "done";
      const message = superseded ? "This result belongs to an earlier reading version. Current content and edits are retained."
        : result.phase === "layout" ? "Changes are saved. Reading layout still needs to finish. Resume without repeating smart structuring."
        : `${change === "unchanged" ? "No structure changes." : change === "titles_only" ? "Titles updated." : "Structure saved."} ${cleanupMessage(result.cleanup)}${result.review_required ? " Some extracted text still needs review." : ""}`;
      return { ...operation, change, result, phase, message, layoutPrepared: result.phase === "complete" };
    }
    return { ...operation, change, phase: change === "unchanged" ? "done" : "reload",
      message: change === "unchanged" ? "No structure changes. Your interactions and drafts are retained."
        : change === "titles_only" ? "Titles updated. Your interactions and drafts are retained." : "Structure saved. Preparing reading layout..." };
  }
