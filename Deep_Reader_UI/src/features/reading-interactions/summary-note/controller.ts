import type { SummaryNotePort, SummaryResponse } from "../../../services/SummaryNoteService";
import { readOrGenerate, validateInteractionResponse } from "../activation";
import type { InteractionGenerationTasks } from "../generation-tasks";
import { initialSummaryNoteState, summaryNotePresentation } from "./model";
import type { SummaryNoteSelection, SummaryNoteState } from "./model";

/** One visible document/target observer; generation remains owned by the App session. */
export class SummaryNoteController {
  private state = initialSummaryNoteState();
  private listeners = new Set<() => void>();
  private request: AbortController | null = null;
  private mutation: { text: string; revision: number; id: string } | null = null;
  private active = false;
  readonly selection: SummaryNoteSelection;

  constructor(selection: SummaryNoteSelection, private readonly service: SummaryNotePort,
    private readonly generationTasks: InteractionGenerationTasks,
    private readonly createMutationId: () => string) {
    this.selection = { ...selection, target: { ...selection.target }, breadcrumb: [...selection.breadcrumb] };
  }
  getSnapshot = () => this.state;
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };
  private update(patch: Partial<SummaryNoteState>) {
    this.state = { ...this.state, ...patch };
    this.listeners.forEach(listener => listener());
  }
  get dirty() { return summaryNotePresentation(this.selection.kind, this.state).dirty; }
  activate() {
    if (this.active) return Promise.resolve();
    this.active = true;
    return this.execute(this.selection.kind === "summary" ? "open" : "read");
  }
  deactivate() {
    this.active = false;
    this.request?.abort();
    this.request = null;
    this.update({ busy: false });
    // Do not dispose generationTasks: closing an observer is not source invalidation.
  }
  edit(text: string) { if (this.active && !this.state.busy) this.update({ draft: text }); }
  tryClose(discardConfirmed: boolean) {
    if (this.dirty && !discardConfirmed) return false;
    this.deactivate();
    return true;
  }
  deleteNote(confirmed: boolean) { return confirmed ? this.execute("delete") : Promise.resolve(); }
  retrySummary() {
    return this.execute(summaryNotePresentation(this.selection.kind, this.state).canRefreshSummary
      ? "refresh" : "open", true);
  }
  async execute(operation: "open" | "read" | "generate" | "refresh" | "save" | "delete", retryGeneration = false) {
    if (!this.active) return;
    const selection = this.selection;
    const { note, draft } = this.state;
    if (this.request && !this.request.signal.aborted) return;
    this.request?.abort();
    const controller = new AbortController();
    this.request = controller;
    const sourceEpoch = this.generationTasks.sourceEpoch(selection.target.doc_name);
    const isCurrent = () => this.active && !controller.signal.aborted && this.request === controller
      && (selection.kind !== "summary" || this.generationTasks.sourceEpoch(selection.target.doc_name) === sourceEpoch);
    this.update({ busy: true, error: "" });
    try {
      // Allow Strict Mode's setup/cleanup replay to cancel before any HTTP dispatch.
      await Promise.resolve();
      if (!isCurrent()) return;
      if (selection.kind === "summary") {
        const target = selection.target;
        const taskKey = JSON.stringify(["summary", target.doc_name, target.target_type,
          target.chapter_id, target.section_id, target.task_unit_id, target.content_block_id]);
        const generate = (action: "generate" | "refresh") => this.generationTasks.start(target.doc_name, taskKey, async signal =>
          validateInteractionResponse(await this.service.summary(target, action, signal), target, "summary"));
        const pending = this.generationTasks.find<SummaryResponse>(target.doc_name, taskKey, retryGeneration);
        const result = await (pending ?? (operation === "open"
          ? readOrGenerate({ target: selection.target, interactionType: "summary", retryGeneration,
            read: () => this.service.summary(selection.target, "read", controller.signal),
            generate: () => generate("generate"),
            isCurrent,
            onGenerating: () => {},
          })
          : operation === "read" ? this.service.summary(target, "read", controller.signal)
            : generate(operation === "refresh" ? "refresh" : "generate")));
        if (!result || !isCurrent()) return;
        if (result.envelope.status === "completed" || operation === "read" || operation === "open") this.update({ summary: result });
        if (!["completed", "not_generated"].includes(result.envelope.status)) {
          this.update({ error: result.envelope.reason === "summary_model_capacity_exceeded"
            ? "This text exceeds the model's capacity. Choose a smaller section."
            : result.envelope.status === "insufficient_content" ? "There is not enough readable content to summarize."
            : result.envelope.status === "stale_target" ? "The source has changed. Refresh the summary."
            : "Summary generation failed. Your saved summary is unchanged. Please retry." });
        }
      } else {
        const revision = note?.note?.revision ?? 0;
        if (operation === "save" && (!this.mutation || this.mutation.text !== draft || this.mutation.revision !== revision)) {
          this.mutation = { text: draft, revision, id: this.createMutationId() };
        }
        const fields = operation === "read" ? {} : {
          expected_revision: revision, target_token: note?.target_token,
          ...(operation === "save" ? { text: draft, mutation_id: this.mutation!.id } : {}),
        };
        const result = await this.service.note(selection.target, operation as "read" | "save" | "delete", fields, controller.signal);
        if (!isCurrent()) return;
        this.update({ note: result, draft: result.note?.text || "" }); this.mutation = null;
      }
    } catch (failure) {
      if (!isCurrent()) return;
      const message = failure instanceof Error ? failure.message : "";
      this.update({ error: message.includes("conflict") ? "This note was changed elsewhere. Your draft is kept; reopen to load the latest version."
        : message.includes("stale") ? "The document changed. Your draft is kept; reopen the current target."
        : "The request failed. Your draft and saved content are unchanged. Please retry." });
    } finally {
      if (isCurrent()) {
        this.request = null;
        this.update({ busy: false });
      }
    }
  }

}
