import type { EnhancementPort } from '../../services/StructureRepairService';
import type { ReparseDocumentStructureResponse, TocHint } from '../../types/api';
import { capacityMessage, isCapacityRejection } from './capacity';
import { cleanupMessage } from './outcome';
import { initial, validConfirmation, acceptedOperation, type Operation } from './model';

export interface EnhancementCallbacks {
  onClose: () => void;
  onCommitted: (name: string, signal?: AbortSignal) => Promise<void>;
  onPrepareLayout: (name: string, signal?: AbortSignal) => Promise<void>;
  onStructureChanged: (name: string) => void;
  onTitlesChanged: (name: string, signal?: AbortSignal) => Promise<void>;
  onReadingReady?: (name: string, contentChanged: boolean, signal?: AbortSignal) => Promise<void>;
}

/** Mounted feature owner. Operations outlive an individual open/document observation. */
export class EnhancementController {
  private snapshot: { state: Operation; now: number };
  private listeners = new Set<() => void>();
  private operations = new Map<string, Operation>();
  private busy = new Set<string>();
  private generation = 0;
  private request: AbortController | null = null;
  private attached = false;
  private current = { open: false, docName: '', tocHint: 'auto' as TocHint };
  constructor(private readonly service: EnhancementPort, private callbacks: EnhancementCallbacks,
    private readonly clock: () => number = Date.now) {
    this.snapshot = { state: { ...initial }, now: clock() };
  }
  getSnapshot = () => this.snapshot;
  subscribe = (listener: () => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  private emit() { this.listeners.forEach(listener => listener()); }
  private setState(state: Operation) { this.snapshot = { state, now: this.clock() }; this.emit(); }
  updateCallbacks(callbacks: EnhancementCallbacks) { this.callbacks = callbacks; }
  tick() { if (this.attached && this.current.open) { this.snapshot = { ...this.snapshot, now: this.clock() }; this.emit(); } }
  private active(name: string) { return this.attached && this.current.open && this.current.docName === name; }
  attach(open: boolean, docName: string, tocHint: TocHint) {
    this.detach();
    this.current = { open, docName, tocHint };
    this.attached = true;
    const previous = this.operations.get(docName);
    if (!open) return this.check(false, false);
    if (previous && previous.phase !== 'confirm' && previous.phase !== 'failed') {
      this.setState(previous);
      if (previous.phase === 'unknown') return this.check(Boolean(previous.data));
      return Promise.resolve();
    }
    return this.check(Boolean(previous?.data));
  }
  detach() {
    ++this.generation;
    this.request?.abort(); this.request = null;
    const name = this.current.docName, pending = this.operations.get(name);
    this.attached = false;
    if (pending?.phase === 'pending') {
      this.operations.set(name, { ...pending, phase: 'unknown', message: 'The server may still be working. Check stored state before continuing.' });
    } else if (pending?.phase === 'preparing') {
      this.operations.set(name, { ...pending, phase: 'reload', message: 'Changes are saved. Resume reading refresh when you return.' });
    }
    this.busy.delete(name);
  }
  private publish(name: string, value: Operation) {
    this.operations.set(name, value);
    if (this.active(name)) this.setState(value);
  }

  private accept(name: string, operation: Operation, result: Partial<ReparseDocumentStructureResponse>) {
    const next = acceptedOperation(name, operation, result, Boolean(this.callbacks.onReadingReady));
    if (!next) return false;
    this.publish(name, next);
    return true;
  }

  async check(reconcile = false, preflight = true) {
    const name = this.current.docName;
    if (!this.attached || !name.trim() || this.busy.has(name) || (preflight && !this.active(name))) return;
    const id = ++this.generation;
    const previous = this.operations.get(name);
    const controller = new AbortController();
    this.request?.abort();
    this.request = controller;
    this.setState({ ...initial, data: previous?.data || null });
    const hint = this.current.tocHint;
    let recover = false;
    try {
      await Promise.resolve();
      if (this.generation !== id || controller.signal.aborted || !this.attached) return;
      const activity = await this.service.enhancementActivity(name, controller.signal);
      if (this.generation !== id) return;
      if (activity === "running") {
        this.publish(name, { ...(previous || initial), phase: "unknown",
          message: "Document processing is still running. Check again shortly." });
        return;
      }
      if (!preflight) return;
      if (reconcile && previous?.submitted && previous.data?.confirmation_token) {
        const response = await this.service.enhancementResult(name, previous.hint,
          previous.data.confirmation_token, controller.signal, previous.data.ocr_cleanup?.enabled === true);
        if (this.generation !== id) return;
        if (response.status === "completed" && response.result && this.accept(name, previous, response.result)) recover = true;
        else if (response.status === "not_started" || (response.status === "failed" && response.retryable === true)) {
          this.publish(name, { ...previous, phase: "retry", message: "The operation can be retried. Existing data is retained." });
        } else if (response.status === "failed" && response.retryable === false) {
          this.publish(name, { ...previous, phase: "failed", message: "Enhancement was not applied. Check again before confirming a new attempt." });
        } else if (response.status === "running") {
          this.publish(name, { ...previous, phase: "unknown", message: "Smart structuring is still running. Check again shortly." });
        } else {
          // No live work remains. New consent is for current source, not a replay of the old token.
          const data = await this.service.preflightEnhancement(name, hint, controller.signal);
          if (this.generation === id) this.publish(name, { phase: "confirm", data, hint, message: "" });
        }
      } else {
        const data = await this.service.preflightEnhancement(name, hint, controller.signal);
        if (this.generation === id) this.publish(name, { phase: "confirm", data, hint, message: "" });
      }
    } catch {
      const submitted = reconcile && previous?.submitted;
      if (this.generation === id) this.publish(name, { ...(previous || initial), phase: submitted ? "unknown" : "failed",
        message: submitted ? "Stored state could not be checked. The earlier outcome remains unknown."
          : "Could not check readiness. Check your connection and try again. No changes were made." });
    }
    if (recover && this.active(name)) await this.reload(name);
  }
  async reload(name = this.current.docName) {
    let operation = this.operations.get(name);
    if (this.busy.has(name) || !operation?.change || operation.phase !== "reload" || !this.active(name)) return;
    this.busy.add(name);
    this.request?.abort();
    const controller = new AbortController();
    this.request = controller;
    const id = ++this.generation;
    const live = () => this.generation === id && !controller.signal.aborted && this.active(name);
    const progress = () => { if (live()) this.publish(name, operation!); };
    try {
      operation = { ...operation, phase: "preparing" };
      progress();
      if (operation.change === "structure_changed") {
        if (!operation.localCleared) {
          this.callbacks.onStructureChanged(name);
          operation = { ...operation, localCleared: true };
          progress();
        }
        if (!live()) return;
        if (!operation.layoutPrepared) {
          await this.callbacks.onPrepareLayout(name, controller.signal);
          if (!live()) return;
          operation = { ...operation, layoutPrepared: true, message: "Structure saved. Loading reading layout..." };
          progress();
        }
      }
      if (!live()) return;
      if (operation.result?.phase && operation.change !== "structure_changed" && !operation.contentReloaded) {
        if (!this.active(name)) throw new Error("Document changed.");
        if (!this.callbacks.onReadingReady && operation.result.cleanup?.reading_content_changed) throw new Error("Reading refresh unavailable.");
        await this.callbacks.onReadingReady?.(name, operation.result.cleanup?.reading_content_changed === true, controller.signal);
        if (!live()) return;
        operation = { ...operation, contentReloaded: true };
        progress();
      }
      if (operation.change === "titles_only") await this.callbacks.onTitlesChanged(name, controller.signal);
      else if (operation.change === "structure_changed") await this.callbacks.onCommitted(name, controller.signal);
      if (!live()) return;
      if (operation.result?.phase) {
        this.publish(name, { ...operation, phase: "done", message:
          `${operation.change === "unchanged" ? "No structure changes." : operation.change === "titles_only" ? "Titles updated." : "Structure saved."} ${cleanupMessage(operation.result.cleanup)}${operation.result.review_required ? " Some extracted text still needs review." : ""}` });
        return;
      }
      this.operations.delete(name);
      if (this.active(name)) this.callbacks.onClose();
    } catch {
      if (live()) this.publish(name, { ...operation, phase: "reload", message: operation.result?.phase
        ? "Changes saved, but reading refresh failed. Retry the refresh; smart structuring will not run again."
        : operation.change === "titles_only"
        ? "Titles saved, but label refresh failed. Retry to refresh them; your interactions and drafts are retained."
        : `Structure saved, but reading ${operation.layoutPrepared ? "reload" : "preparation"} failed. Retry to resume reading.` });
    } finally { if (this.generation === id) this.busy.delete(name); }
  }
  async submit() {
    const state = this.snapshot.state;
    const data = state.data;
    const valid = validConfirmation(data, this.clock());
    const name = this.current.docName;
    const resume = state.phase === "resume";
    if (!this.active(name) || this.busy.has(name) || !["confirm", "retry", "resume"].includes(state.phase) || !data?.confirmation_token
        || (!resume && (!valid || !data.expires_at || data.expires_at * 1000 <= this.clock()))) return;
    this.busy.add(name);
    const operation = { ...state, data, submitted: true };
    this.publish(name, { ...operation, phase: "pending", message: resume ? "Finishing reading layout..."
      : data.ocr_cleanup?.enabled ? "Structuring, checking OCR cleanup, and preparing reading..." : "Enhancing structure..." });
    const controller = new AbortController();
    this.request?.abort();
    this.request = controller;
    const id = ++this.generation;
    const live = () => this.generation === id && !controller.signal.aborted && this.active(name);
    let accepted = false;
    try {
      const result = await this.service.enhance(name, operation.hint, data.confirmation_token, controller.signal,
        data.ocr_cleanup?.enabled === true);
      if (!live()) return;
      if (result.ok && this.accept(name, operation, result.payload)) accepted = true;
      else if (resume) {
        this.publish(name, { ...operation, phase: "unknown", message: "Changes were already saved, but reading recovery could not be confirmed. Check stored state before continuing." });
      }
      else if (isCapacityRejection(result.status, result.payload.detail, result.payload.capacity)) {
        this.publish(name, { ...operation, phase: "failed", data: { ...data, capacity: result.payload.capacity,
          execution_available: false, confirmation_token: null },
          message: `${capacityMessage(result.payload.capacity)} No changes were made. Check again before confirming.` });
      } else if (["enhancement_in_progress", "enhancement_outcome_unknown", "enhancement_execution_failed"].includes(result.payload.detail || "")) {
        this.publish(name, { ...operation, phase: "unknown", message: "Check stored state before retrying this operation." });
      } else if (result.payload.success === false && result.payload.doc_name === name && result.payload.retryable === true) {
        this.publish(name, { ...operation, phase: "retry", message: "The service was temporarily unavailable. Retry smart structuring; existing data is retained." });
      } else if (result.status === 409 || result.status === 422
          || (result.payload.success === false && result.payload.doc_name === name && result.payload.retryable === false)) {
        this.publish(name, { ...operation, phase: "failed", message: "Enhancement was not applied. Existing data is retained. Check again before confirming." });
      } else this.publish(name, { ...operation, phase: "unknown", message: "The server did not confirm the outcome. Check stored state before any retry." });
    } catch {
      if (live()) this.publish(name, { ...operation, phase: "unknown", message: "Connection lost or timed out. The server may still be working. Existing local data is retained." });
    } finally { if (this.generation === id) this.busy.delete(name); }
    if (accepted && live()) await this.reload(name);
  }

  close() {
    const state = this.snapshot.state;
    if (["done", "failed", "confirm"].includes(state.phase)) this.operations.delete(this.current.docName);
    this.detach();
    this.callbacks.onClose();
  }
}
