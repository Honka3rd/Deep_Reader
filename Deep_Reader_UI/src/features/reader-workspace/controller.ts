import type { DocumentTaskLayout } from '../../types/api';
import { documentName, initialWorkspace, readerPath, type WorkspaceState } from './model';

export interface LayoutReadPort {
  fetchTaskLayout(name: string, options?: { signal?: AbortSignal; includeAnchorPageEvidence?: boolean }): Promise<DocumentTaskLayout>;
}
export interface WorkspaceEffects {
  confirmNavigation: () => boolean;
  resetPresentation: (name: string) => void;
  navigate: (path: string, replace: boolean) => void;
  notifyError: (message: string) => void;
  recordRecent: (name: string) => void;
  managedOpened: () => void;
}
export type WorkspaceStamp = Readonly<{ docName: string; generation: number }>;
export type LayoutRequest = WorkspaceStamp & Readonly<{ signal: AbortSignal }>;
export type RefreshPurpose = 'reload' | 'titles' | 'anchors' | 'content';

/** Owns requested document identity and every adoption of its layout; no backend mutations. */
export class ReaderWorkspaceController {
  private state = initialWorkspace();
  private generation = 0;
  private attached = false;
  private request: AbortController | null = null;
  private removeExternalAbort: (() => void) | null = null;
  private listeners = new Set<() => void>();
  constructor(private readonly port: LayoutReadPort, private effects: WorkspaceEffects) {}
  getSnapshot = () => this.state;
  subscribe = (listener: () => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  updateEffects(effects: WorkspaceEffects) { this.effects = effects; }
  attach() { this.attached = true; }
  detach() { this.attached = false; this.cancel(); }
  get currentName() { return this.state.docName; }
  get scope() { return this.state.layoutUsable && this.state.layout ? { docName: this.state.docName, layout: this.state.layout } : null; }
  capture(): WorkspaceStamp { return Object.freeze({ docName: this.currentName, generation: this.generation }); }
  isCurrent(stamp: WorkspaceStamp) { return this.attached && stamp.generation === this.generation && stamp.docName === this.currentName; }
  isLayoutCurrent(name: string, layout: DocumentTaskLayout | null) {
    return this.attached && this.state.layoutUsable && name === this.currentName && this.state.layout === layout;
  }
  private publish(patch: Partial<WorkspaceState>) {
    this.state = Object.freeze({ ...this.state, ...patch });
    this.listeners.forEach(listener => listener());
  }
  private cancel() { ++this.generation; this.request?.abort(); this.request = null; this.removeExternalAbort?.(); this.removeExternalAbort = null; }
  private begin(name: string, external?: AbortSignal): LayoutRequest {
    this.cancel(); const controller = new AbortController(); this.request = controller;
    if (external) {
      const abort = () => controller.abort(); external.addEventListener('abort', abort, { once: true });
      this.removeExternalAbort = () => external.removeEventListener('abort', abort);
      if (external.aborted) controller.abort();
    }
    return Object.freeze({ docName: name, generation: this.generation, signal: controller.signal });
  }
  private live(ticket: LayoutRequest) { return this.attached && ticket.generation === this.generation && !ticket.signal.aborted; }
  private finish(ticket: WorkspaceStamp) {
    if (ticket.generation !== this.generation) return;
    this.request = null; this.removeExternalAbort?.(); this.removeExternalAbort = null;
  }
  private allowed(restoreRoute: boolean) {
    if (this.effects.confirmNavigation()) return true;
    if (restoreRoute) this.effects.navigate(readerPath(this.currentName), true);
    return false;
  }
  private startDocument(name: string) {
    this.publish({docName:name,layout:null,layoutUsable:false,status:'loading',error:''});
    this.effects.resetPresentation(name);
  }
  adopt(ticket: LayoutRequest, layout: DocumentTaskLayout) {
    if (!this.live(ticket) || this.currentName !== ticket.docName) return false;
    // document_id is an optional opaque backend ID, not necessarily the requested filename.
    this.publish({layout,layoutUsable:true,status:'success',error:''});
    return true;
  }
  adoptPrepared(ticket: LayoutRequest, layout: DocumentTaskLayout) {
    const accepted = this.adopt(ticket, layout); this.finish(ticket); return accepted;
  }
  private async readOpen(ticket: LayoutRequest, validated?: DocumentTaskLayout) {
    try {
      await Promise.resolve();
      if (!this.live(ticket)) return false;
      const layout = validated ?? await this.port.fetchTaskLayout(ticket.docName, { signal: ticket.signal });
      if (!this.adopt(ticket, layout)) return false;
      if (this.live(ticket)) this.effects.recordRecent(ticket.docName);
      return true;
    } catch (error) {
      if (!this.live(ticket)) return false;
      const message = error instanceof Error ? error.message : String(error);
      this.publish({status:'error',error:message});
      if (this.live(ticket)) this.effects.notifyError(message);
      return false;
    } finally { this.finish(ticket); }
  }
  async open(input: string, options: { navigate?: boolean; validatedLayout?: DocumentTaskLayout; fromRoute?: boolean } = {}) {
    const name = documentName(input);
    if (!this.attached || !name || !this.allowed(options.fromRoute === true)) return false;
    const ticket = this.begin(name); this.startDocument(name);
    if (options.navigate && this.live(ticket)) this.effects.navigate(readerPath(name), false);
    return this.readOpen(ticket, options.validatedLayout);
  }
  async openManaged(input: string, validate: (name: string, signal: AbortSignal) => Promise<DocumentTaskLayout | null>) {
    const name = documentName(input);
    if (!this.attached || !name || !this.allowed(false)) return false;
    const ticket = this.begin(name);
    let opened = false;
    try {
      const layout = await validate(name, ticket.signal);
      if (!layout || !this.live(ticket)) return false;
      this.startDocument(name);
      opened = true;
      if (!this.live(ticket)) return false;
      this.effects.managedOpened();
      if (!this.live(ticket)) return false;
      this.effects.navigate(readerPath(name), false);
      return await this.readOpen(ticket, layout);
    } catch (error) {
      if (this.live(ticket)) this.effects.notifyError(error instanceof Error ? error.message : String(error));
      return false;
    } finally {
      // Validation superseded the previous read but may not have adopted a new document.
      // Keep any accepted layout; never leave an aborted read showing an endless spinner.
      if (this.live(ticket) && !opened && this.state.status === 'loading') {
        this.publish(this.state.layoutUsable && this.state.layout
          ? { status: 'success' }
          : { status: 'error', error: 'Document layout is not ready. Select the document again.' });
      }
      this.finish(ticket);
    }
  }
  clear(restoreRoute = false) {
    if (!this.attached || !this.allowed(restoreRoute)) return false;
    this.cancel(); this.state = initialWorkspace(); this.listeners.forEach(listener => listener());
    this.effects.resetPresentation('');
    return true;
  }
  syncRoute(routeName: string) {
    const name = documentName(routeName);
    if (!this.attached) return Promise.resolve(false);
    if (!name) return Promise.resolve(this.currentName ? this.clear(true) : false);
    if (name !== this.currentName) return this.open(name, {fromRoute:true});
    // StrictMode reattachment resumes an interrupted read; ordinary route echoes do not refetch.
    if (this.state.status === 'loading' && !this.request) return this.readOpen(this.begin(name));
    return Promise.resolve(true);
  }

  /** Authorized mutation workflows hold this lease across their own external operation. */
  beginRepair(name: string): LayoutRequest {
    this.requireActive(name); const ticket=this.begin(name); this.publish({error:''}); return ticket;
  }
  markReplacement(ticket: LayoutRequest, clearLayout = false) {
    if (!this.live(ticket) || !this.isCurrent(ticket)) return false;
    this.publish({layoutUsable:false,status:'loading',...(clearLayout?{layout:null}:{})}); return true;
  }
  invalidateSourceLayout(name: string) {
    const ticket=this.beginRepair(name); this.markReplacement(ticket,true); return ticket;
  }
  failRepair(ticket: WorkspaceStamp, applied: boolean) {
    if (!this.isCurrent(ticket)) return;
    this.publish({...(applied?{layout:null,layoutUsable:false}:{}),status:!applied&&this.state.layout?'success':'error'});
    this.finish(ticket);
  }
  preparationInterrupted(stamp: WorkspaceStamp) { if (this.isCurrent(stamp)) this.publish({status:'error'}); }
  private requireActive(name: string) {
    if (!this.attached || this.currentName !== name) throw new Error('Document changed.');
  }
  async refresh(name: string, purpose: RefreshPurpose, signal?: AbortSignal,
    beforeAdopt?: (layout: DocumentTaskLayout, signal: AbortSignal) => Promise<void>) {
    this.requireActive(name);
    if (signal?.aborted) throw new Error('Document changed.');
    const ticket=this.begin(name,signal), previous=this.state;
    if (purpose==='anchors' || purpose==='reload') this.publish({status:'loading'});
    try {
      const layout=await this.port.fetchTaskLayout(name,{signal:ticket.signal,includeAnchorPageEvidence:purpose==='anchors'});
      if (!this.live(ticket)) throw new Error('Document changed.');
      await beforeAdopt?.(layout,ticket.signal);
      if (!this.adopt(ticket,layout)) throw new Error('Document changed.');
      return {layout,stamp:ticket};
    } catch(error) {
      if (this.isCurrent(ticket)) {
        if (purpose==='anchors') {
          this.publish({status:previous.status});
          if (this.live(ticket)) this.effects.notifyError(error instanceof Error ? error.message : String(error));
        }
        else if (purpose==='reload') this.publish({status:'error'});
      }
      throw error;
    } finally { this.finish(ticket); }
  }
}
