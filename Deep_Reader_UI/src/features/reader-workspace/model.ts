import type { DocumentTaskLayout, RequestStatus } from '../../types/api';
import { resolveLayoutParserMode } from '../hierarchy-navigation/model';

export interface WorkspaceState {
  readonly docName: string;
  readonly layout: DocumentTaskLayout | null;
  readonly layoutUsable: boolean;
  readonly status: RequestStatus;
  readonly error: string;
}
export const initialWorkspace = (): WorkspaceState => Object.freeze({
  docName: '', layout: null, layoutUsable: false, status: 'initial', error: '',
});
// React Router already decodes params. Never decode opaque %, slash or qualified names again.
export const documentName = (input: string) => input.trim();
export const readerPath = (name: string) => name ? `/documents/${encodeURIComponent(name)}` : '/';
export const parserMode = (state: WorkspaceState) => state.layout ? resolveLayoutParserMode(state.layout) : null;
