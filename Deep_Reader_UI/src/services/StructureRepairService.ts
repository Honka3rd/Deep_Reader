import type {
  ReparseDocumentStructureResponse,
  StructureParserMode,
  TocHint,
  EnhancementIntent,
  EnhancementPreflightResponse,
  EnhancementCapacity,
  EnhancementOperationResponse,
} from "../types/api";
import { RestClient } from "./RestClient";

export interface EnhancementPort {
  enhancementActivity(docName: string, signal?: AbortSignal): Promise<'idle' | 'running'>;
  preflightEnhancement(docName: string, tocHint: TocHint, signal?: AbortSignal): Promise<EnhancementPreflightResponse>;
  enhancementResult(docName: string, tocHint: TocHint, confirmationToken: string, signal?: AbortSignal, allowCleanup?: boolean): Promise<EnhancementOperationResponse>;
  enhance(docName: string, tocHint: TocHint, confirmationToken: string, signal: AbortSignal, allowCleanup?: boolean): Promise<{ ok: boolean; status: number; payload: Partial<ReparseDocumentStructureResponse> & { detail?: string; capacity?: EnhancementCapacity | null } }>;
}

export class StructureRepairService implements EnhancementPort {
  constructor(private readonly restClient: RestClient) {}

  async enhancementActivity(docName: string, signal?: AbortSignal): Promise<"idle" | "running"> {
    if (!docName.trim()) throw new Error("Document name is required.");
    const query = new URLSearchParams({ doc_name: docName });
    const result = await this.restClient.requestJson<{ doc_name: string; status: unknown }>(
      `/documents/reparse-structure/status?${query}`, { method: "GET", signal, cache: "no-store" });
    if (result.doc_name !== docName || (result.status !== "idle" && result.status !== "running")) {
      throw new Error("Invalid enhancement activity response.");
    }
    return result.status;
  }

  enhancementResult(docName: string, tocHint: TocHint, confirmationToken: string, signal?: AbortSignal, allowCleanup = false) {
    return this.restClient.requestJson<EnhancementOperationResponse>(
      "/documents/reparse-structure/result", {
        method: "POST", signal,
        body: JSON.stringify({ doc_name: docName, toc_hint: tocHint,
          enhancement_intent: "restore_source", confirmation_token: confirmationToken,
          ...(allowCleanup ? { allow_ocr_cleanup: true } : {}) }),
      });
  }

  preflightEnhancement(docName: string, tocHint: TocHint, signal?: AbortSignal) {
    return this.restClient.requestJson<EnhancementPreflightResponse>(
      "/documents/reparse-structure/preflight", {
        method: "POST", signal,
        body: JSON.stringify({ doc_name: docName, parser_mode: "llm_enhanced",
          toc_hint: tocHint, enhancement_intent: "restore_source", allow_ocr_cleanup: true }),
      });
  }

  async enhance(docName: string, tocHint: TocHint, confirmationToken: string, signal: AbortSignal, allowCleanup = false) {
    const response = await this.restClient.requestJsonWithStatus<Partial<ReparseDocumentStructureResponse> & {
      detail?: string; capacity?: EnhancementCapacity | null;
    }>(
      "/documents/reparse-structure", {
        method: "POST", signal,
        body: JSON.stringify({ doc_name: docName, parser_mode: "llm_enhanced",
          toc_hint: tocHint, enhancement_intent: "restore_source",
          discard_interactions: true, confirmation_token: confirmationToken,
          ...(allowCleanup ? { allow_ocr_cleanup: true } : {}) }),
      });
    return response;
  }

  reparseDocumentStructure(
    docName: string,
    parserMode: StructureParserMode,
    options: { tocHint?: TocHint; enhancementIntent?: EnhancementIntent } = {},
  ): Promise<ReparseDocumentStructureResponse> {
    if (parserMode === "llm_enhanced") {
      return Promise.reject(new Error("Enhancement requires preflight and explicit discard consent."));
    }
    return this.restClient.requestJson<ReparseDocumentStructureResponse>(
      "/documents/reparse-structure",
      {
        method: "POST",
        body: JSON.stringify({
          doc_name: docName,
          parser_mode: parserMode,
          toc_hint: options.tocHint || "auto",
          enhancement_intent: options.enhancementIntent || "restore_source",
        }),
      },
    );
  }
}
