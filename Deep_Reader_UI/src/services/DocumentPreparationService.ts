import type { DocumentTaskLayout, EpubExtractionMode, PdfExtractionMode, PreparedTaskLayout, PrepareDocumentResponse, StructureParserMode } from "../types/api";
import { RestClient } from "./RestClient";
import { TaskLayoutService } from "./TaskLayoutService";
import type { TocHint } from "../types/api";

export class DocumentPreparationService {
  constructor(private readonly restClient: RestClient) {}

  async prepareReader(
    docName: string,
    pdfExtractionMode?: PdfExtractionMode,
    signal?: AbortSignal,
    tocHint: TocHint = "auto",
    epubExtractionMode?: EpubExtractionMode,
  ): Promise<PreparedTaskLayout> {
    const result = await new TaskLayoutService(this.restClient).prepareTaskLayout(docName, {
      pdfExtractionMode,
      epubExtractionMode,
      signal,
      tocHint,
    });
    if (!result.document_id || !Array.isArray(result.chapters)) {
      throw new Error("Preparation returned an invalid layout.");
    }
    if (pdfExtractionMode && (result.pdf_extraction?.requested_mode !== pdfExtractionMode || result.pdf_extraction?.effective_mode !== pdfExtractionMode ||
      !["applied", "reused"].includes(result.pdf_extraction.provenance))) {
      throw new Error("Preparation did not confirm the selected PDF mode.");
    }
    if (epubExtractionMode && (result.epub_extraction?.requested_mode !== epubExtractionMode || result.epub_extraction?.effective_mode !== epubExtractionMode ||
      !["applied", "reused"].includes(result.epub_extraction.provenance))) {
      throw new Error("Preparation did not confirm the selected EPUB mode.");
    }
    return result;
  }

  async isReaderReady(docName: string, signal?: AbortSignal): Promise<boolean> {
    return Boolean(await this.fetchReadyLayout(docName, signal));
  }

  async fetchReadyLayout(docName: string, signal?: AbortSignal): Promise<DocumentTaskLayout | null> {
    try {
      const layout = await new TaskLayoutService(this.restClient).fetchTaskLayout(docName, { signal });
      return !signal?.aborted && typeof layout?.document_id === "string" &&
        layout.document_id.trim() && Array.isArray(layout.chapters) ? layout : null;
    } catch {
      return null;
    }
  }

  prepareDocument(
    docName: string,
    parserMode: StructureParserMode = "common",
  ): Promise<PrepareDocumentResponse> {
    return this.restClient.requestJson<PrepareDocumentResponse>("/documents/prepare", {
      method: "POST",
      body: JSON.stringify({
        doc_name: docName,
        mode: "base",
        force_rebuild: false,
        structured_parser_mode: parserMode,
      }),
    });
  }
}
