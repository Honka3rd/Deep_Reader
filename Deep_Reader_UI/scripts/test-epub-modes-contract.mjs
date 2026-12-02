// Unit contract verification for EPUB source labels and preparation services under Node 22.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { registerHooks } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (
      (specifier.startsWith("./") || specifier.startsWith("../")) &&
      !path.extname(specifier) &&
      context.parentURL
    ) {
      const parentDir = path.dirname(fileURLToPath(context.parentURL));
      const tsCandidate = path.resolve(parentDir, `${specifier}.ts`);
      if (fs.existsSync(tsCandidate)) {
        return nextResolve(pathToFileURL(tsCandidate).href, context);
      }
    }
    return nextResolve(specifier, context);
  },
});

const {
  filterDocumentManagementItems,
  getDocumentManagementFilterOptions,
  getDocumentSourceTypeLabel,
  defaultDocumentManagementFilters,
} = await import("../src/features/file-management/model.ts");
const { TaskLayoutService } = await import("../src/services/TaskLayoutService.ts");
const { DocumentPreparationService } = await import("../src/services/DocumentPreparationService.ts");

// 1. Source type labels & filtering
assert.equal(getDocumentSourceTypeLabel("epub"), "EPUB");
assert.equal(getDocumentSourceTypeLabel("pdf"), "PDF");
assert.equal(getDocumentSourceTypeLabel("txt"), "TXT");
assert.equal(getDocumentSourceTypeLabel("unknown"), "Unknown type");

const items = [
  { docName: "A.epub", sourceType: "epub", sourceStatus: "available", preparationStatus: "not_prepared" },
  { docName: "B.pdf", sourceType: "pdf", sourceStatus: "available", preparationStatus: "ready" },
];
const options = getDocumentManagementFilterOptions(items);
assert.deepEqual(options.sourceTypes, ["epub", "pdf"]);
const filtered = filterDocumentManagementItems(items, {
  ...defaultDocumentManagementFilters,
  sourceType: "epub",
});
assert.equal(filtered.length, 1);
assert.equal(filtered[0].docName, "A.epub");

// 2. TaskLayoutService & DocumentPreparationService EPUB mode contract
const capturedRequests = [];
let nextResponse = null;
const fakeRestClient = {
  async requestJson(url, init) {
    capturedRequests.push({ url, body: JSON.parse(init.body) });
    return nextResponse;
  },
};

const layoutService = new TaskLayoutService(fakeRestClient);
nextResponse = {
  document_id: "A.epub",
  title: "A",
  chapters: [],
  epub_extraction: {
    requested_mode: "gemini_vision",
    effective_mode: "gemini_vision",
    provenance: "applied",
  },
};
await layoutService.prepareTaskLayout("A.epub", { epubExtractionMode: "gemini_vision", tocHint: "present" });
assert.equal(capturedRequests.at(-1).url, "/documents/prepare-task-layout");
assert.equal(capturedRequests.at(-1).body.epub_extraction_mode, "gemini_vision");
assert.equal("pdf_extraction_mode" in capturedRequests.at(-1).body, false);
assert.equal(capturedRequests.at(-1).body.toc_hint, "present");

// layoutOnly omits epub_extraction_mode
await layoutService.prepareTaskLayout("A.epub", { layoutOnly: true, epubExtractionMode: "gemini_vision" });
assert.equal("epub_extraction_mode" in capturedRequests.at(-1).body, false);

// DocumentPreparationService confirms applied/reused EPUB mode and rejects unconfirmed provenance
const prepService = new DocumentPreparationService(fakeRestClient);
const confirmed = await prepService.prepareReader("A.epub", undefined, undefined, "auto", "gemini_vision");
assert.equal(confirmed.document_id, "A.epub");

nextResponse = {
  document_id: "A.epub",
  title: "A",
  chapters: [],
  epub_extraction: {
    requested_mode: "gemini_vision",
    effective_mode: "native",
    provenance: "applied",
  },
};
await assert.rejects(
  () => prepService.prepareReader("A.epub", undefined, undefined, "auto", "gemini_vision"),
  /Preparation did not confirm the selected EPUB mode\./,
);

nextResponse = {
  document_id: "A.epub",
  title: "A",
  chapters: [],
  epub_extraction: {
    requested_mode: "native",
    effective_mode: null,
    provenance: "unknown",
  },
};
await assert.rejects(
  () => prepService.prepareReader("A.epub", undefined, undefined, "auto", "native"),
  /Preparation did not confirm the selected EPUB mode\./,
);

console.log("PASS: UI EPUB source type, TaskLayoutService, and DocumentPreparationService contracts verified.");
