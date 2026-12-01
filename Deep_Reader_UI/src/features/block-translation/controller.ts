import { useLayoutEffect, useRef, useState } from "react";
import { translationService, type TranslationGenerateRequest, type TranslationReadResponse, type TranslationOperationStatus } from "../../services/TranslationService";
import { readingPreferencesService, type ReadingPreferencesService } from "../../services/ReadingPreferencesService";
import type { ReadingRefresh } from "../../services/ReadingContentService";
import type { AppNotificationState } from "../../shared/components/AppNotification";
import type { ReaderContentBlock } from "../reader-content/model";
import { useInlineTranslations } from "./useInlineTranslations";
import { blockSourceIdentity, profileFrom, nativeTranslationTarget, replaceSaved, savedTranslation, translationCommandKey, translationKey, validLanguages, targetLanguages,
  type TranslationSelection, type TranslationStatus, type TranslationSurface } from "./model";

const silent: AppNotificationState = { open: false, message: "", severity: "info" };
export function useBlockTranslation({ docName, scopeKey, blocks, service = translationService, preferences = readingPreferencesService }: {
  docName: string; scopeKey: string; blocks: ReaderContentBlock[]; service?: typeof translationService;
  preferences?: Pick<ReadingPreferencesService, "workspace">;
}) {
  const [selection, setSelection] = useState<TranslationSelection | null>(null);
  const [surface, setSurface] = useState<TranslationSurface>(null);
  const [status, setStatus] = useState<TranslationStatus>("idle");
  const [data, setData] = useState<TranslationReadResponse | null>(null);
  const [from, setFrom] = useState<string | null>(null);
  const [to, setTo] = useState<string | null>(null);
  const [focusLanguage, setFocusLanguage] = useState<string | null>(null);
  const [notification, setNotification] = useState(silent);
  const [recovery, setRecovery] = useState<TranslationOperationStatus | null>(null);
  const [retryConsent, setRetryConsent] = useState(false);
  const selected = useRef<TranslationSelection | null>(null);
  const request = useRef<AbortController | null>(null);
  const generation = useRef(0);
  const busy = useRef(false);
  const mounted = useRef(false);
  const returnFocus = useRef<HTMLElement | null>(null);
  // Unknown HTTP outcomes retain their idempotency identity until a saved read reconciles them.
  const uncertain = useRef(new Map<string, { command: TranslationGenerateRequest; hash: string }>());
  const previousScope = useRef(scopeKey);
  const languageChoice = useRef<{ from: string | null; protected: boolean } | null>(null);
  const inline = useInlineTranslations(docName, JSON.stringify([docName, scopeKey]), blocks, service);

  function cancel() { ++generation.current; request.current?.abort(); request.current = null; busy.current = false; languageChoice.current = null; }
  function close() {
    cancel(); selected.current = null; setSelection(null); setSurface(null); setStatus("idle");
    setData(null); setFrom(null); setTo(null); setNotification(silent); setFocusLanguage(null);
    setRecovery(null); setRetryConsent(false);
    if (returnFocus.current?.isConnected) returnFocus.current.focus({ preventScroll: true });
  }
  useLayoutEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; cancel(); };
  }, []);
  useLayoutEffect(() => {
    const current = selected.current;
    const block = blocks.find(item => item.block_id === current?.content_block_id);
    if (previousScope.current !== scopeKey || (current && (current.doc_name !== docName
      || !block || blockSourceIdentity(block) !== current.sourceIdentity))) {
      close();
    }
    previousScope.current = scopeKey;
  }, [docName, scopeKey, blocks]);

  function currentRequest(target: TranslationSelection, id: number, controller: AbortController) {
    return mounted.current && !controller.signal.aborted && generation.current === id
      && selected.current === target;
  }
  function notify(message: string, severity: AppNotificationState["severity"], actionLabel?: string) {
    setNotification({ open: true, message, severity, actionLabel });
  }
  function clearUncertain(target: TranslationSelection, language?: string) {
    for (const [key, pending] of uncertain.current) {
      if (translationKey(pending.command) === translationKey(target)
        && (!language || pending.command.target_language === language)) uncertain.current.delete(key);
    }
  }
  async function read(target: TranslationSelection, nextSurface: Exclude<TranslationSurface, null>,
    retainedFocus: string | null = null) {
    cancel();
    selected.current = target; setSelection(target); setSurface(nextSurface); setStatus("loading");
    setData(null); setFrom(null); setTo(null); setFocusLanguage(retainedFocus); setNotification(silent);
    setRecovery(null); setRetryConsent(false);
    const controller = new AbortController(); request.current = controller;
    const id = generation.current;
    const choice = { from: null as string | null, protected: false };
    languageChoice.current = choice;
    let readData: TranslationReadResponse | null = null;
    let native: string | null = null;
    function applyNative() {
      if (currentRequest(target, id, controller) && readData && !choice.protected) {
        setTo(nativeTranslationTarget(readData.language_codes, choice.from, native));
      }
    }
    // Saved-only views remain independent of workspace preferences. A slow/failed
    // preference read must not block saved translations or manual language input.
    if (nextSurface === "languages") {
      void preferences.workspace(controller.signal).then(workspace => {
        native = workspace.native_language;
        applyNative();
      }).catch(() => { /* No guessed default; manual selection remains available. */ });
    }
    try {
      const next = await service.read(target, controller.signal);
      if (!currentRequest(target, id, controller)) return;
      let unresolved: TranslationGenerateRequest | undefined;
      for (const [key, pending] of uncertain.current) {
        if (translationKey(pending.command) !== translationKey(target)) continue;
        if (pending.hash !== next.effective_content_hash || savedTranslation(next, pending.command.target_language)) {
          uncertain.current.delete(key);
        } else unresolved = pending.command;
      }
      const nextFrom = unresolved?.source_language ?? profileFrom(next);
      const nextTo = unresolved?.target_language ?? null;
      readData = next; choice.from = nextFrom; choice.protected = Boolean(unresolved);
      inline.reconcile(target, next.translations);
      setData(next); setFrom(nextFrom);
      setTo(nextTo === nextFrom ? null : nextTo); setStatus("ready");
      applyNative();
      const nextFocus = savedTranslation(next, retainedFocus)?.target_language ?? null;
      setFocusLanguage(nextFocus); inline.focus(target, nextFocus);
      if (unresolved) notify("The earlier translation is unconfirmed. Retry it or choose different languages.", "warning");
    } catch {
      if (!currentRequest(target, id, controller)) return;
      setStatus("failed"); notify("Saved translations could not be loaded. Please retry.", "error");
    }
  }
  function open(block: ReaderContentBlock, mode: "translate" | "view", trigger?: HTMLElement) {
    if (!docName.trim() || !block.block_id.trim()) return;
    returnFocus.current = trigger ?? null;
    void read({ doc_name: docName, content_block_id: block.block_id, sourceIdentity: blockSourceIdentity(block) },
      mode === "translate" ? "languages" : "saved");
  }
  async function checkOperation() {
    const target = selected.current;
    if (!target || !data || busy.current || !validLanguages(data.language_codes, from, to)) return null;
    busy.current = true; request.current?.abort();
    const id = ++generation.current, controller = new AbortController(); request.current = controller;
    setSurface("recovery"); setStatus("loading"); setRetryConsent(false); setRecovery(null); setNotification(silent);
    try {
      const result = await service.status({doc_name:target.doc_name,content_block_id:target.content_block_id,
        source_language:from!,target_language:to!},controller.signal);
      if (!currentRequest(target,id,controller)) return null;
      if (result.effective_content_hash !== data.effective_content_hash || result.reading_revision !== data.reading_revision
        || result.target.document_id !== data.target.document_id) throw new Error("The source changed. Close and reopen Translate.");
      setStatus("ready"); setRecovery(result);
      if (result.record) {
        clearUncertain(target,result.target_language);
        const records = replaceSaved(data.translations,result.record);
        setData({...data,translations:records}); inline.reconcile(target,records);
        setFocusLanguage(result.target_language); inline.focus(target,result.target_language);
        setSurface("saved"); setRecovery(null);
      } else if (result.state === "missing") {
        setSurface("languages"); setRecovery(null);
      }
      return result;
    } catch (error) {
      if (currentRequest(target,id,controller)) {
        setStatus("failed"); notify(error instanceof Error ? error.message : "Translation status could not be checked.","error","Check result");
      }
      return null;
    } finally { if (currentRequest(target,id,controller)) busy.current = false; }
  }
  async function submit(confirmedRetry = false) {
    const target = selected.current;
    if (!target || !data || status !== "ready" || busy.current || (from && from === to)) return;
    const saved = savedTranslation(data, to);
    if (saved) {
      cancel(); clearUncertain(target, saved.target_language);
      setSurface(inline.languages.includes(saved.target_language) ? null : "saved");
      setFocusLanguage(saved.target_language); inline.focus(target, saved.target_language); setNotification(silent);
      return;
    }
    if (!validLanguages(data.language_codes, from, to)) return;
    const approved = recovery;
    if (confirmedRetry) {
      if (!approved?.retry_allowed || !approved.operation_id || !retryConsent
        || approved.source_language !== from || approved.target_language !== to) return;
    } else {
      const current = await checkOperation();
      if (!current || current.state !== "missing" || selected.current !== target) return;
    }
    const key = translationCommandKey(target, from!, to!), pending = uncertain.current.get(key);
    busy.current = true;
    const retryFields = confirmedRetry && approved ? {retry_operation_id:approved.operation_id!,
      acknowledge_possible_duplicate_cost:true, expected_content_hash:approved.effective_content_hash,
      expected_reading_revision:approved.reading_revision} : {};
    const reusable = pending && (!confirmedRetry || pending.command.retry_operation_id === approved?.operation_id);
    const command = (reusable ? pending.command : undefined) ?? { doc_name: target.doc_name, content_block_id: target.content_block_id,
      source_language: from!, target_language: to!, mutation_id: crypto.randomUUID(), ...retryFields };
    uncertain.current.set(key, { command, hash: data.effective_content_hash });
    request.current?.abort();
    const id = ++generation.current, controller = new AbortController(); request.current = controller;
    setSurface(null); setStatus("generating");
    notify("Translating this block...", "info", "Cancel");
    try {
      const result = await service.generate(command, controller.signal);
      if (!currentRequest(target, id, controller)) return;
      if (result.envelope.effective_content_hash !== data.effective_content_hash
        || result.envelope.reading_revision !== data.reading_revision
        || result.envelope.target.document_id !== data.target.document_id) {
        throw new Error("The source changed. Reload saved translations.");
      }
      if (!result.envelope.persisted || !result.record) {
        uncertain.current.delete(key); setStatus("failed");
        notify(result.envelope.status === "untranslatable" ? "This block could not be translated. Saved translations are unchanged."
          : "The translation was not saved. Please retry.", "warning", "Try again");
        return;
      }
      clearUncertain(target, result.record.target_language);
      setRecovery(null); setRetryConsent(false);
      const nextRecords = replaceSaved(data.translations, result.record);
      inline.reconcile(target, nextRecords);
      setData({ ...data, translations: nextRecords });
      setStatus("ready"); setSurface(inline.languages.includes(result.record.target_language) ? null : "saved");
      setFocusLanguage(result.record.target_language); inline.focus(target, result.record.target_language);
      notify(result.record.status === "partial" ? "Partial translation saved." : "Translation saved.",
        result.record.status === "partial" ? "warning" : "success");
    } catch (error) {
      if (!currentRequest(target, id, controller)) return;
      if (error instanceof Error && error.name === "TranslationRequestRejected") uncertain.current.delete(key);
      setStatus("failed");
      notify(error instanceof Error ? error.message : "Translation could not be confirmed. Check the original result.", "error", "Check result");
    } finally {
      if (currentRequest(target, id, controller)) busy.current = false;
    }
  }
  function invalidate(refresh: ReadingRefresh) {
    inline.invalidate([...(refresh.translation_block_ids ?? []), ...(refresh.cleared_block_ids ?? []),
      ...(refresh.cleared_block_id ? [refresh.cleared_block_id] : [])]);
    const current = selected.current;
    if (current && (refresh.translation_block_ids?.includes(current.content_block_id)
      || refresh.cleared_block_id === current.content_block_id || refresh.cleared_block_ids?.includes(current.content_block_id))) {
      clearUncertain(current); close();
    }
  }
  return { selection, surface, status, data, from, to, focusLanguage, notification,
    recovery, retryConsent, setRetryConsent, checkOperation, confirmRetry: () => submit(true),
    getInlineTranslations: inline.recordsFor,
    getInlineTranslationState: (block: ReaderContentBlock) => ({ records: inline.recordsFor(block),
      status: inline.statusFor(block), onRetry: () => inline.retry(block),
      focusLanguage: inline.focusFor(block), canFocus: surface === null }),
    onVisibleTranslationBlocksChange: inline.observe,
    inlineLanguages: inline.languages,
    inlineLanguageOptions: [...new Set([...(data?.language_codes ?? []), ...inline.languages])].sort(),
    setInlineLanguage: (language: string, visible: boolean) => {
      if (status === "ready" && (data?.language_codes.includes(language) || inline.languages.includes(language))) {
        inline.select(language, visible);
        if (selected.current && savedTranslation(data, language) && (visible || focusLanguage === language)) {
          setFocusLanguage(language); inline.focus(selected.current, language);
        }
      }
    },
    targetLanguageCodes: targetLanguages(data?.language_codes ?? [], from),
    canSubmit: status === "ready" && Boolean(data) && from !== to
      && (Boolean(savedTranslation(data, to)) || validLanguages(data?.language_codes ?? [], from, to)),
    setFrom: (value: string | null) => {
      if (languageChoice.current) { languageChoice.current.from = value; languageChoice.current.protected = true; }
      setFrom(value); setTo(current => current === value ? null : current);
    },
    setTo: (value: string | null) => {
      if (languageChoice.current) languageChoice.current.protected = true;
      setTo(value === from ? null : value);
    },
    open, close, invalidate, submit,
    dismissNotification: () => setNotification(silent),
    retry: () => { if (selected.current) void read(selected.current, surface ?? "saved",
      surface === "saved" ? focusLanguage : null); },
    add: () => { if (selected.current) void read(selected.current, "languages"); },
    notificationAction: () => { if (status === "generating") close();
      else if (selected.current) void checkOperation(); },
  };
}
export type BlockTranslationController = ReturnType<typeof useBlockTranslation>;
