import { useEffect, useRef, useState } from "react";
import type { DocumentPreparationService } from "../../services/DocumentPreparationService";
import type { PreparationFeatureAvailability } from "../../types/api";

export type EpubCapabilityState = { status: "loading" | "ready" | "error"; feature: PreparationFeatureAvailability | null };
const pending: EpubCapabilityState = { status: "loading", feature: null };

/** One readonly observation per visible EPUB target; never prepares or selects. */
export function useEpubCapability(key: string | null, service: Pick<DocumentPreparationService, "capabilities">): EpubCapabilityState {
  const active = useRef<AbortController | null>(null);
  const [state, setState] = useState<{ key: string | null; value: EpubCapabilityState }>({ key: null, value: pending });
  useEffect(() => {
    if (key === null) return;
    const abort = new AbortController();
    active.current = abort;
    setState({ key, value: pending });
    void service.capabilities(abort.signal).then(result => {
      if (active.current === abort && !abort.signal.aborted)
        setState({ key, value: { status: "ready", feature: result.epub.image_transcription } });
    }, () => {
      if (active.current === abort && !abort.signal.aborted)
        setState({ key, value: { status: "error", feature: null } });
    });
    return () => {
      abort.abort();
      if (active.current === abort) active.current = null;
    };
  }, [key, service]);
  return key !== null && state.key === key && active.current && !active.current.signal.aborted ? state.value : pending;
}
