import { useEffect, useLayoutEffect, useState, useSyncExternalStore } from 'react';
import type { EnhancementPort } from '../../services/StructureRepairService';
import type { TocHint } from '../../types/api';
import { EnhancementController, type EnhancementCallbacks } from './controller';
import { EnhancementView } from './view';

export function EnhancementDialog(props: EnhancementCallbacks & {
  open: boolean; docName: string; tocHint: TocHint; service: EnhancementPort;
  onPrepare: () => void; onSmartCleanup?: () => void;
}) {
  // One owner for this mounted feature, not one owner per open or target.
  const [controller] = useState(() => new EnhancementController(props.service, props));
  const { state, now } = useSyncExternalStore(controller.subscribe, controller.getSnapshot);
  useLayoutEffect(() => { controller.updateCallbacks(props); });
  useLayoutEffect(() => {
    void controller.attach(props.open, props.docName, props.tocHint);
    return () => controller.detach();
  }, [controller, props.open, props.docName, props.tocHint]);
  useEffect(() => {
    if (!props.open) return;
    controller.tick();
    const timer = window.setInterval(() => controller.tick(), 1000);
    return () => window.clearInterval(timer);
  }, [controller, props.open]);
  return <EnhancementView open={props.open} docName={props.docName} state={state} now={now}
    close={() => controller.close()} onPrepare={props.onPrepare} onSmartCleanup={props.onSmartCleanup}
    actions={{ check: () => { void controller.check(state.phase === 'unknown'); },
      reload: () => { void controller.reload(); }, submit: () => { void controller.submit(); } }} />;
}
