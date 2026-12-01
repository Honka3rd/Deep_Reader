import { useLayoutEffect, useState, useSyncExternalStore } from 'react';
import { ReaderWorkspaceController, type LayoutReadPort, type WorkspaceEffects } from './controller';

export function useReaderWorkspace(port: LayoutReadPort, effects: WorkspaceEffects, routeDocName: string) {
  const [owner] = useState(() => new ReaderWorkspaceController(port, effects));
  const snapshot = useSyncExternalStore(owner.subscribe, owner.getSnapshot);
  useLayoutEffect(() => { owner.updateEffects(effects); });
  useLayoutEffect(() => {
    owner.attach();
    return () => owner.detach();
  }, [owner]);
  useLayoutEffect(() => { void owner.syncRoute(routeDocName); }, [owner, routeDocName]);
  return { owner, snapshot };
}
