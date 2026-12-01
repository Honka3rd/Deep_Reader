import { useEffect, useMemo, useSyncExternalStore } from "react";
import type { SummaryNotePort } from "../../services/SummaryNoteService";
import type { InteractionGenerationTasks } from "./generation-tasks";
import { SummaryNoteController } from "./summary-note/controller";
import { summaryNoteIdentity, type SummaryNoteSelection } from "./summary-note/model";
import { SummaryNoteView } from "./summary-note/view";
export type { SummaryNoteSelection } from "./summary-note/model";

/** React/browser boundary: controller state does not own confirmations or DOM listeners. */
export function SummaryNoteDrawer({ selection, onClose, dirtyRef, generationTasks, service }: {
  selection: SummaryNoteSelection;
  onClose: () => void;
  dirtyRef: { current: boolean };
  generationTasks: InteractionGenerationTasks;
  service: SummaryNotePort;
}) {
  const identity = summaryNoteIdentity(selection);
  const controller = useMemo(() => new SummaryNoteController(selection, service, generationTasks,
    () => crypto.randomUUID()), [identity, service, generationTasks]);
  const state = useSyncExternalStore(controller.subscribe, controller.getSnapshot);
  dirtyRef.current = controller.dirty;
  useEffect(() => {
    const onUnload = (event: BeforeUnloadEvent) => {
      if (controller.dirty) { event.preventDefault(); event.returnValue = ""; }
    };
    window.addEventListener("beforeunload", onUnload);
    void controller.activate();
    return () => {
      controller.deactivate();
      dirtyRef.current = false;
      window.removeEventListener("beforeunload", onUnload);
    };
  }, [controller, dirtyRef]);
  const close = () => {
    const confirmed = !controller.dirty || window.confirm("Discard unsaved note changes?");
    if (controller.tryClose(confirmed)) { dirtyRef.current = false; onClose(); }
  };
  return <SummaryNoteView selection={selection} state={state} onClose={close} actions={{
    edit: text => controller.edit(text),
    retrySummary: () => { void controller.retrySummary(); },
    save: () => { void controller.execute("save"); },
    deleteNote: () => { void controller.deleteNote(window.confirm("Delete this note?")); },
    retryRead: () => { void controller.execute("read"); },
  }} />;
}
