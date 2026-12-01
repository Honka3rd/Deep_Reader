import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";

import { minimumWidth, maximumPaneWidth, paneWidth, draggedPaneWidth, keyboardPaneWidth, canBeginResize, ownsResize } from "./readerPaneResizeModel";

export function useReaderPaneResize() {
  const workspaceRef = useRef<HTMLElement | null>(null);
  const drag = useRef<{ element: HTMLElement; pointerId: number; x: number; width: number } | null>(null);
  const [preferredWidth, setPreferredWidth] = useState<number | null>(null);
  const [bounds, setBounds] = useState({ available: 0, narrow: true });
  const [dragging, setDragging] = useState(false);
  const maximumWidth = maximumPaneWidth(bounds.available);
  const width = paneWidth(preferredWidth, bounds.available);

  function releaseCapture() {
    const current = drag.current;
    drag.current = null;
    if (current?.element.hasPointerCapture(current.pointerId)) current.element.releasePointerCapture(current.pointerId);
  }

  function stopDragging() {
    releaseCapture();
    setDragging(false);
  }

  useEffect(() => {
    const workspace = workspaceRef.current;
    if (!workspace) return;
    const narrow = window.matchMedia("(max-width: 840px)");
    const measure = () => {
      const style = getComputedStyle(workspace);
      setBounds({ available: workspace.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight), narrow: narrow.matches });
      releaseCapture();
      setDragging(false);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(workspace);
    narrow.addEventListener("change", measure);
    return () => {
      observer.disconnect();
      narrow.removeEventListener("change", measure);
      releaseCapture();
    };
  }, []);

  function onPointerDown(event: PointerEvent<HTMLElement>) {
    if (!canBeginResize(drag.current?.pointerId ?? null, bounds.narrow, event.isPrimary, event.button)) return;
    event.preventDefault();
    event.currentTarget.focus();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { element: event.currentTarget, pointerId: event.pointerId, x: event.clientX, width };
    setDragging(true);
  }

  function onPointerMove(event: PointerEvent<HTMLElement>) {
    const current = drag.current;
    if (current && ownsResize(current.pointerId, event.pointerId)) setPreferredWidth(draggedPaneWidth(current.width, current.x, event.clientX, bounds.available));
  }

  function onKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (bounds.narrow) return;
    const next = keyboardPaneWidth(width, event.key, event.shiftKey, bounds.available);
    if (next === undefined) return;
    event.preventDefault();
    stopDragging();
    setPreferredWidth(next);
  }

  function endPointer(event: PointerEvent<HTMLElement>) {
    if (ownsResize(drag.current?.pointerId ?? null, event.pointerId)) stopDragging();
  }
  function reset() { stopDragging(); setPreferredWidth(null); }

  return { reset, workspaceRef, width: bounds.available ? width : null, minimumWidth, maximumWidth, dragging,
    separatorProps: {
      onPointerDown, onPointerMove, onPointerUp: endPointer, onPointerCancel: endPointer,
      onLostPointerCapture: endPointer, onKeyDown,
      onDoubleClick: reset,
    } };
}
