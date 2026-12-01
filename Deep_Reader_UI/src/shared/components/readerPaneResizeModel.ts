// Presentation-only arithmetic. No DOM, storage or reading state.
export const minimumWidth = 300;
export const contentMinimumWidth = 320;
export const separatorWidth = 16;
export const maximumPaneWidth = (available: number) => Math.max(minimumWidth, available - separatorWidth - contentMinimumWidth);
export const clampPaneWidth = (value: number, available: number) => Math.max(minimumWidth, Math.min(maximumPaneWidth(available), value));
export const paneWidth = (preferred: number | null, available: number) => clampPaneWidth(preferred ?? available * 0.36, available);
export const draggedPaneWidth = (startWidth: number, startX: number, x: number, available: number) => clampPaneWidth(startWidth + x - startX, available);
export function keyboardPaneWidth(width: number, key: string, shift: boolean, available: number): number | undefined {
  const step = shift ? 48 : 16;
  const next = { ArrowLeft: width - step, ArrowRight: width + step, Home: minimumWidth, End: maximumPaneWidth(available) }[key];
  return next === undefined ? undefined : clampPaneWidth(next, available);
}
export const canBeginResize = (activePointer: number | null, narrow: boolean, primary: boolean, button: number) => activePointer === null && !narrow && primary && button === 0;
export const ownsResize = (activePointer: number | null, pointer: number) => activePointer !== null && activePointer === pointer;
