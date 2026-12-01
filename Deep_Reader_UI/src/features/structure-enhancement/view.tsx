import { useRef } from 'react';
import { Alert, Button, CircularProgress, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, Stack } from '@mui/material';
import CleaningServicesOutlinedIcon from '@mui/icons-material/CleaningServicesOutlined';
import { capacityMessage, sourceReadinessMessage } from './capacity';
import { cleanupConsentValid } from './outcome';
import { validConfirmation, type Operation } from './model';
export function EnhancementView({ open, docName, state, now, close, onPrepare, onSmartCleanup, actions }: {
  open: boolean; docName: string; state: Operation; now: number; close: () => void;
  onPrepare: () => void; onSmartCleanup?: () => void;
  actions: { check: () => void; reload: () => void; submit: () => void };
}) {
  const cancelButton = useRef<HTMLButtonElement>(null);
  const data = state.data, currentTime = now, valid = validConfirmation(data, now);
  const waiting = ["pending", "checking", "preparing"].includes(state.phase);
  return <Dialog open={open} onClose={close}
    TransitionProps={{ onEntered: () => cancelButton.current?.focus() }}
    fullWidth maxWidth="sm" aria-labelledby="enhancement-title">
    <DialogTitle id="enhancement-title">Smart structuring</DialogTitle>
    <DialogContent sx={{ overflowWrap: "anywhere" }}><Stack spacing={2}>
      <DialogContentText>{docName}</DialogContentText>
      <DialogContentText>If chapter or section divisions, levels, or grouping change, all existing insights, quizzes and answers, critical-thinking sessions, saved notes, and local drafts will be deleted, including book-level data. Title-only changes or no changes retain them. The source text is never changed.</DialogContentText>
      {data?.ocr_cleanup?.enabled && <DialogContentText>For verified OCR text, this confirmation also permits removing clearly unreadable fragments from the reading copy. Cleanup alone invalidates generated interactions but retains saved notes and their drafts. Original text is retained and cleanup can be undone. Uncertain regions may still require review.</DialogContentText>}
      {data && <DialogContentText>Interactions affected only by a structural change: {data.interaction_count ?? "Unknown (not zero)"}. {data.includes_user_notes === true ? "Includes saved user notes." : data.includes_user_notes === null ? "Saved notes may also be present." : "No saved user notes reported."}</DialogContentText>}
      {state.phase === "confirm" && valid && <Alert severity="success" role="status">Ready for smart structuring.</Alert>}
      {waiting && <CircularProgress size={24} aria-label={state.phase === "pending" ? "Enhancing" : state.phase === "preparing" ? "Preparing reading layout" : "Checking readiness"} />}
      {state.message && <Alert severity={state.phase === "done" ? (["failed", "partial", "skipped"].includes(state.result?.cleanup?.status || "") || state.result?.review_required || state.result?.phase === "superseded" ? "warning" : "success") : waiting || state.phase === "reload" ? "info" : "warning"}>{state.message}</Alert>}
      {state.phase === "confirm" && data && !data.ready && <Alert severity="warning">{sourceReadinessMessage(data.reason)}</Alert>}
      {state.phase === "confirm" && data?.ready && capacityMessage(data.capacity) && <Alert severity="warning">{capacityMessage(data.capacity)} No changes were made. You can keep reading.</Alert>}
      {state.phase === "confirm" && data?.ready && !capacityMessage(data.capacity) && !data.execution_available && <Alert severity="info">Smart structuring is currently unavailable. Try checking again later.</Alert>}
      {state.phase === "confirm" && data?.execution_available && data.cleanup_condition !== "structure_changed_only" && <Alert severity="warning">The service needs an update before smart structuring can start.</Alert>}
      {state.phase === "confirm" && data?.ocr_cleanup && !cleanupConsentValid(data) && <Alert severity="warning">Cleanup permissions could not be verified. Update the service before continuing.</Alert>}
      {["confirm", "retry"].includes(state.phase) && data?.expires_at && data.expires_at * 1000 <= currentTime && <Alert severity="warning">Confirmation expired. Check again before confirming.</Alert>}
    </Stack></DialogContent>
    <DialogActions sx={{ flexWrap: "wrap", gap: 1 }}>
      {state.phase === "done" && state.result?.phase === "complete" && onSmartCleanup
        && ["failed", "partial", "skipped"].includes(state.result.cleanup?.status ?? "") &&
        <Button className="enhancement-smart-cleanup" startIcon={<CleaningServicesOutlinedIcon />}
          onClick={onSmartCleanup}>Smart cleanup</Button>}
      <Button ref={cancelButton} autoFocus onClick={close}>{state.phase === "done" ? "Close" : "Cancel"}</Button>
      {state.phase === "confirm" && data && !data.ready && <Button onClick={() => { close(); onPrepare(); }}>Open Library</Button>}
      {!waiting && !["reload", "done", "resume"].includes(state.phase) && <Button onClick={() => void actions.check()}>{state.phase === "unknown" ? "Check stored state" : "Check again"}</Button>}
      {state.phase === "reload" ? <Button onClick={() => void actions.reload()}>Reload document</Button>
        : state.phase !== "done" && <Button variant="contained" disabled={state.phase !== "resume" && (!["confirm", "retry"].includes(state.phase) || !valid)} onClick={() => void actions.submit()}>{state.phase === "resume" ? "Resume reading" : state.phase === "retry" ? "Retry smart structuring" : "Enhance"}</Button>}
    </DialogActions>
  </Dialog>;
}
