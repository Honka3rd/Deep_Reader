import { Alert, Box, Button, CircularProgress, Drawer, IconButton, Stack, TextField, Tooltip, Typography } from "@mui/material";
import CloseIcon from "@mui/icons-material/Close";
import SaveIcon from "@mui/icons-material/Save";
import DeleteOutlineIcon from "@mui/icons-material/DeleteOutline";
import RefreshIcon from "@mui/icons-material/Refresh";
import type { SummaryNoteSelection, SummaryNoteState } from "./model";
import { summaryNotePresentation } from "./model";

export function SummaryNoteView({ selection, state, onClose, actions }: {
  selection: SummaryNoteSelection;
  state: SummaryNoteState;
  onClose: () => void;
  actions: { edit: (text: string) => void; retrySummary: () => void; save: () => void;
    deleteNote: () => void; retryRead: () => void };
}) {
  const { summary, note, draft, busy, error } = state;
  const { dirty, canRefreshSummary, count, limit } = summaryNotePresentation(selection.kind, state);
  return <Drawer anchor="right" open onClose={onClose}
    PaperProps={{ sx: { width: { xs: "100%", sm: 520 }, maxWidth: "100%" } }}>
    <Box role="region" aria-label={selection.kind === "summary" ? "Summary" : "Note"}
      sx={{ p: 3, overflowY: "auto", overflowWrap: "anywhere", height: "100%", boxSizing: "border-box" }}>
      <Stack spacing={2}>
        <Stack direction="row" justifyContent="space-between" alignItems="center">
          <Typography component="h2" variant="h5">{selection.kind === "summary" ? "Summary" : "Note"}</Typography>
          <Tooltip title="Close"><IconButton aria-label="Close" onClick={onClose}><CloseIcon /></IconButton></Tooltip>
        </Stack>
        <Typography variant="body2" color="text.secondary">{selection.breadcrumb.join(" > ")}</Typography>
        {error && <Alert severity="error">{error}</Alert>}
        {busy && <CircularProgress size={24} aria-label="Loading" />}
        {selection.kind === "summary" ? <>
          <Button disabled={busy} startIcon={<RefreshIcon />} onClick={actions.retrySummary}>
            {canRefreshSummary ? "Refresh" : "Retry summary"}
          </Button>
          {summary?.payload ? <>
            <Typography component="h3" variant="h6">{summary.payload.headline}</Typography>
            <Typography sx={{ whiteSpace: "pre-wrap" }}>{summary.payload.body}</Typography>
            <Box component="ul" sx={{ pl: 3 }}>{summary.payload.key_points.map((point, index) => <li key={index}>{point}</li>)}</Box>
          </> : !busy && <Typography color="text.secondary">No saved summary.</Typography>}
        </> : <>
          {note?.source_stale && <Alert severity="warning">Reading content has changed. This saved note is retained.</Alert>}
          <TextField label="Note" multiline minRows={8} value={draft} disabled={busy || !note}
            onChange={event => actions.edit(event.target.value)} error={count > limit}
            helperText={`${count.toLocaleString()} / ${limit.toLocaleString()}`} />
          <Stack direction="row" spacing={1}>
            <Button startIcon={<SaveIcon />} disabled={busy || !note || !dirty || !draft.trim() || count > limit}
              onClick={actions.save}>Save</Button>
            <Tooltip title="Delete note"><span><IconButton aria-label="Delete note" disabled={busy || !note?.note}
              onClick={actions.deleteNote}><DeleteOutlineIcon /></IconButton></span></Tooltip>
            {!note && !busy && <Button onClick={actions.retryRead}>Retry</Button>}
          </Stack>
        </>}
      </Stack>
    </Box>
  </Drawer>;
}
