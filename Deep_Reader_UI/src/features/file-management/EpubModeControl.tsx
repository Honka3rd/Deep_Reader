import { ToggleButton, ToggleButtonGroup } from "@mui/material";
import type { EpubExtractionMode } from "../../types/api";

export function EpubModeControl({ value, disabled, onChange }: {
  value: EpubExtractionMode;
  disabled: boolean;
  onChange: (mode: EpubExtractionMode) => void;
}) {
  return (
    <ToggleButtonGroup className="epub-mode-control" aria-label="EPUB extraction mode"
      exclusive size="small" value={value} disabled={disabled}
      onChange={(_, mode: EpubExtractionMode | null) => { if (mode) onChange(mode); }}
      sx={{ my: 1, maxWidth: "100%", "& button": { minWidth: 80 } }}>
      <ToggleButton value="native">Native</ToggleButton>
      <ToggleButton value="gemini_vision">Gemini Vision</ToggleButton>
    </ToggleButtonGroup>
  );
}
