import { Box, ToggleButton, ToggleButtonGroup, Typography } from "@mui/material";
import type { EpubExtractionMode } from "../../types/api";
import type { EpubCapabilityState } from "./useEpubCapability";

export function EpubModeControl({ value, disabled, capability, onChange }: {
  value: EpubExtractionMode;
  disabled: boolean;
  capability: EpubCapabilityState;
  onChange: (mode: EpubExtractionMode) => void;
}) {
  const message = capability.status === "loading" ? "正在確認圖片文字辨識功能。"
    : capability.status === "error" ? "無法確認圖片文字辨識功能；仍可擷取文字。重新開啟可再查詢。"
    : capability.feature?.available ? "辨識圖片中的文字可能增加處理時間及模型用量，僅在明確選擇後執行。"
    : capability.feature?.reason === "dependency_unavailable" ? "圖片文字辨識所需元件未就緒；仍可擷取文字。"
    : capability.feature?.reason === "temporarily_unavailable" ? "圖片文字辨識暫時不可用；仍可擷取文字。"
    : "目前未提供圖片文字辨識功能；仍可擷取文字。";
  return (
    <Box><ToggleButtonGroup className="epub-mode-control" aria-label="EPUB extraction mode"
      exclusive size="small" value={value} disabled={disabled}
      onChange={(_, mode: EpubExtractionMode | null) => { if (mode) onChange(mode); }}
      sx={{ my: 1, maxWidth: "100%", "& button": { minWidth: 80 } }}>
      <ToggleButton value="native">擷取文字</ToggleButton>
      <ToggleButton value="image_transcription" disabled={disabled || !capability.feature?.available}>辨識圖片中的文字</ToggleButton>
    </ToggleButtonGroup>
      <Typography className="epub-capability-message" variant="caption" component="p">{message}</Typography>
    </Box>
  );
}
