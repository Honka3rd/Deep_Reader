import type { ComponentType } from "react";
import { Stack, Typography } from "@mui/material";
import { LanguageLearningSettings, SourceLanguageField, type SettingsPanelProps } from "./language-learning/view";
import { settingsPolicies, type SettingsFeaturePolicy } from "./model";

export interface ReadingSettingsFeature extends SettingsFeaturePolicy { Panel: ComponentType<SettingsPanelProps> }
function NormalSettings(props: SettingsPanelProps) {
  return <Stack className="normal-reading-settings" gap={2}>
    <Typography variant="body2">Read the original text with the usual reading tools. No language-learning level is required.</Typography>
    <SourceLanguageField {...props} />
  </Stack>;
}
// Local typed components; the backend supplies the catalog, never executable UI.
export const settingsFeatures: Readonly<Record<string, ReadingSettingsFeature>> = {
  normal: { ...settingsPolicies.normal, Panel: NormalSettings },
  language_learning: { ...settingsPolicies.language_learning, Panel: LanguageLearningSettings },
};
