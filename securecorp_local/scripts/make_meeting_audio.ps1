# Creates sample_data\Cedar_Weekly_Meeting.wav: a ~2 minute, two-voice meeting recorded with the
# speech voices built into Windows. Use it to demo voice-activity detection, Whisper and minutes.
$ErrorActionPreference = "Continue"
$Root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $Root "sample_data\Cedar_Weekly_Meeting.wav"
if (Test-Path $out) { Write-Host "      meeting audio already exists"; exit 0 }
try { Add-Type -AssemblyName System.Speech } catch { Write-Host "      Windows speech voices unavailable; skipping sample audio."; exit 0 }
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo.Name })
if ($voices.Count -eq 0) { Write-Host "      no speech voices installed; skipping sample audio."; exit 0 }
$synth.Rate = 0
$synth.SetOutputToWaveFile($out)
$lines = @(
    @(0, "Good morning everyone. This is the Cedar project weekly meeting. Today we have Rania, Omar and Mira."),
    @(1, "Thanks Rania. First item: the two week Cedar pilot. The installation team is ready and the forty sensors arrived yesterday."),
    @(0, "Great. Then we approve the pilot. It starts on Monday the second of November and runs for two weeks at the Beirut office."),
    @(1, "Mira will update the installation checklist by Friday. I will send the full pilot schedule to the client on Monday."),
    @(0, "Second item: budget. We have spent eighteen thousand six hundred and fifty dollars out of the forty two thousand approved."),
    @(1, "One risk: the Wi-Fi in the warehouse is weak. If the sensors cannot connect we may need two extra LoRa gateways, around nine hundred dollars."),
    @(0, "Agreed. Omar, please get a quote for the gateways by Wednesday. Final decision at next week's meeting."),
    @(1, "Last point: the client asked for a dashboard demo. Karim from engineering can do it on the twelfth of November."),
    @(0, "Perfect. Next meeting is Thursday at ten. Thank you everyone.")
)
foreach ($line in $lines) {
    $synth.SelectVoice($voices[$line[0] % $voices.Count])
    $prompt = New-Object System.Speech.Synthesis.PromptBuilder
    $prompt.AppendText($line[1])
    $prompt.AppendBreak([TimeSpan]::FromMilliseconds(1400))
    $synth.Speak($prompt)
}
$synth.Dispose()
Write-Host "      created sample_data\Cedar_Weekly_Meeting.wav"
