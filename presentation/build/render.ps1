param(
    [string]$Pptx = "C:\Users\Anouer PC\Documents\TP\AI\Smart-Factory-AI\presentation\Smart_Factory_AI_Presentation.pptx",
    [string]$OutDir = "C:\Users\Anouer PC\Documents\TP\AI\Smart-Factory-AI\presentation\renders",
    [string]$Pdf = "C:\Users\Anouer PC\Documents\TP\AI\Smart-Factory-AI\presentation\Smart_Factory_AI_Presentation.pdf"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Path $OutDir | Out-Null }
Get-ChildItem -Path $OutDir -Filter "*.PNG" | Remove-Item -Force

$app = New-Object -ComObject PowerPoint.Application
$app.Visible = -1

$pres = $app.Presentations.Open($Pptx, $true, $false, $false)
try {
    Write-Output ("SLIDES=" + $pres.Slides.Count)
    foreach ($s in $pres.Slides) {
        Write-Output ("EFFECTS slide " + $s.SlideIndex + " = " + $s.TimeLine.MainSequence.Count)
    }
    $pres.SaveAs($Pdf, 32)
    $pres.Export($OutDir, "PNG", 1920, 1080)
    Write-Output "EXPORT_OK"
}
finally {
    $pres.Close()
    $app.Quit()
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($app) | Out-Null
}
