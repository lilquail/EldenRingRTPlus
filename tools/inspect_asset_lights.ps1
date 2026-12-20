# Read one ER map placement and its model effects. Requires PowerShell 7 and Smithbox.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Game,
    [Parameter(Mandatory)][string]$Smithbox,
    [ValidatePattern('^m\d\d_\d\d_\d\d_\d\d$')][string]$Map = 'm16_00_00_00',
    [string]$Part = 'AEG277_067_6006'
)
$ErrorActionPreference = 'Stop'
$Game = (Resolve-Path -LiteralPath $Game).Path
$Smithbox = (Resolve-Path -LiteralPath $Smithbox).Path

function Read-EffectActions($Node) {
    foreach ($action in $Node.Actions) {
        if ($action.Id -in 609, 11000) {
            $transform = $Node.Actions | Where-Object Id -eq 35
            [pscustomobject]@{ Action = $action.Id; StaticTransform = @($transform.Fields1.Value) }
        }
    }
    foreach ($child in $Node.Containers) { Read-EffectActions $child }
    foreach ($child in $Node.Effects) { Read-EffectActions $child }
}

$oldPath = $env:PATH
$oldDirectory = [Environment]::CurrentDirectory
try {
    $env:PATH = "$Game;$Smithbox;$oldPath"
    [Environment]::CurrentDirectory = $Smithbox
    $null = [Reflection.Assembly]::LoadFrom("$Smithbox/Andre.SoulsFormats.dll")
    $parts = [SoulsFormats.MSBE]::Read("$Game/map/MapStudio/$Map.msb.dcx").Parts.Assets
    $matchesByName = @($parts | Where-Object Name -eq $Part)
    if ($matchesByName.Count -ne 1) { throw "Expected one asset named $Part in $Map, found $($matchesByName.Count)." }
    $asset = $matchesByName[0]
    $model = $asset.ModelName
    if ($model -notmatch '^AEG(\d{3})_(\d{3})$') { throw "Unsupported model $model" }
    $relative = $asset.AssetSfxParamRelativeID
    if ($relative -lt 0) { throw "$Part has no nonnegative model SFX selector ($relative)." }
    $rowId = ([int]$Matches[1] * 1000 + [int]$Matches[2]) * 1000 + $relative
    $reg = [SoulsFormats.SFUtil]::DecryptERRegulation("$Game/regulation.bin")
    $table = [SoulsFormats.PARAM]::Read(($reg.Files | Where-Object Name -like '*\AssetModelSfxParam.param').Bytes)
    $table.ApplyParamdef([SoulsFormats.PARAMDEF]::XmlDeserialize("$Smithbox/Assets/PARAM/ER/Defs/AssetModelSfxParam.xml", $false))
    $row = $table.Rows | Where-Object ID -eq $rowId
    if (!$row) { throw "Missing AssetModelSfxParam row $rowId for $Part." }

    $binder = [SoulsFormats.BND4]::Read("$Game/asset/aeg/$($model.Substring(0,6))/$model.geombnd.dcx")
    $mesh = [SoulsFormats.FLVER2]::Read(($binder.Files | Where-Object Name -like "*\$model.flver").Bytes)
    $angles = $asset.Rotation * [float]([Math]::PI / 180)
    $rotation = [Numerics.Quaternion]::CreateFromYawPitchRoll($angles.Y, $angles.X, $angles.Z)
    $bundles = @{}
    foreach ($slot in 0..7) {
        $id = $row["sfxId_$slot"].Value
        if ($id -lt 0) { continue }
        $dummy = $row["dmypolyId_$slot"].Value
        $sockets = @($mesh.Dummies | Where-Object ReferenceID -eq $dummy)
        $positions = foreach ($socket in $sockets) {
            # Rest placement estimate only. A bone or the effect itself may move the light.
            $asset.Position + [Numerics.Vector3]::Transform(($socket.Position * $asset.Scale), $rotation)
        }
        $file = $null
        foreach ($bundle in $Map.Substring(0,3), 'commoneffects') {
            $path = "$Game/sfx/sfxbnd_$bundle.ffxbnd.dcx"
            if (!(Test-Path -LiteralPath $path)) { continue }
            if (!$bundles.ContainsKey($bundle)) { $bundles[$bundle] = [SoulsFormats.BND4]::Read($path) }
            $file = $bundles[$bundle].Files | Where-Object Name -like ('*\f{0:D9}.fxr' -f $id)
            if ($file) { break }
        }
        $actions = if ($file) { Read-EffectActions ([SoulsFormats.FXR3]::Read($file.Bytes)).RootContainer }
        [pscustomobject]@{
            Map = $Map; Part = $Part; Model = $model; RelativeId = $relative; ParamRow = $rowId
            Slot = $slot; SfxId = $id; Dummy = $dummy; RestSocketMapXYZ = @($positions)
            EffectFile = $file.Name; DirectLightActions = @($actions)
        }
    }
} finally {
    [Environment]::CurrentDirectory = $oldDirectory
    $env:PATH = $oldPath
}
