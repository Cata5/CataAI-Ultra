# Run the Rust test suite with a test-only Common-Controls v6 manifest.
# Usage:
#   .\scripts\test_rust.ps1 [cargo test arguments]
param(
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$CargoArgs
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not $env:CARGO_TARGET_DIR) {
    # windres fails when the checkout path contains spaces, so keep test
    # artifacts outside the project tree, as build_installer.ps1 does.
    $env:CARGO_TARGET_DIR = Join-Path $env:LOCALAPPDATA "LLMMaker\cargo-test-target"
}

# tauri_build attaches the application manifest (which declares the
# Common-Controls v6 dependency) only to application binaries. The library
# test binary links tao, whose import table includes TaskDialogIndirect;
# without a manifest the loader resolves comctl32 v5, which does not export
# that symbol, and the process dies with 0xc0000139 before any test runs.
$manifestDir = Join-Path $env:CARGO_TARGET_DIR "test-manifest"
New-Item -ItemType Directory -Force -Path $manifestDir | Out-Null
$manifest = Join-Path $manifestDir "tests.manifest"
$rc = Join-Path $manifestDir "tests.manifest.rc"
$object = Join-Path $manifestDir "tests.manifest.o"

$xml = @'
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity type="win32" name="NeuralFoundry Tests" version="0.1.0.0"/>
  <dependency>
    <dependentAssembly>
      <assemblyIdentity type="win32" name="Microsoft.Windows.Common-Controls"
                        version="6.0.0.0" processorArchitecture="*"
                        publicKeyToken="6595b64144ccf1df" language="*"/>
    </dependentAssembly>
  </dependency>
</assembly>
'@
[System.IO.File]::WriteAllText($manifest, $xml, (New-Object System.Text.UTF8Encoding($false)))
# windres treats backslashes in quoted paths as escapes, so use forward slashes.
$rcPath = $manifest -replace '\\', '/'
Set-Content -LiteralPath $rc -Value ("1 24 `"" + $rcPath + "`"") -Encoding Ascii

& windres -i $rc -o $object
if ($LASTEXITCODE -ne 0) { throw "windres failed to compile $rc" }

$flag = "-C link-arg=$object"
$env:RUSTFLAGS = if ($env:RUSTFLAGS) { "$env:RUSTFLAGS $flag" } else { $flag }

Push-Location (Join-Path $root "src-tauri")
try {
    & cargo test @CargoArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}