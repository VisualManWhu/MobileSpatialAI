#!/bin/bash
# One-time setup on a Mac (an Xcode that supports the iPhone's iOS version, installed and opened once):
#   cd ios && ./setup.sh            -> generates Recon3D.xcodeproj and opens it in Xcode
# Optional: BUNDLE_ID=com.you.recon3d DEVELOPMENT_TEAM=ABCDE12345 ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"

if ! xcode-select -p >/dev/null 2>&1 || ! xcodebuild -version >/dev/null 2>&1; then
  echo "需要先安装 Xcode（App Store），打开一次并同意许可，然后重新运行本脚本。" >&2
  exit 1
fi
echo "$(xcodebuild -version | head -1)"

# XcodeGen: Homebrew if present, else the release binary into ios/.tools (no admin rights needed).
if command -v xcodegen >/dev/null 2>&1; then
  XG=$(command -v xcodegen)
elif command -v brew >/dev/null 2>&1; then
  brew install xcodegen
  XG=$(command -v xcodegen)
else
  mkdir -p .tools
  if [ ! -x .tools/xcodegen/bin/xcodegen ]; then
    echo "下载 XcodeGen…"
    curl -fsSL -o .tools/xcodegen.zip https://github.com/yonaskolb/XcodeGen/releases/latest/download/xcodegen.zip
    (cd .tools && unzip -q -o xcodegen.zip && rm xcodegen.zip)
  fi
  XG=$PWD/.tools/xcodegen/bin/xcodegen
fi

# A bundle id unique to this signer: a free Apple ID cannot reuse someone else's.
export DEVELOPMENT_TEAM=${DEVELOPMENT_TEAM:-}
export BUNDLE_ID=${BUNDLE_ID:-dev.recon3d.ios.$(whoami | tr -cd 'a-zA-Z0-9')}
echo "Bundle ID: $BUNDLE_ID"
"$XG" generate --spec project.yml
open Recon3D.xcodeproj
echo "已打开 Xcode。下一步见 ios/README.md 第 3 步（签名、选手机、运行）。"
