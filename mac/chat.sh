#!/bin/bash
# Microsoft BitNet b1.58 2B4T in the NANTIRO chat app, on our engine (Mac with Apple M2 or newer, macOS 13.3+).
#   bash mac/chat.sh                                   full-screen chat app (/help for commands, /exit to quit)
#   bash mac/chat.sh --plain                           simple line-by-line chat (type /exit to quit)
#   bash mac/chat.sh --prompt "Why is the sky blue?"   one answer, plain text
# The chat app needs Python 3.9 or newer, which comes with Apple's Command Line Tools (xcode-select --install);
# without it the simple chat starts instead. Options: --max-tokens N, --threads N, and for the app --no-intro.
# Each question starts fresh (no conversation history yet).
here="$(cd -- "$(dirname -- "$0")" && pwd)"
eng="$here/bitnet"
model="${BITNET_MODEL:-$here/../model/bitnet2b.ntb}"
[ -f "$model" ] || model="$here/../../models/bitnet2b.ntb"

if [ "$(uname -s)" != "Darwin" ] || [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != "1" ]; then
  echo "This launcher is for Macs with Apple silicon (M2 or newer)."
  exit 1
fi
if [ "$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null)" != "1" ]; then
  echo "This launcher needs an Apple M2 or newer (the M1 lacks the int8 matrix instructions it uses)."
  exit 1
fi
major="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
if [ -n "$major" ] && [ "$major" -lt 13 ] 2>/dev/null; then
  echo "This launcher needs macOS 13.3 or newer (this Mac has $(sw_vers -productVersion))."
  exit 1
fi

# Downloads lose the "executable" flag, and files saved by a web browser are quarantined: fix both for the engine.
chmod +x "$eng" 2>/dev/null
xattr -d com.apple.quarantine "$eng" 2>/dev/null

plain() {   # the engine's own simple chat (also used for --prompt and when input or output is not a terminal)
  local args=() a
  for a in "$@"; do [ "$a" != "--plain" ] && [ "$a" != "--no-intro" ] && args+=("$a"); done
  exec "$eng" --model "$model" --chat --quiet --max-tokens 512 ${args[@]+"${args[@]}"}
}

for a in "$@"; do
  if [ "$a" = "--plain" ] || [ "$a" = "--prompt" ]; then plain "$@"; fi
done
if [ ! -t 0 ] || [ ! -t 1 ]; then plain "$@"; fi

py="$(command -v python3 2>/dev/null)"
# Apple's /usr/bin/python3 is only a placeholder until the Command Line Tools are installed: do not trigger its pop-up.
if [ "$py" = "/usr/bin/python3" ] && ! xcode-select -p >/dev/null 2>&1; then py=""; fi
if [ -n "$py" ] && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 9))' >/dev/null 2>&1; then
  BITNET_MODEL="$model" exec "$py" "$here/app/nantiro_app.py" "$@"
fi
echo "Python 3.9 or newer was not found, so the simple chat starts. For the full-screen app: xcode-select --install"
plain "$@"
