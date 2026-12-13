#!/bin/bash
# Speed + exactness test for BitNet b1.58 2B4T on the Nantiro engine (about 2 minutes):   bash mac/speed.sh
# For best numbers: plug in the charger, close other apps and leave the Mac alone until it says DONE.
here="$(cd -- "$(dirname -- "$0")" && pwd)"
eng="$here/bitnet"; model="${BITNET_MODEL:-$here/../model/bitnet2b.ntb}"; sp="$here/speed"
[ -f "$model" ] || model="$here/../../models/bitnet2b.ntb"
if [ "$(uname -s)" != "Darwin" ] || [ "$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null)" != "1" ]; then
  echo "This test needs a Mac with Apple M2 or newer."; exit 1
fi
chmod +x "$eng" 2>/dev/null; xattr -d com.apple.quarantine "$eng" 2>/dev/null

chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
ram=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
pc="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null)"; ec="$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null)"
power="$(pmset -g batt 2>/dev/null | head -1 | sed -e "s/.*'\(.*\)'.*/\1/")"
out="$here/speed-result-$(date +%Y%m%d-%H%M)-$(echo "$chip" | tr -c 'A-Za-z0-9\n' '-').txt"
median() { sort -n | awk '{ a[NR] = $1 } END { if (NR == 0) { print "?"; exit } if (NR % 2) printf "%.1f\n", a[(NR + 1) / 2]; else printf "%.1f\n", (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
run() { "$eng" --model "$model" --ids-file "$1" -n "$2" --ignore-eos --quiet --threads 4; }

{
echo "BitNet b1.58 2B4T (Microsoft) - speed test with the Nantiro engine"
echo "Mac: ${chip:-?}, ${pc:-?} performance + ${ec:-?} efficiency cores, ${ram} GB, macOS $(sw_vers -productVersion), power: ${power:-?}"
echo

echo "1) Exactness: same answers as the float64 reference? (13 prompts x 128 tokens)"
pass=0; total=0
for f in "$sp"/*.ids; do
  n="$(basename "$f" .ids)"; total=$((total + 1))
  got="$(run "$f" 128 | awk '/^OUT/ { $1 = ""; sub(/^ /, ""); print }')"
  if [ "$got" = "$(cat "$sp/$n.expected")" ]; then pass=$((pass + 1)); else echo "   $n: DIFFERENT"; fi
done
echo "   $pass / $total prompts identical to the reference$([ "$pass" = "$total" ] && echo "  -> PASS")"
echo

echo "2) Speed: tokens per second (median of 5 runs, 128 new tokens, 4 threads)"
S=(); L=(); P=()
for i in 1 2 3 4 5; do
  S+=("$(run "$sp/text-1.ids" 129 | awk '/^DECODE/ { print $6 }')")
  r="$(run "$sp/long-1.ids" 129)"
  L+=("$(echo "$r" | awk '/^DECODE/ { print $6 }')"); P+=("$(echo "$r" | awk '/^PREFILL [0-9]/ { print $6 }')")
done
echo "   writing an answer (short question):        $(printf '%s\n' "${S[@]}" | median) tokens/s"
echo "   writing after reading a 688-token text:    $(printf '%s\n' "${L[@]}" | median) tokens/s"
echo "   reading the 688-token text (prefill):      $(printf '%s\n' "${P[@]}" | median) tokens/s"
echo
echo "   Ours on an Apple M2 (8 GB): 82.2 / 59.4 / 235 tokens/s."
echo "   Microsoft's bitnet.cpp on the same M2:  30.4 / 27.8 / 187 tokens/s."
echo
echo "DONE. Saved to: $out"
} 2>&1 | tee "$out"
