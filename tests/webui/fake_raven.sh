#!/bin/bash
# Stand-in for raven_framework in GUI tests: prints the step banners RAVEN prints, then succeeds.
deck="$1"
seq=$(sed -n 's:.*<Sequence>\(.*\)</Sequence>.*:\1:p' "$deck" | tr ',' ' ')
for s in $seq; do
  echo "SIMULATION       : Message         -> -- Beginning MultiRun step \"$s\" ... --"
  sleep "${FAKE_RAVEN_STEP_SECONDS:-1}"
  echo "SIMULATION       : Message         -> -- End step $s of type: MultiRun --"
done
echo "Run complete"
