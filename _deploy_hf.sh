#!/bin/bash
# Round-3 deploy: refresh clean-deploy from main and push to the HF Space.
set -e
cd "C:/Users/Monarch Group/Atlaslivec"
TOKEN=$(sed 's|https://aka465355:||;s|@huggingface.co||' ~/.git-credentials)

git branch -D clean-deploy 2>/dev/null || true
git checkout -b clean-deploy main

git add trading_engine/ tests/ fast_replay.py fast_parity.py probe_replay.py \
        app.py live_bot.py requirements.txt README.md _p4_verify.py 2>/dev/null || true

git commit -m "Round-3 logic: fresh-thrust counter-evidence (monster/sequence, local-scale), RETEST-TP origin cap with rejection/displacement/macro exemptions, continuation net gate with staircase exemption, conversion structural re-anchor, stop_clearance immediate-tape branch" || echo "nothing to commit"

GIT_TERMINAL_PROMPT=0 GIT_ASKPASS=echo git push -f "https://aka465355:${TOKEN}@huggingface.co/spaces/aka465355/atlassignals" clean-deploy:main 2>&1 | tail -3
git checkout main
echo "deploy pushed"
