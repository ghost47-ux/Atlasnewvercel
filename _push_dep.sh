#!/bin/bash
cd "C:/Users/Monarch Group/Atlaslivec"
TOKEN=$(sed 's|https://aka465355:||;s|@huggingface.co||' ~/.git-credentials)
GIT_TERMINAL_PROMPT=0 GIT_ASKPASS=echo git push "https://aka465355:${TOKEN}@huggingface.co/spaces/aka465355/atlassignals" clean-deploy:main > _push_dep.log 2>&1
echo "EXIT $?" >> _push_dep.log
