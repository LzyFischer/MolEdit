bash scripts/capedit/train.sh cuda:0 molfm moledit 11 1.0 1e-4 all True Expertise &
sleep 60
bash scripts/smiedit/train.sh cuda:1 molfm moledit 11 1.0 2e-5 all True Expertise &
sleep 60
bash scripts/capedit/train.sh cuda:2 momu moledit 11 1.0 1e-4 all True Expertise &
sleep 60
bash scripts/smiedit/train.sh cuda:3 momu moledit 11 1.0 1e-5 all True Expertise &
sleep 60

