bash scripts/capedit/train.sh cuda:0 momu moledit 10 1.0 1e-4 all True Origin &
sleep 60
bash scripts/capedit/train.sh cuda:1 molfm moledit 6 1.0 1e-4 all True Expertise &
sleep 60
bash scripts/capedit/train.sh cuda:2 molfm moledit 4 1.0 1e-4 decoder True Expertise &
sleep 60
bash scripts/capedit/train.sh cuda:3 molfm moledit 6 1.0 1e-4 decoder True Expertise &

