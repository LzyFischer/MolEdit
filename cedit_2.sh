bash scripts/smiedit/train.sh cuda:0 molfm moledit 0 1.0 2e-5 all True Expertise &
sleep 60
bash scripts/smiedit/train.sh cuda:1 molfm moledit 0 1.0 2e-5 encoder True Expertise &
sleep 60
bash scripts/smiedit/train.sh cuda:2 molfm moledit 0 1.0 2e-5 decoder True Expertise &
sleep 60
bash scripts/smiedit/train.sh cuda:3 molfm moledit 0 1.0 5e-5 all False Expertise &
sleep 3600
bash scripts/smiedit/train.sh cuda:0 molfm moledit 0 1.0 5e-5 all True No &
sleep 60
bash scripts/smiedit/train.sh cuda:1 molfm moledit 0 1.0 5e-5 all True Origin &
sleep 60
bash scripts/smiedit/train.sh cuda:2 molfm moledit 0 1.0 1e-5 all True Expertise &
sleep 60
bash scripts/smiedit/train.sh cuda:3 molfm moledit 0 1.0 1e-6 all True Expertise &
sleep 60