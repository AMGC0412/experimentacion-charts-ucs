#!/bin/bash
# Corrida completa: 5 condiciones x 3 semillas, registro en registro_experimentos.csv
cd "$(dirname "$0")"
for cond in A B C D E; do
  for seed in 0 1 2; do
    echo "=== $cond $seed ==="
    python3 -u -I ./fase3b_train.py "$cond" "$seed" 2>&1 | tail -3
  done
done
echo "CORRIDAS COMPLETAS"
