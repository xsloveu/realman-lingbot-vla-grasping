#pytorch2.7.1+cuda12.6
#!/bin/bash
lerobot-train \
    --dataset.repo_id='lanying/record-test-01' \
    --dataset.root='dataset' \
    --policy.type=act \
    --policy.device=cuda \
    --policy.repo_id='lanying/act_policy' \
    --policy.push_to_hub=false \
    --output_dir='output' \
    --job_name=act_koch_test \
    --steps=200000 \
    --resume=false \
    --batch_size=32 \
    > log.txt 2>&1 &