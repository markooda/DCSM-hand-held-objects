# Ideas

## How does it work?

1. Clip encodes the image and prompt

- clip turns image into vectors for its patches (197 patch vectors)
- clip turns a prompt into vectors for its tokens (30 token vectors)

2. DCSM compares every token with every patch

- instead of comparing 1 whole-image vector with one whole-prompt vector
  - DCSM compares each text token with each image patch
  - the result is Dense Cosine Similarity Map which preserves where tokens and patches occur

3. Selected words are replaced with functional rows

- words like: above, below, left, right and negation describe relationships rather than visible objects
- DCSM replaces the words row in the map with a fixed functional row (FR)
  - the row is a vector covering the image patches
  - FRs are fixed
  - a small CNN is trained to interpret the resulting patterns

4. A small network scores the map

- CNN reads the map (DCSM) and produces one score for the image-prompt pair
- learns which map patterns tend to belong to matching pairs

5. Training teaches it (CNN) to distinguish matches from hard negatives

- DCSM models were trained with matching image-prompt pairs and mismatches (negation)
  - ie: scenes with the same objects but swapped attributes or relationships
  - the scoring network learns to give the correct match a higher score

## What I could do

- take DCSM clip and use the same mechanism that it uses right now but for handheld objects
- add special words like:

1. Grasping - holding, grasping, grasping
2. Carrying or using - carrying, using, manipulating
3. Contact without grasping - touching, pointing at, resting on
4. Spatial relation - in, between, around, against, beside, near
5. Absence/contrast- empty, without, not holding

## Experiment

- start with holding/grasping, touching, beside/near, empty/without
- train for phrases like:
  - hand holding a cup
  - hand beside a cup

- my idea: contrast is very important
  - the DCSM_clip paper focuses on spatial attributes: left, right, beside...
  - i care about negation: holding, not holding
  - i could start with 50/50 dataset split between holding/not holding
  - each image needs:
    1. clear correct prompt
    2. meaningful incorrect alternative
  - another approach:
    - each image gets correct prompt but include negative images too: hand not holding x
