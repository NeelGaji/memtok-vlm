# Data verification (T-A1)

- `train` columns: ['ep_id', 'video', 'question', 'answer', 'task_id', 'high_level_category', 'low_level_category', 'num_interactions']
- `train` column mapping: {'ep_id': 'ep_id', 'video': 'video', 'question': 'question', 'answer': 'answer', 'task_id': 'task_id', 'num_interactions': 'num_interactions'}; category columns: ['high_level_category', 'low_level_category']
- `val` columns: ['ep_id', 'video', 'question', 'answer', 'task_id', 'high_level_category', 'low_level_category', 'num_interactions']
- `val` column mapping: {'ep_id': 'ep_id', 'video': 'video', 'question': 'question', 'answer': 'answer', 'task_id': 'task_id', 'num_interactions': 'num_interactions'}; category columns: ['high_level_category', 'low_level_category']

## Check 1: answers parse and indices in 0..95

- [x] train: 79218 rows, parse failures 0 (e.g. []), indices min 1 max 95, out of range 0
  - `[[-1]]` (target not in video, kept as a valid answer): 3604 rows; by task [('task_30', 1478), ('task_22', 1088), ('task_10', 557), ('task_11', 428), ('task_4', 26), ('task_6', 5), ('task_21', 5), ('task_23', 5), ('task_42', 3), ('task_55', 2), ('task_32', 2), ('task_12', 1), ('task_14', 1), ('task_46', 1), ('task_44', 1), ('task_47', 1)]
  - answer string examples (exact format matters for exact match): ['[[5, 6, 7, 8, 9, 10, 11], [54, 55, 56, 57, 58, 59]]', '[[54, 55, 56, 57, 58, 59]]', '[[5, 6, 7, 8, 9, 10, 11, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 54, 55, 56, 57, 58, 59, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83]]']
- [x] val: 5876 rows, parse failures 0 (e.g. []), indices min 1 max 95, out of range 0
  - `[[-1]]` (target not in video, kept as a valid answer): 226 rows; by task [('task_30', 100), ('task_22', 69), ('task_10', 31), ('task_11', 20), ('task_4', 6)]
  - answer string examples (exact format matters for exact match): ['[[49, 50, 51, 52, 53, 54, 55, 56]]', '[[65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79], [26, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41]]', '[[66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78]]']

## Check 2: every video decodes to exactly 96 frames

- [x] checked 1578/1578 episodes; frame-count histogram {96: 1578}; missing videos 0 (e.g. [])

## Check 3: printed index on frame k equals k (5 random episodes)

Crops saved to docs/verify_crops/. **A human must look at them and tick this box.**

- train ep ep_378: frames 0, 17, 50, 95 -> `docs/verify_crops/train_epep_378_k*.png`
- val ep ep_76: frames 0, 17, 50, 95 -> `docs/verify_crops/val_epep_76_k*.png`
- train ep ep_443: frames 0, 17, 50, 95 -> `docs/verify_crops/train_epep_443_k*.png`
- train ep ep_1072: frames 0, 17, 50, 95 -> `docs/verify_crops/train_epep_1072_k*.png`
- train ep ep_1476: frames 0, 17, 50, 95 -> `docs/verify_crops/train_epep_1476_k*.png`
- [x] Checked by hand. The printed number is the ORIGINAL long-video frame id, not k (k=17 shows 295, k=50 shows 1458, k=95 shows 1653). Answers are positions 0..95: for train ep_1, the subsampled first goal [5..11] lands on printed frames 27..60, inside the parent answer that starts at 24; positions 4 and 12 print 22 and 66, outside it. See docs/verify_crops/map_check.png. The model gets indices as text tags, so it never needs to read the printed number. B0 zero-shot will likely answer printed ids and score near 0.

## Check 4: stats

- train: 1478 episodes, QA rows/episode mean 53.6 min 48 max 55; 55 tasks; goals histogram {1: 68097, 2: 2518, 3: 1796, 4: 1723, 5: 1394, 6: 1059, 7: 755, 8: 672, 9: 412, 10: 342, 11: 222, 12: 66, 13: 54, 14: 40, 15: 33, 16: 15, 17: 11, 18: 8, 19: 1}
  - high-level category counts: {'Multi-Goal Tasks': 13302, 'Single-Goal Temporal Tasks': 28966, 'Single-Goal Spatial Tasks': 36950}
- val: 100 episodes, QA rows/episode mean 58.8 min 51 max 60; 60 tasks; goals histogram {1: 5097, 2: 118, 3: 98, 4: 84, 5: 69, 6: 66, 7: 95, 8: 71, 9: 58, 10: 48, 11: 39, 12: 5, 13: 4, 14: 4, 15: 7, 16: 8, 17: 1, 18: 2, 20: 2}
  - high-level category counts: {'Single-Goal Spatial Tasks': 2947, 'Multi-Goal Tasks': 900, 'Single-Goal Temporal Tasks': 2029}
- native frame resolution (H, W): (640, 480)

**Automatic checks: PASS**
