# KuaiRand CTR baseline

`kuairand_ctr.py` predicts `is_click` for each logged impression using categorical
embeddings concatenated with normalized numerical features and a small MLP.
It uses observed clicks and non-clicks without negative sampling or class weights.

```bash
pip install torch pandas numpy scikit-learn
python kuairand/kuairand_ctr.py --data-dir /path/to/KuaiRand-Pure/data
```

Run this command from `models/`. The data directory must contain:

- `log_standard_4_08_to_4_21_pure.csv`: training impressions.
- `log_standard_4_22_to_5_08_pure.csv`: held-out test impressions.
- `user_features_pure.csv`: user attributes, joined by `user_id`.
- `video_features_basic_pure.csv`: video attributes, joined by `video_id`.

## Features

These represent common recommendation feature families: identity, user profile,
creator/content attributes, context, and freshness. Names and meanings follow the
[official KuaiRand schema](https://github.com/chongminggao/KuaiRand#data-descriptions).

| Family | Fields | Meaning and treatment |
|---|---|---|
| Identity | `user_id`, `video_id`, `author_id` | Separate embeddings learn user, item, and creator preferences. IDs have no numerical order. |
| User activity | `user_active_degree`, `is_lowactive_period` | Activity category and low-activity flag; categorical embeddings. |
| User role | `is_live_streamer`, `is_video_author` | Binary profile flags, embedded as categorical values. |
| Anonymous user attributes | `onehot_feat0`–`onehot_feat17` | Dataset-provided categorical codes with undisclosed semantics; each field gets its own embedding. The integer is a category index, not a magnitude. |
| Social profile | `follow_user_num`, `fans_user_num`, `friend_user_num` | Following, follower, and friend counts; dense inputs. |
| Account tenure | `register_days` | Days since registration in the released user snapshot; dense input. |
| Content type | `video_type`, `upload_type` | Video and upload categories; embedded. |
| Audio | `music_id`, `music_type` | Background music identity and category; embedded. |
| Video properties | `duration_ms`, `server_width`, `server_height` | Duration in milliseconds from the impression log; width and height from video metadata; dense inputs. |
| Freshness | `video_age_days` | Impression calendar date minus `upload_dt`; dense input. |
| Context | `tab`, `hour`, `day_of_week` | Interface/scenario and calendar context. Hour and weekday derive from `time_ms` in `Asia/Shanghai`; all three are categorical. |

User count/tenure bucket fields are omitted to keep the baseline compact alongside
their numerical versions. Multi-valued video `tag` is omitted because it needs a
separate multi-hot or pooled-embedding encoder. `visible_status` is omitted because
it describes the video's current visibility, which may differ from impression time.

## Preprocessing

Fit vocabularies, means, and standard deviations on training impressions only.
Missing or unseen categories map to index 0, whose embedding remains zero.
Negative numeric category codes are treated as missing; category 0 remains valid.

For every dense field, replace negative/nonfinite values with missing, apply
`log1p` to reduce skew, impute with the training mean in log space, then z-score
with training statistics. Constant columns use scale 1; entirely missing columns
become zero. Left joins retain impressions without matching metadata. Duplicate
metadata keys raise an error instead of silently multiplying training rows.

## Labels and evaluation

`is_click` means click in the two-column UI and valid play in the single-column UI;
this is therefore a prediction of the dataset's mixed engagement label.
Training uses binary cross-entropy on logits. After training, the later standard
logs report impression-level ROC AUC and log loss. AUC is undefined (`nan`) for a
single-class test set. Use a separate chronological validation split for tuning;
these scores describe the standard exposure policy, not random-exposure performance.

Current-impression outcomes such as `play_time_ms`, likes, follows, and dwell times
are excluded because they occur after ranking. The month-wide aggregates in
`video_features_statistic_pure.csv` are excluded because they can include future
engagement. User attributes are released snapshots without per-impression history;
their historical availability is not established. This baseline assumes those
snapshots are usable side information, so its chronological split does not guarantee
strict point-in-time validity. A production backtest needs timestamped feature snapshots.
