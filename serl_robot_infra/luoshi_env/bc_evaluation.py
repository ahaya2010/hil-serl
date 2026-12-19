"""Episode-aware BC metrics on raw observations, without hardware IO."""
import numpy as np


def predict_records(agent, records, batch_size=64):
    if not records:
        raise ValueError('Evaluation pool is empty')
    predictions = []
    for start in range(0, len(records), batch_size):
        rows = records[start:start + batch_size]
        count = len(rows)
        rows = rows + [rows[-1]] * (batch_size - count)
        obs = {k: np.stack([r['observations'][k] for r in rows])
               for k in rows[0]['observations']}
        value = np.asarray(agent.sample_actions(obs, argmax=True))[:count]
        if value.shape != (count, len(rows[0]['actions'])) or not np.isfinite(value).all():
            raise ValueError('Invalid BC predictions')
        predictions.append(value)
    return np.concatenate(predictions)


def prediction_metrics(records, predictions):
    target = np.stack([r['actions'] for r in records])
    difference = predictions - target
    active = np.max(np.abs(target), axis=-1) > .05

    def stats(mask):
        d = difference[mask]
        if not len(d):
            return dict(transitions=0)
        moving_axes = np.abs(target[mask]) > .05
        wrong = np.sign(predictions[mask]) != np.sign(target[mask])
        return dict(transitions=len(d), normalized_action_mse=float(np.mean(d*d)),
                    normalized_action_mae=float(np.mean(np.abs(d))),
                    per_axis_rmse=np.sqrt(np.mean(d*d, axis=0)).tolist(),
                    active_axis_sign_error=float(wrong[moving_axes].mean()) if moving_axes.any() else None)

    result = stats(np.ones(len(records), bool))
    result.update(active=stats(active), stationary=stats(~active),
                  action_saturation_fraction=float(np.mean(np.abs(predictions) > .95)))
    ids = np.array([r['infos']['episode_id'] for r in records])
    result['per_episode'] = {eid: stats(ids == eid) for eid in sorted(set(ids))}
    return result


def evaluate(agent, records, batch_size=64):
    return prediction_metrics(records, predict_records(agent, records, batch_size))
