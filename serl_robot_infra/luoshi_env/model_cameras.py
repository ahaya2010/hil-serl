"""Explicit model camera subsets; raw recording contracts remain unchanged."""


def select_image_keys(contract, requested=None):
    keys = tuple(contract['images']) if requested is None else tuple(requested)
    if (not keys or any(not isinstance(key, str) for key in keys)
            or len(set(keys)) != len(keys) or not set(keys).issubset(contract['images'])):
        raise ValueError('Model camera keys must be a nonempty unique subset of recording cameras')
    return keys


def policy_image_keys(contract, model):
    # Missing metadata means the original all-camera architecture.
    return select_image_keys(contract, model.get('image_keys'))


def require_same_cameras(contract, model, requested):
    keys = policy_image_keys(contract, model)
    if requested is not None and select_image_keys(contract, requested) != keys:
        raise ValueError('Cannot change model cameras during resume or BC-to-SAC initialization; '
                         'train a new BC with --image-keys first')
    return keys
