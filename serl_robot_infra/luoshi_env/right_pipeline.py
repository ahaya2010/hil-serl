"""Historical right-arm contract; all storage code is shared."""
import numpy as np
from .cartesian_control import load_teleop_reference
from .episodes import (LEGACY_SCHEMA as SCHEMA, FOLDERS, Journal, digest, file_hash,
    check_buffer_contract, buffer_counts, observation, validate_receipt, episode_rows,
    reviewed_rows, raw_identity, verify_episode_commit, routed_rows, export_episode,
    read_buffers, main)

def contract(backend, cameras, settings=None):
    settings = load_teleop_reference() if settings is None else settings
    def speed_value(values):
        # Preserve the existing equal-axis contract; express unequal axes explicitly.
        return float(values[0]) if all(v == values[0] for v in values) else list(map(float, values))
    result = dict(schema=SCHEMA, backend=backend, task='single_right_pipeline_validation',
        robot_arm='right', gripper_feedback='absent_not_fabricated', action_shape=[6],
        action_semantics='normalized Cartesian velocity after continuous deadzone',
        action_frame=('existing world X forward / Y left / Z up' if settings['CONTROL_FRAME']=='world'
                      else 'reference '+settings['CONTROL_FRAME']+' frame'),
        linear_speed_per_axis_m_s=speed_value(settings['MAX_LINEAR_SPEED_M_S']),
        angular_speed_per_axis_rad_s=speed_value(np.radians(settings['MAX_ANGULAR_SPEED_DEG_S'])),
        policy_hz=20, state_shape=[1,23], state_order='q7,dq7,tcp_xyz3,tcp_rotation_first_two_columns6',
        images=dict(wrist=dict(serial=cameras['right_wrist'], physical_mount='left_arm',
                               use='user_authorized_right_pipeline_visual_input'),
                    scene=dict(serial=cameras['scene'], physical_mount='fixed_global')),
        image_shape=[1,128,128,3], image_preprocess='resize full RGB; no rotation/crop',
        task_training_eligible=False, exposure_synchronized=False)
    directions = list(settings['LINEAR_DIRECTION'])+list(settings['ANGULAR_DIRECTION'])
    if directions != [1]*6:
        result['action_directions'] = directions
    return result



if __name__ == '__main__':
    main()
