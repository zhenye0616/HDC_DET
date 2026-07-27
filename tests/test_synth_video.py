import numpy as np
from hdc_det.synth_video import trajectory, object_schedule

def test_trajectory_constant_velocity():
    c = trajectory((100.0, 50.0), (10.0, -5.0), 3)
    assert np.allclose(c, [[100, 50], [110, 45], [120, 40]])


def test_object_schedule_enter_frame_gates_presence():
    spec = {"start": (100.0, 100.0), "vel": (5.0, 0.0), "width": 60,
            "pose": (0, -90, 30), "enter_frame": 2}
    sched = object_schedule(spec, n_frames=4)
    assert sched[0] is None and sched[1] is None
    assert sched[2]["center"][0] == 100 and sched[3]["center"][0] == 105
    assert sched[2]["pose"] == (0, -90, 30) and sched[2]["width"] == 60
